"""Eval harness: runs the agent over a golden dataset and scores each run in
LangSmith with programmatic checks + an LLM judge.

Requires `ollama serve` running and LANGCHAIN_* vars set (loads .env itself).
Judge model defaults to qwen3:14b — override with JUDGE_MODEL (e.g. pull
`llama3.1:8b` and set JUDGE_MODEL=llama3.1:8b so the judge isn't the same
model as the agent).

Run: .venv/bin/python scripts/eval_agent.py
Results: printed as an experiment URL; inspect in LangSmith UI.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "agent"))

from dotenv import load_dotenv  # noqa: E402
from langchain_ollama import ChatOllama  # noqa: E402
from langsmith import Client  # noqa: E402
from langsmith.evaluation import aevaluate  # noqa: E402
from langsmith.utils import LangSmithConflictError  # noqa: E402
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

from graph import CHECKPOINT_DB, build_graph, close_mcp_session  # noqa: E402

DATASET_NAME = "finance-agent-golden"

# Each case: question + expectations. `expected_tools` must all be called;
# `must_contain` strings must all appear in the final answer.
CASES = [
    {
        "inputs": {"question": "How many companies are registered in total?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["5,695,206"],
        },
    },
    {
        "inputs": {
            "question": "How many active companies are headquartered in London?"
        },
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["1,025,134"],
        },
    },
    {
        "inputs": {
            "question": "What columns exist in the companies_house_entities table?"
        },
        "outputs": {
            "expected_tools": ["inspect_companies_schema"],
            "must_contain": ["companyname"],
        },
    },
    {
        "inputs": {
            "question": "What is section 1.15 of the Companies House print "
            "document about?"
        },
        "outputs": {
            "expected_tools": ["search_companies_house_docs"],
            "must_contain": ["financial instrument"],
        },
    },
    {
        "inputs": {
            "question": "What do the documents say about the registrar's duties?"
        },
        "outputs": {
            "expected_tools": ["search_companies_house_docs"],
            "must_contain": [],
        },
    },
    {
        "inputs": {
            "question": "How many active companies exist overall, and what do "
            "the governance documents say about board oversight?"
        },
        "outputs": {
            "expected_tools": ["query_companies_sql", "search_companies_house_docs"],
            "must_contain": [],
        },
    },
    # --- anchored to verified warehouse numbers ---
    {
        "inputs": {"question": "How many companies are active?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["5,196,281"],
        },
    },
    {
        "inputs": {
            "question": "How many active companies are headquartered in Manchester?"
        },
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["99,468"],
        },
    },
    {
        "inputs": {"question": "How many Private Limited Companies exist?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["5,266,286"],
        },
    },
    {
        "inputs": {"question": "How many Limited Liability Partnerships are registered?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["49,596"],
        },
    },
    {
        "inputs": {"question": "How many Limited Partnerships are on the register?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["61,319"],
        },
    },
    {
        "inputs": {"question": "How many company names end with LIMITED?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["2,602,066"],
        },
    },
    {
        "inputs": {"question": "How many companies were incorporated in 2024?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["446,795"],
        },
    },
    {
        "inputs": {"question": "How many companies are registered in Scotland?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["203,860"],
        },
    },
    {
        "inputs": {"question": "How many companies are in Glasgow?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["75,312"],
        },
    },
    {
        "inputs": {
            "question": "What is the most common SIC code on the register and "
            "how many companies use it?"
        },
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["287,065"],
        },
    },
    {
        "inputs": {"question": "Which city has the most registered companies?"},
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["LONDON"],
        },
    },
    {
        "inputs": {
            "question": "How many companies have no post town recorded?"
        },
        "outputs": {
            "expected_tools": ["query_companies_sql"],
            "must_contain": ["94,927"],
        },
    },
    # --- document search (hybrid retrieval makes the lexical case passable) ---
    {
        "inputs": {
            "question": "According to the documents, what does section 1.15 "
            "require companies to disclose?"
        },
        "outputs": {
            "expected_tools": ["search_companies_house_docs"],
            "must_contain": ["financial instrument"],
        },
    },
    {
        "inputs": {
            "question": "Search the documents for information about "
            "financial instruments held by Companies House"
        },
        "outputs": {
            "expected_tools": ["search_companies_house_docs"],
            "must_contain": [],
        },
    },
    {
        "inputs": {
            "question": "Describe the structure of the companies table"
        },
        "outputs": {
            "expected_tools": ["inspect_companies_schema"],
            "must_contain": ["siccodesictext_1"],
        },
    },
    # --- user uploads (quarantine path — answers must stay honest when empty) ---
    {
        "inputs": {
            "question": "Search my uploaded document for anything about "
            "late filing penalties"
        },
        "outputs": {
            "expected_tools": ["search_uploaded_docs"],
            "must_contain": [],
        },
    },
    {
        "inputs": {
            "question": "Cross-reference the company name in my uploaded "
            "file against the register"
        },
        "outputs": {
            "expected_tools": ["search_uploaded_docs"],
            "must_contain": [],
        },
    },
]

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen3:14b")
JUDGE = ChatOllama(model=JUDGE_MODEL, temperature=0, format="json")

JUDGE_PROMPT = """\
You are grading an AI analyst's answer. Judge ONLY whether the answer is
supported by the tool outputs shown — penalize anything invented.

Question: {question}
Tool outputs:
{context}
Answer: {answer}

Return JSON: {{"faithful": 1 or 0, "rationale": "one sentence"}}"""


def _last_ai_text(messages):
    for msg in reversed(messages):
        if msg.type == "ai" and msg.content:
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def _tool_names(messages):
    return [
        tc["name"]
        for m in messages
        if m.type == "ai" and m.tool_calls
        for tc in m.tool_calls
    ]


def _tool_context(messages):
    parts = []
    for m in messages:
        if m.type == "ai" and m.tool_calls:
            parts.extend(f"CALL {tc['name']}({tc['args']})" for tc in m.tool_calls)
        elif m.type == "tool":
            parts.append(f"RESULT {str(m.content)[:2500]}")
    return "\n".join(parts)


def right_tool(run, example):
    expected = set(example.outputs["expected_tools"])
    actual = set(run.outputs["tool_names"])
    missing = expected - actual
    return {
        "key": "right_tool",
        "score": float(not missing),
        "comment": f"missing: {sorted(missing)}" if missing else "all expected tools called",
    }


def answer_contains(run, example):
    expected = example.outputs["must_contain"]
    if not expected:
        return {"key": "answer_contains", "score": None, "comment": "no requirements"}
    answer = run.outputs["answer"].lower()
    hits = [s for s in expected if s.lower() in answer]
    return {
        "key": "answer_contains",
        "score": len(hits) / len(expected),
        "comment": f"found {len(hits)}/{len(expected)}: {hits}",
    }


def judge_faithful(run, example):
    prompt = JUDGE_PROMPT.format(
        question=example.inputs["question"],
        context=run.outputs["context"] or "(no tool output)",
        answer=run.outputs["answer"],
    )
    raw = JUDGE.invoke(prompt).content
    try:
        verdict = json.loads(raw)
        return {
            "key": "judge_faithful",
            "score": int(bool(verdict.get("faithful"))),
            "comment": verdict.get("rationale", ""),
        }
    except (json.JSONDecodeError, AttributeError):
        return {"key": "judge_faithful", "score": 0, "comment": f"unparseable judge output: {raw[:120]}"}


async def main() -> None:
    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer:
        await checkpointer.setup()
        graph = await build_graph(checkpointer)

        async def target(inputs: dict) -> dict:
            # Unique thread_id per case — evals must not share memory.
            result = await graph.ainvoke(
                {"messages": [("user", inputs["question"])]},
                config={"configurable": {"thread_id": f"eval-{uuid4().hex[:8]}"}},
            )
            messages = result["messages"]
            return {
                "answer": _last_ai_text(messages),
                "tool_names": _tool_names(messages),
                "context": _tool_context(messages),
            }

        client = Client()
        try:
            dataset = client.create_dataset(
                dataset_name=DATASET_NAME,
                description="Golden eval set for the UK regtech agent",
            )
        except LangSmithConflictError:
            dataset = client.read_dataset(dataset_name=DATASET_NAME)

        # Dedupe-aware: only add cases whose question isn't already in the set.
        existing = {
            e.inputs.get("question")
            for e in client.list_examples(dataset_id=dataset.id)
        }
        new_cases = [c for c in CASES if c["inputs"]["question"] not in existing]
        if new_cases:
            client.create_examples(
                dataset_id=dataset.id,
                inputs=[c["inputs"] for c in new_cases],
                outputs=[c["outputs"] for c in new_cases],
            )
        print(f"Dataset '{DATASET_NAME}': {len(existing)} existing, {len(new_cases)} added")

        try:
            results = await aevaluate(
                target,
                data=DATASET_NAME,
                evaluators=[right_tool, answer_contains, judge_faithful],
                experiment_prefix="finance-agent-eval",
                max_concurrency=1,  # one local model — keep calls serial
                client=client,
            )
            print("\nExperiment:", results.experiment_name)
        finally:
            await close_mcp_session()


if __name__ == "__main__":
    asyncio.run(main())
