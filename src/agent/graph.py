"""LangGraph agent: local Ollama model + UK regtech MCP tools.

Requires `ollama serve` running (model: qwen3:14b).

Run: .venv/bin/python src/agent/graph.py "your question"
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.config import get_store
from langgraph.store.sqlite.aio import AsyncSqliteStore

load_dotenv()

MODEL_ID = "qwen3:14b"
MCP_SERVER_PATH = Path(__file__).resolve().parents[1] / "mcp_server" / "mcp_server.py"
CHECKPOINT_DB = Path(__file__).resolve().parents[2] / "data" / "agent_checkpoints.sqlite"
USER_ID = os.environ.get("AGENT_USER_ID", "local-user")
MEM_NS = ("memories", USER_ID)  # long-term memory namespace, per user

SYSTEM_PROMPT = """\
You are a UK regulatory-compliance analyst with access to three tools:
- inspect_companies_schema: table schema and sample rows — call this before writing SQL
- query_companies_sql: read-only SQL over ~5.7M Companies House entities
- search_companies_house_docs: semantic search over Companies House report PDFs

You also have a `remember` tool for durable user facts (name, company, role,
preferences, goals) — call it when the user shares something worth keeping
across conversations. Never store transient task details.

Ground your answers in tool results and cite the sources (columns, filenames, pages)."""

if MCP_HTTP_URL := os.environ.get("MCP_HTTP_URL"):
    _connection = {"transport": "streamable_http", "url": MCP_HTTP_URL}
else:
    _connection = {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(MCP_SERVER_PATH)],
    }

mcp_client = MultiServerMCPClient({"uk-regtech": _connection})


@tool
async def remember(fact: str) -> str:
    """Save a durable fact about the user for future conversations.

    Use for stable details (name, company, role, preferences, goals) —
    not for transient task state, which the conversation already carries.
    """
    store = get_store()
    await store.aput(MEM_NS, key=uuid4().hex, value={"fact": fact})
    return f"Remembered: {fact}"


async def build_graph(checkpointer: AsyncSqliteSaver, store: AsyncSqliteStore):
    """Load MCP tools and compile the agent graph."""
    tools = await mcp_client.get_tools()
    tool_names = {t.name for t in tools}

    @wrap_model_call
    async def inject_memory_and_recover(request, handler):
        # Long-term memory: inject stored facts for this user into the system
        # message so the model sees them every turn.
        mems = await request.runtime.store.asearch(MEM_NS, limit=20)
        if mems:
            block = "Known about this user (long-term memory):\n" + "\n".join(
                f"- {m.value['fact']}" for m in mems
            )
            existing = request.system_message
            request = request.override(
                system_message=SystemMessage(
                    content=((existing.text if existing else "") + "\n\n" + block).strip()
                )
            )

        # qwen2.5-coder emits {"name": ..., "arguments": {...}} as plain message
        # content instead of the <tool_call> markup Ollama parses; recover those
        # into real tool_calls so the agent loop can execute them.
        response = await handler(request)
        for message in response.result or []:
            if not isinstance(message, AIMessage) or message.tool_calls:
                continue
            content = message.content
            if not isinstance(content, str):
                continue
            content = (
                content.strip()
                .removeprefix("```json")
                .removeprefix("```")
                .removesuffix("```")
                .replace("<tool_call>", "")
                .replace("</tool_call>", "")
                .strip()
            )
            try:
                call = json.loads(content)
            except json.JSONDecodeError:
                continue
            name, args = call.get("name"), call.get("arguments")
            if name in tool_names and isinstance(args, dict):
                message.tool_calls = [
                    {
                        "name": name,
                        "args": args,
                        "id": f"call_{uuid4().hex[:24]}",
                        "type": "tool_call",
                    }
                ]
        return response

    model = ChatOllama(
        model=MODEL_ID,
        temperature=0,
        base_url=os.environ.get("OLLAMA_BASE_URL"),  # None → localhost default
    )
    return create_agent(
        model,
        [*tools, remember],
        system_prompt=SYSTEM_PROMPT,
        middleware=[inject_memory_and_recover],
        checkpointer=checkpointer,
        store=store,
    )


async def main() -> None:
    # The context manager closes the aiosqlite connection on exit; leaving it
    # open orphans a non-daemon worker thread and hangs interpreter shutdown.
    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer, \
               AsyncSqliteStore.from_conn_string(str(CHECKPOINT_DB)) as store:
        await checkpointer.setup()
        await store.setup()
        graph = await build_graph(checkpointer, store)
        # Same thread_id = same conversation; checkpointer restores history each turn.
        config = {"configurable": {"thread_id": "cli", "user_id": USER_ID}}

        async def ask(question: str) -> None:
            async for event in graph.astream(
                {"messages": [("user", question)]},
                config=config,
                stream_mode="values",
            ):
                event["messages"][-1].pretty_print()

        question = " ".join(sys.argv[1:]).strip()
        if question:
            await ask(question)
            return

        print("Ask a question (empty line to quit):")
        while question := input("> ").strip():
            await ask(question)


if __name__ == "__main__":
    asyncio.run(main())
