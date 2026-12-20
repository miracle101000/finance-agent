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
from langchain_core.messages import AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

load_dotenv()

MODEL_ID = "qwen3:14b"
MCP_SERVER_PATH = Path(__file__).resolve().parents[1] / "mcp_server" / "mcp_server.py"
CHECKPOINT_DB = Path(__file__).resolve().parents[2] / "data" / "agent_checkpoints.sqlite"

SYSTEM_PROMPT = """\
You are a UK regulatory-compliance analyst with access to three tools:
- inspect_companies_schema: table schema and sample rows — call this before writing SQL
- query_companies_sql: read-only SQL over ~5.7M Companies House entities
- search_companies_house_docs: semantic search over Companies House report PDFs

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


async def build_graph(checkpointer: AsyncSqliteSaver):
    """Load MCP tools and compile the agent graph."""
    tools = await mcp_client.get_tools()
    tool_names = {t.name for t in tools}

    @wrap_model_call
    async def recover_tool_call(request, handler):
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
        tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[recover_tool_call],
        checkpointer=checkpointer,
    )


async def main() -> None:
    # The context manager closes the aiosqlite connection on exit; leaving it
    # open orphans a non-daemon worker thread and hangs interpreter shutdown.
    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer:
        await checkpointer.setup()
        graph = await build_graph(checkpointer)
        # Same thread_id = same conversation; checkpointer restores history each turn.
        config = {"configurable": {"thread_id": "cli"}}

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
