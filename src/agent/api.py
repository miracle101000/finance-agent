"""FastAPI service wrapping the LangGraph agent — /chat + SSE streaming.

Run: .venv/bin/uvicorn api:app --app-dir src/agent --port 8080
  or: .venv/bin/python src/agent/api.py

The checkpointer/store/MCP session live for the app's lifetime via lifespan —
the same context-manager discipline as the CLI, just owned by the server.
"""

import json
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite.aio import AsyncSqliteStore
from pydantic import BaseModel
from qdrant_client import QdrantClient

from graph import CHECKPOINT_DB, USER_ID, build_graph, close_mcp_session
from uploads import UploadError, process_upload


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Closing these early is the same shutdown-hang class of bug as the
    # aiosqlite one — they must outlive every request.
    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer, \
               AsyncSqliteStore.from_conn_string(str(CHECKPOINT_DB)) as store:
        await checkpointer.setup()
        await store.setup()
        app.state.graph = await build_graph(checkpointer, store)
        app.state.qdrant = QdrantClient(
            url=os.environ.get("QDRANT_URL", "http://localhost:6333")
        )
        yield
    await close_mcp_session()


app = FastAPI(title="UK Regtech Finance Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str
    thread_id: str = "api"
    user_id: str = USER_ID


def _config(req: ChatRequest):
    # thread_id picks the conversation; user_id namespaces long-term memory.
    # A real deployment derives user_id from the JWT `sub` claim instead.
    return {"configurable": {"thread_id": req.thread_id, "user_id": req.user_id}}


@app.post("/chat")
async def chat(req: ChatRequest):
    result = await app.state.graph.ainvoke(
        {"messages": [("user", req.question)]}, config=_config(req)
    )
    return {"answer": result["messages"][-1].content}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """SSE: emits tool start/end + model tokens as they stream."""
    async def events():
        async for event in app.state.graph.astream_events(
            {"messages": [("user", req.question)]},
            config=_config(req),
            version="v2",
        ):
            kind = event["event"]
            if kind == "on_tool_start":
                yield f"data: {json.dumps({'tool': event['name'], 'status': 'start'})}\n\n"
            elif kind == "on_tool_end":
                yield f"data: {json.dumps({'tool': event['name'], 'status': 'end'})}\n\n"
            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"].content
                if chunk:
                    yield f"data: {json.dumps({'token': chunk})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/chat/upload")
async def chat_upload(
    file: UploadFile = File(...),
    question: str = Form(""),
    thread_id: str = Form("api"),
    user_id: str = Form(USER_ID),
):
    """Scenarios 1+2: upload a PDF (with or without a question).

    The doc lands in the `user_uploads` quarantine collection — searchable via
    the `search_uploaded_docs` tool, never mixed with canonical data. With a
    question the agent can cross-reference it against the warehouse/docs;
    without one it acknowledges the upload and offers what it can do.
    """
    try:
        result = await process_upload(app.state.qdrant, file, user_id)
    except UploadError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if question.strip():
        msg = (
            f"User uploaded '{result['filename']}' — it is indexed and "
            f"searchable via the search_uploaded_docs tool. Question: {question}"
        )
    else:
        msg = (
            f"The user uploaded a PDF named '{result['filename']}' "
            f"({result['pages']} pages, {result['chunks']} chunks indexed). "
            f"No question was given — acknowledge it briefly and offer what "
            f"you can do: summarize it, answer questions about it, "
            f"cross-reference it against the companies register, or keep it "
            f"for later questions."
        )
    out = await app.state.graph.ainvoke(
        {"messages": [("user", msg)]},
        config={"configurable": {"thread_id": thread_id, "user_id": user_id}},
    )
    return {"upload": result, "answer": out["messages"][-1].content}


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    user_id: str = Form(USER_ID),
):
    """Scenario 3: permanently add a doc — guarded by the relevance gate.

    Even accepted docs stay in `user_uploads` (tagged, never canonical); a
    production build would promote to canonical only via human review.
    """
    try:
        return await process_upload(
            app.state.qdrant, file, user_id, enforce_relevance=True
        )
    except UploadError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "graph": hasattr(app.state, "graph")}


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host=os.environ.get("API_HOST", "127.0.0.1"),
        port=int(os.environ.get("API_PORT", "8080")),
    )
