"""HTTP API for the agent.

    POST /sessions                      start a conversation (domain, variant, approval on/off)
    POST /sessions/{id}/messages        customer message -> agent reply, or a pending approval
    POST /sessions/{id}/approval        supervisor approves/declines the pending action(s)
    GET  /sessions/{id}                 transcript and status
    GET  /health

Run:  uvicorn supportagent.api:app --port 8000
Env:  DATABASE_URL (postgresql://... ; default: SQLite file in the data dir)
      SUPPORTAGENT_MODEL (default openrouter/z-ai/glm-5.3-flash)
      SUPPORTAGENT_MAX_COST (USD cap for this service's paid calls, default 1.0)
      OTEL_EXPORTER_OTLP_ENDPOINT (e.g. http://localhost:6006 for Phoenix)
"""

import logging
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langgraph.types import Command
from pydantic import BaseModel
from tau2.data_model.message import UserMessage

from supportagent import budget
from supportagent.llm import LLM, TauLLM
from supportagent.session import EnvStore, build_session_graph, dump
from supportagent.tau_agent import VARIANTS
from supportagent.tracing import TracedLLM, setup_tracing, turn_span

log = logging.getLogger("supportagent.api")
DOMAINS = ("retail", "airline")
DEFAULT_MODEL = "openrouter/z-ai/glm-5.3-flash"
DATA = Path(os.getenv("SUPPORTAGENT_DATA", Path.home() / "support-agent-data"))


class NewSession(BaseModel):
    domain: Literal["retail", "airline"] = "retail"
    variant: Literal["graph_single", "graph_router", "graph_review", "graph_router_review"] = "graph_review"
    require_approval: bool = True


class CustomerMessage(BaseModel):
    content: str


class Approval(BaseModel):
    approve: bool
    reason: str = ""
    decisions: dict[str, dict] | None = None  # per tool-call id, overrides approve/reason


def make_checkpointer():
    url = os.getenv("DATABASE_URL")
    if url and url.startswith("postgres"):
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(url, max_size=20, open=True,
                              kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        saver = PostgresSaver(pool)
        saver.setup()
        return saver
    from langgraph.checkpoint.sqlite import SqliteSaver

    DATA.mkdir(parents=True, exist_ok=True)
    path = os.getenv("SUPPORTAGENT_SQLITE", str(DATA / "sessions.sqlite"))
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def create_app(llm: LLM | None = None, checkpointer=None, model: str | None = None) -> FastAPI:
    load_dotenv()
    model = model or os.getenv("SUPPORTAGENT_MODEL", DEFAULT_MODEL)
    if llm is None:
        setup_tracing()
        ledger = budget.Ledger(DATA / "service-spend.json",
                               cap=float(os.getenv("SUPPORTAGENT_MAX_COST", "1.0")), margin=0.0)
        budget.install(ledger, on_exceed=lambda msg: None)  # raise instead of exiting the server
        llm = TauLLM(model, {"temperature": 0.0})
    llm = TracedLLM(llm, model)
    saver = checkpointer if checkpointer is not None else make_checkpointer()
    envs = {d: EnvStore(d) for d in DOMAINS}
    graphs = {(d, v): build_session_graph(llm, d, cfg, envs[d], saver)
              for d in DOMAINS for v, cfg in VARIANTS.items()}
    any_graph = next(iter(graphs.values()))
    app = FastAPI(title="support-agent")
    app.state.graphs, app.state.envs = graphs, envs

    def cfg(session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    def lookup(session_id: str):
        snap = any_graph.get_state(cfg(session_id))
        meta = (snap.values or {}).get("meta") if snap else None
        if not meta:
            raise HTTPException(404, "no such session")
        return graphs[(meta["domain"], meta["variant"])], meta

    def pending(graph, session_id: str) -> list:
        snap = graph.get_state(cfg(session_id))
        return [i.value for t in snap.tasks for i in (t.interrupts or ())]

    def respond(graph, session_id: str, start: int) -> dict:
        snap = graph.get_state(cfg(session_id))
        new = snap.values["messages"][start:]
        waiting = pending(graph, session_id)
        replies = [m["content"] for m in new if m["role"] == "assistant" and m.get("content")]
        return {
            "session_id": session_id,
            "status": "waiting_for_approval" if waiting else "ok",
            "reply": replies[-1] if replies and not waiting else None,
            "pending_actions": waiting[0]["actions"] if waiting else [],
            "tool_calls": [c["name"] for m in new for c in m.get("tool_calls") or []],
            "cost_usd": round(sum(m.get("cost") or 0 for m in new), 6),
        }

    def run(graph, session_id: str, payload, span_name: str) -> dict:
        start = len((graph.get_state(cfg(session_id)).values or {}).get("messages", []))
        with turn_span(span_name, session_id) as span:
            try:
                graph.invoke(payload, cfg(session_id))
            except budget.BudgetExceeded as e:
                raise HTTPException(503, f"spending cap reached: {e}")
            except Exception as e:  # model provider down, network error, ...
                log.exception("turn failed for session %s", session_id)
                span.record_exception(e)
                raise HTTPException(502, f"the model call failed: {type(e).__name__}")
            out = respond(graph, session_id, start)
            span.set_attribute("supportagent.status", out["status"])
            span.set_attribute("supportagent.cost_usd", out["cost_usd"])
            return out

    @app.get("/health")
    def health():
        return {"ok": True, "model": model}

    @app.post("/sessions")
    def new_session(body: NewSession):
        session_id = uuid.uuid4().hex
        graph = graphs[(body.domain, body.variant)]
        # Save the settings without running the agent: writing "as" the agent node
        # with no messages routes straight to END.
        graph.update_state(cfg(session_id), {"messages": [], "rounds": 0, "meta": body.model_dump(),
                                             "require_approval": body.require_approval}, as_node="agent")
        return {"session_id": session_id, **body.model_dump()}

    @app.post("/sessions/{session_id}/messages")
    def message(session_id: str, body: CustomerMessage):
        graph, meta = lookup(session_id)
        if pending(graph, session_id):
            raise HTTPException(409, "an action is waiting for approval")
        msg = dump(UserMessage(role="user", content=body.content))
        return run(graph, session_id, {"messages": [msg], "rounds": 0}, "agent.turn")

    @app.post("/sessions/{session_id}/approval")
    def approval(session_id: str, body: Approval):
        graph, meta = lookup(session_id)
        if not pending(graph, session_id):
            raise HTTPException(409, "nothing is waiting for approval")
        return run(graph, session_id, Command(resume=body.model_dump()), "agent.approval")

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str):
        graph, meta = lookup(session_id)
        snap = graph.get_state(cfg(session_id))
        waiting = pending(graph, session_id)
        return {"session_id": session_id, **meta,
                "status": "waiting_for_approval" if waiting else "ok",
                "pending_actions": waiting[0]["actions"] if waiting else [],
                "messages": [{k: m.get(k) for k in ("role", "content", "tool_calls")}
                             for m in snap.values.get("messages", [])]}

    return app


def __getattr__(name):  # `uvicorn supportagent.api:app` builds the app on first use
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
