"""The agent as a long-running service: same turn graph as the benchmark, plus
tool execution, a human approval gate and a checkpointer.

    START -> agent -> (no tool calls) -> END          reply goes back to the customer
               ^   -> (reads only)   -> tools -+
               |   -> (any write)    -> approve -> tools
               +-------------------------------+

`approve` calls interrupt(): the run stops, the checkpointer saves it, and the
API reports the pending action. A supervisor answers with Command(resume=...)
(possibly from another process, minutes later) and the run continues.

State is plain JSON so it can live in Postgres. The store's database (the tau2
retail/airline DB) is held in memory per session and rebuilt by replaying the
session's tool calls when a process does not have it.
"""

import operator
import threading
from collections import OrderedDict
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.environment.environment import Environment
from tau2.environment.toolkit import ToolType
from tau2.registry import registry

from supportagent.graph import GraphConfig, build_graph, tool_type
from supportagent.llm import LLM
from supportagent.specialists import GENERAL
from supportagent.tracing import tool_span

MAX_ROUNDS = 12  # agent steps per customer message before we give up
GIVE_UP = ("I'm sorry, I wasn't able to finish that. "
           "Let me transfer you to a human agent who can help.")


class SessionState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    route: str
    rounds: int
    require_approval: bool
    decisions: dict
    meta: dict  # domain, variant, require_approval (set when the session starts)


def to_tau(messages: list[dict]) -> list:
    kinds = {"user": UserMessage, "assistant": AssistantMessage, "tool": ToolMessage}
    return [kinds[m["role"]].model_validate(m) for m in messages]


def dump(message) -> dict:
    return message.model_dump(mode="json", exclude_none=True)


def replay(env: Environment, messages: list[dict]) -> None:
    """Re-apply a session's tool calls to a fresh DB. Each call is matched with
    the tool results that directly follow it (models reuse ids like call_0)."""
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        results = []
        for later in messages[i + 1:]:
            if later["role"] != "tool":
                break
            results.append(later)
        for call, result in zip(m["tool_calls"], results):
            if not result.get("error"):
                env.get_response(ToolCall.model_validate(call))


class EnvStore:
    """One store database per session, kept in memory (LRU)."""

    def __init__(self, domain: str, size: int = 256):
        self.domain = domain
        self.size = size
        self.envs: OrderedDict[str, Environment] = OrderedDict()
        self.lock = threading.Lock()
        self.rebuilds = 0

    def new(self) -> Environment:
        return registry.get_env_constructor(self.domain)()

    def get(self, session_id: str, history: list[dict]) -> Environment:
        with self.lock:
            env = self.envs.get(session_id)
            if env is not None:
                self.envs.move_to_end(session_id)
                return env
        env = self.new()
        replay(env, history)
        with self.lock:
            self.rebuilds += 1
            self.envs[session_id] = env
            while len(self.envs) > self.size:
                self.envs.popitem(last=False)
        return env

    def drop(self, session_id: str) -> None:
        with self.lock:
            self.envs.pop(session_id, None)


def _sum(calls: list[AssistantMessage]) -> tuple[float | None, dict]:
    cost = sum(c.cost for c in calls if c.cost is not None) if calls else None
    usage: dict[str, int] = {}
    for c in calls:
        for k, v in (c.usage or {}).items():
            if isinstance(v, (int, float)):
                usage[k] = usage.get(k, 0) + v
    return cost, usage


def _decisions(answer: Any, actions: list[dict]) -> dict[str, dict]:
    """Accept {"approve": bool, "reason": str} for all pending actions, or
    {"decisions": {call_id: {"approve": ..., "reason": ...}}} per action."""
    if not isinstance(answer, dict):
        answer = {"approve": bool(answer)}
    per_call = answer.get("decisions") or {}
    out = {}
    for a in actions:
        d = per_call.get(a["id"], answer)
        out[a["id"]] = {"approve": d.get("approve") is True, "reason": d.get("reason") or ""}
    return out


def build_session_graph(llm: LLM, domain: str, config: GraphConfig, envs: EnvStore,
                        checkpointer=None):
    probe = envs.new()
    tools, policy = probe.get_tools(), probe.get_policy()
    writes = {t.name for t in tools if tool_type(t) == ToolType.WRITE}
    turn = build_graph(llm, tools, policy, domain, config)

    def last_calls(state: SessionState) -> list[dict]:
        messages = state.get("messages") or []
        return (messages[-1].get("tool_calls") or []) if messages else []

    def agent(state: SessionState) -> dict:
        if state.get("rounds", 0) >= MAX_ROUNDS:
            msg = AssistantMessage(role="assistant", content=GIVE_UP)
            return {"messages": [dump(msg)]}
        history = to_tau(state["messages"])
        out = turn.invoke({
            "history": history,
            "user_turn": isinstance(history[-1], UserMessage),
            "route": state.get("route", GENERAL),
            "review_attempts": 0,
            "feedback": None,
            "calls": [],
            "events": [],
        })
        draft: AssistantMessage = out["draft"]
        draft.cost, draft.usage = _sum(out["calls"])
        draft.raw_data = {"supportagent": {"route": out.get("route", GENERAL),
                                           "llm_calls": len(out["calls"]),
                                           "events": out["events"]}}
        return {"messages": [dump(draft)], "route": out.get("route", GENERAL),
                "rounds": state.get("rounds", 0) + 1}

    def approve(state: SessionState) -> dict:
        actions = [{"id": c["id"], "name": c["name"], "arguments": c["arguments"]}
                   for c in last_calls(state) if c["name"] in writes]
        # Nothing runs before this line, so re-running the node on resume is safe.
        answer = interrupt({"type": "approval", "actions": actions})
        return {"decisions": _decisions(answer, actions)}

    def run_tools(state: SessionState, config: RunnableConfig) -> dict:
        session_id = config["configurable"]["thread_id"]
        # Rebuild from everything before the message whose calls we are running.
        env = envs.get(session_id, state["messages"][:-1])
        decisions = state.get("decisions") or {}
        results = []
        for c in last_calls(state):
            call = ToolCall.model_validate(c)
            with tool_span(call.name, call.arguments) as span:
                d = decisions.get(call.id)
                if call.name in writes and state.get("require_approval", True) and not (d and d["approve"]):
                    reason = (d or {}).get("reason") or "no reason given"
                    msg = ToolMessage(id=call.id, role="tool", error=True,
                                      content=f"Not done: a human supervisor declined this action ({reason}).")
                    span.set_attribute("supportagent.declined", True)
                else:
                    msg = env.get_response(call)
                span.set_attribute("supportagent.error", bool(msg.error))
            results.append(dump(msg))
        return {"messages": results, "decisions": {}}

    def after_agent(state: SessionState) -> str:
        calls = last_calls(state)
        if not calls:
            return END
        if state.get("require_approval", True) and any(c["name"] in writes for c in calls):
            return "approve"
        return "tools"

    g = StateGraph(SessionState)
    g.add_node("agent", agent)
    g.add_node("approve", approve)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["approve", "tools", END])
    g.add_edge("approve", "tools")
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)
