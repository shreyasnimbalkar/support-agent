"""The agent graph. One invocation produces the agent's next message.

    START -> [route] -> respond -> [review] -> END
                           ^           |
                           +- rejected-+   (at most max_review_retries times)

route runs only on user turns and only when the router is on. review runs only
when the review step is on and the draft calls a tool that changes state.
"""

import json
import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from tau2.data_model.message import (
    AssistantMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.environment.toolkit import ToolType

from supportagent import prompts
from supportagent.llm import LLM, parse_json
from supportagent.specialists import GENERAL, SPECIALISTS


@dataclass(frozen=True)
class GraphConfig:
    router: bool = False
    review: bool = False
    max_review_retries: int = 1


class TurnState(TypedDict, total=False):
    history: list  # conversation so far, ending with the message we answer
    user_turn: bool
    route: str
    draft: AssistantMessage
    feedback: str | None
    review_attempts: int
    calls: Annotated[list, operator.add]  # every LLM reply this turn (for cost/tokens)
    events: Annotated[list, operator.add]  # routing and review decisions, for analysis


def tool_type(tool: Tool) -> ToolType:
    return getattr(tool._func, "__tool_type__", ToolType.READ)


def render(history: list, max_tool_chars: int = 2000) -> str:
    """Plain-text transcript for the router and reviewer prompts."""
    lines = []
    for m in history:
        if isinstance(m, UserMessage):
            lines.append(f"USER: {m.content}")
        elif isinstance(m, AssistantMessage):
            if m.content:
                lines.append(f"AGENT: {m.content}")
            for call in m.tool_calls or []:
                lines.append(f"AGENT CALLS {call.name}({json.dumps(call.arguments)})")
        elif isinstance(m, ToolMessage):
            content = (m.content or "")[:max_tool_chars]
            lines.append(f"TOOL RESULT: {content}")
    return "\n".join(lines)


def build_graph(llm: LLM, tools: list[Tool], policy: str, domain: str | None, config: GraphConfig):
    specialists = SPECIALISTS.get(domain or "", {})
    use_router = config.router and bool(specialists)
    writes = {t.name for t in tools if tool_type(t) == ToolType.WRITE}
    shared = [t for t in tools if t.name not in writes]

    def tools_for(route: str) -> list[Tool]:
        spec = specialists.get(route)
        if spec is None:
            return tools
        return shared + [t for t in tools if t.name in spec["writes"]]

    def route_node(state: TurnState) -> dict[str, Any]:
        menu = "\n".join(f"- {name}: {s['about']}" for name, s in specialists.items())
        reply = llm(
            [
                SystemMessage(role="system", content=prompts.ROUTER_PROMPT.format(specialists=menu)),
                UserMessage(role="user", content=render(state["history"][-12:], 500)),
            ],
            call_name="router",
        )
        choice = (parse_json(reply.content) or {}).get("specialist", GENERAL)
        if choice not in specialists:
            choice = GENERAL
        return {"route": choice, "calls": [reply], "events": [{"route": choice}]}

    def respond_node(state: TurnState) -> dict[str, Any]:
        route = state.get("route", GENERAL)
        instruction = prompts.AGENT_INSTRUCTION
        spec = specialists.get(route) if use_router else None
        if spec:
            instruction += "\n\n" + prompts.SPECIALIST_NOTE.format(name=route, about=spec["about"])
        if state.get("feedback"):
            instruction += "\n\n" + prompts.REVIEW_FEEDBACK.format(reason=state["feedback"])
        system = SystemMessage(
            role="system",
            content=prompts.SYSTEM_PROMPT.format(instruction=instruction, policy=policy),
        )
        draft = llm(
            [system, *state["history"]],
            tools=tools_for(route) if use_router else tools,
            call_name="respond",
        )
        return {"draft": draft, "calls": [draft], "feedback": None}

    def review_node(state: TurnState) -> dict[str, Any]:
        draft = state["draft"]
        proposed = [
            {"name": c.name, "arguments": c.arguments}
            for c in draft.tool_calls or []
            if c.name in writes
        ]
        reply = llm(
            [
                SystemMessage(role="system", content=prompts.REVIEW_PROMPT.format(policy=policy)),
                UserMessage(
                    role="user",
                    content=f"Conversation:\n{render(state['history'])}\n\n"
                    f"Proposed action:\n{json.dumps(proposed, indent=1)}",
                ),
            ],
            call_name="review",
        )
        verdict = parse_json(reply.content)
        # Fail open: an unreadable verdict should not block the agent forever.
        approved = verdict is None or verdict.get("approve") is not False
        reason = None if approved else str(verdict.get("reason") or "No reason given.")
        return {
            "calls": [reply],
            "feedback": reason,
            "review_attempts": state.get("review_attempts", 0) + 1,
            "events": [{"review": proposed, "approved": approved, "reason": reason,
                        "parsed": verdict is not None}],
        }

    def after_start(state: TurnState) -> str:
        return "route" if use_router and state.get("user_turn") else "respond"

    def after_respond(state: TurnState) -> str:
        if not config.review:
            return END
        if state.get("review_attempts", 0) >= config.max_review_retries:
            return END
        calls = state["draft"].tool_calls or []
        return "review" if any(c.name in writes for c in calls) else END

    def after_review(state: TurnState) -> str:
        return "respond" if state.get("feedback") else END

    g = StateGraph(TurnState)
    g.add_node("route", route_node)
    g.add_node("respond", respond_node)
    g.add_node("review", review_node)
    g.add_conditional_edges(START, after_start, ["route", "respond"])
    g.add_edge("route", "respond")
    g.add_conditional_edges("respond", after_respond, ["review", END])
    g.add_conditional_edges("review", after_review, ["respond", END])
    return g.compile()
