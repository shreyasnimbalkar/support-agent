"""Adapter that lets tau2's orchestrator drive the LangGraph agent.

tau2 calls generate_next_message once per agent turn and executes any tool
calls itself, so one graph invocation = one agent message.
"""

from functools import partial
from typing import Optional

from tau2.agent.base.llm_config import LLMConfigMixin
from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, Message, MultiToolMessage, UserMessage
from tau2.environment.tool import Tool
from tau2.registry import registry

from supportagent.graph import GraphConfig, build_graph
from supportagent.llm import LLM, TauLLM
from supportagent.specialists import GENERAL, detect_domain

VARIANTS = {
    "graph_single": GraphConfig(),
    "graph_router": GraphConfig(router=True),
    "graph_review": GraphConfig(review=True),
    "graph_router_review": GraphConfig(router=True, review=True),
}


class GraphAgentState(LLMAgentState):
    route: str = GENERAL


def _sum_usage(calls: list[AssistantMessage]) -> tuple[float | None, dict | None]:
    costs = [c.cost for c in calls if c.cost is not None]
    usage: dict[str, int] = {}
    for c in calls:
        for k, v in (c.usage or {}).items():
            if isinstance(v, (int, float)):
                usage[k] = usage.get(k, 0) + v
    return (sum(costs) if costs else None), (usage or None)


class GraphAgent(LLMConfigMixin, HalfDuplexAgent[GraphAgentState]):
    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
        config: GraphConfig = GraphConfig(),
        additional_stop_tool_names: frozenset[str] = frozenset(),
        client: LLM | None = None,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.config = config
        self.additional_stop_tool_names = additional_stop_tool_names
        self.domain = detect_domain({t.name for t in tools})
        self.graph = build_graph(
            client or TauLLM(llm, self.llm_args), tools, domain_policy, self.domain, config
        )

    def is_stop(self, message: AssistantMessage) -> bool:
        return any(c.name in self.additional_stop_tool_names for c in message.tool_calls or [])

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> GraphAgentState:
        return GraphAgentState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: GraphAgentState
    ) -> tuple[AssistantMessage, GraphAgentState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        out = self.graph.invoke(
            {
                "history": list(state.messages),
                "user_turn": isinstance(message, UserMessage),
                "route": state.route,
                "review_attempts": 0,
                "feedback": None,
                "calls": [],
                "events": [],
            }
        )
        draft: AssistantMessage = out["draft"]
        calls = out["calls"]
        # tau2 bills the agent from the messages it returns, so the router and
        # reviewer calls are folded into the message that gets sent.
        draft.cost, draft.usage = _sum_usage(calls)
        raw = dict(draft.raw_data or {})
        raw["supportagent"] = {
            "route": out.get("route", GENERAL),
            "llm_calls": len(calls),
            "events": out["events"],
        }
        draft.raw_data = raw

        state.route = out.get("route", GENERAL)
        state.messages.append(draft)
        return draft, state


def create_graph_agent(tools, domain_policy, *, config: GraphConfig, **kwargs):
    return GraphAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs.get("llm"),
        llm_args=kwargs.get("llm_args"),
        config=config,
        additional_stop_tool_names=kwargs.get("additional_stop_tool_names", frozenset()),
    )


def register() -> None:
    """Make the variants available to tau2 by name (safe to call twice)."""
    for name, config in VARIANTS.items():
        if registry.get_agent_factory(name) is None:
            registry.register_agent_factory(partial(create_graph_agent, config=config), name)
