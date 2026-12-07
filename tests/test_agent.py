import pytest
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage, UserMessage
from tau2.registry import registry

from supportagent.graph import GraphConfig
from supportagent.specialists import detect_domain
from supportagent.tau_agent import GraphAgent, register


class ScriptedLLM:
    """Returns canned replies in order and records what each call was offered."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages, tools=None, call_name=""):
        self.seen.append({"call": call_name, "tools": [t.name for t in tools or []], "messages": messages})
        return self.replies.pop(0)


def say(text, cost=0.01):
    return AssistantMessage(role="assistant", content=text, cost=cost, usage={"prompt_tokens": 100, "completion_tokens": 10})


def call(name, cost=0.01, **arguments):
    return AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id="c1", name=name, arguments=arguments)],
        cost=cost,
        usage={"prompt_tokens": 100, "completion_tokens": 10},
    )


def user(text):
    return UserMessage(role="user", content=text)


@pytest.fixture(scope="module")
def retail_env():
    return registry.get_env_constructor("retail")()


def make_agent(env, llm, **config):
    return GraphAgent(env.get_tools(), env.get_policy(), llm="fake", config=GraphConfig(**config), client=llm)


def test_detects_domain(retail_env):
    assert detect_domain({t.name for t in retail_env.get_tools()}) == "retail"


def test_single_agent_makes_one_call(retail_env):
    llm = ScriptedLLM(say("Hi, how can I help?"))
    agent = make_agent(retail_env, llm)
    msg, state = agent.generate_next_message(user("hello"), agent.get_init_state())
    assert msg.content == "Hi, how can I help?"
    assert len(llm.seen) == 1
    assert len(llm.seen[0]["tools"]) == len(retail_env.get_tools())
    assert state.messages[-1] is msg


def test_router_limits_write_tools(retail_env):
    llm = ScriptedLLM(say('{"specialist": "delivered_orders"}'), say("Which order?"))
    agent = make_agent(retail_env, llm, router=True)
    _, state = agent.generate_next_message(user("I want to return a lamp"), agent.get_init_state())
    offered = llm.seen[1]["tools"]
    assert "return_delivered_order_items" in offered
    assert "get_order_details" in offered  # reads stay available
    assert "cancel_pending_order" not in offered
    assert state.route == "delivered_orders"


def test_router_falls_back_to_general(retail_env):
    llm = ScriptedLLM(say("not json at all"), say("ok"))
    agent = make_agent(retail_env, llm, router=True)
    _, state = agent.generate_next_message(user("hm"), agent.get_init_state())
    assert state.route == "general"
    assert len(llm.seen[1]["tools"]) == len(retail_env.get_tools())


def test_router_skipped_on_tool_turns(retail_env):
    llm = ScriptedLLM(say("Your order is pending."))
    agent = make_agent(retail_env, llm, router=True)
    state = agent.get_init_state()
    state.route = "pending_orders"
    tool_result = MultiToolMessage(role="tool", tool_messages=[ToolMessage(id="c1", role="tool", content="{}")])
    agent.generate_next_message(tool_result, state)
    assert [s["call"] for s in llm.seen] == ["respond"]


def test_review_rejects_then_agent_revises(retail_env):
    llm = ScriptedLLM(
        call("cancel_pending_order", order_id="#W1", reason="no longer needed"),
        say('{"approve": false, "reason": "User has not confirmed the cancellation."}'),
        say("Just to confirm: cancel order #W1 because it is no longer needed? (yes/no)"),
    )
    agent = make_agent(retail_env, llm, review=True)
    msg, _ = agent.generate_next_message(user("cancel #W1"), agent.get_init_state())
    assert msg.tool_calls is None or msg.tool_calls == []
    assert "not confirmed" in llm.seen[2]["messages"][0].content  # feedback reached the agent
    info = msg.raw_data["supportagent"]
    assert info["llm_calls"] == 3
    assert info["events"][0]["approved"] is False
    assert msg.cost == pytest.approx(0.03)  # all three calls billed to the turn
    assert msg.usage["prompt_tokens"] == 300


def test_review_approves(retail_env):
    llm = ScriptedLLM(call("cancel_pending_order", order_id="#W1", reason="ordered by mistake"), say('{"approve": true}'))
    agent = make_agent(retail_env, llm, review=True)
    msg, _ = agent.generate_next_message(user("yes"), agent.get_init_state())
    assert msg.tool_calls[0].name == "cancel_pending_order"
    assert len(llm.seen) == 2


def test_review_retries_are_capped(retail_env):
    llm = ScriptedLLM(
        call("cancel_pending_order", order_id="#W1", reason="x"),
        say('{"approve": false, "reason": "no"}'),
        call("cancel_pending_order", order_id="#W1", reason="x"),
    )
    agent = make_agent(retail_env, llm, review=True, max_review_retries=1)
    msg, _ = agent.generate_next_message(user("yes"), agent.get_init_state())
    assert msg.tool_calls[0].name == "cancel_pending_order"
    assert len(llm.seen) == 3


def test_reads_are_not_reviewed(retail_env):
    llm = ScriptedLLM(call("get_order_details", order_id="#W1"))
    agent = make_agent(retail_env, llm, review=True)
    agent.generate_next_message(user("where is #W1"), agent.get_init_state())
    assert len(llm.seen) == 1


def test_register_is_idempotent():
    register()
    register()
    assert registry.get_agent_factory("graph_router_review") is not None
