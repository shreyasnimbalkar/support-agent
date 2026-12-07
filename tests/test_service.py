"""The HTTP service, with a scripted model against the real tau2 retail store."""

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from tau2.data_model.message import AssistantMessage, ToolCall

from supportagent.api import create_app
from supportagent.session import GIVE_UP, MAX_ROUNDS

ORDER, USER = "#W5918442", "sofia_rossi_8776"  # a pending order in the retail DB


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages, tools=None, call_name=""):
        self.seen.append(messages)
        return self.replies.pop(0)


def say(text):
    return AssistantMessage(role="assistant", content=text, cost=0.001,
                            usage={"prompt_tokens": 100, "completion_tokens": 10})


def call(name, **arguments):
    return AssistantMessage(role="assistant", content=None, cost=0.001,
                            usage={"prompt_tokens": 100, "completion_tokens": 10},
                            tool_calls=[ToolCall(id="call_0", name=name, arguments=arguments)])


def client(llm, saver=None):
    app = create_app(llm=llm, checkpointer=saver or InMemorySaver(), model="test-model")
    return TestClient(app), app


def start(c, **body):
    r = c.post("/sessions", json={"domain": "retail", "variant": "graph_single", **body})
    assert r.status_code == 200
    return r.json()["session_id"]


def order_status(app, session_id):
    env = app.state.envs["retail"].envs[session_id]
    return env.tools.db.orders[ORDER].status


def test_read_tools_run_without_approval():
    llm = ScriptedLLM(
        call("find_user_id_by_name_zip", first_name="Sofia", last_name="Rossi", zip="78784"),
        say("Thanks Sofia, you're verified."),
    )
    c, _ = client(llm)
    sid = start(c)
    r = c.post(f"/sessions/{sid}/messages", json={"content": "Hi, I'm Sofia Rossi, zip 78784"}).json()
    assert r["status"] == "ok"
    assert r["reply"] == "Thanks Sofia, you're verified."
    assert r["tool_calls"] == ["find_user_id_by_name_zip"]
    # the model saw the real tool result
    assert any(getattr(m, "content", None) == USER for m in llm.seen[1])


def cancel_until_pending(c):
    sid = start(c)
    r = c.post(f"/sessions/{sid}/messages", json={"content": "Yes, cancel it."}).json()
    return sid, r


def test_write_waits_for_approval_then_runs():
    llm = ScriptedLLM(call("cancel_pending_order", order_id=ORDER, reason="no longer needed"),
                      say("Your order is cancelled."))
    c, app = client(llm)
    sid, r = cancel_until_pending(c)
    assert r["status"] == "waiting_for_approval"
    assert r["reply"] is None
    assert r["pending_actions"][0]["name"] == "cancel_pending_order"
    assert c.post(f"/sessions/{sid}/messages", json={"content": "hello?"}).status_code == 409

    r = c.post(f"/sessions/{sid}/approval", json={"approve": True}).json()
    assert r["status"] == "ok"
    assert r["reply"] == "Your order is cancelled."
    assert order_status(app, sid) == "cancelled"


def test_declined_write_is_not_run_and_the_model_is_told():
    llm = ScriptedLLM(call("cancel_pending_order", order_id=ORDER, reason="no longer needed"),
                      say("Sorry, I can't cancel that order."))
    c, app = client(llm)
    sid, _ = cancel_until_pending(c)
    r = c.post(f"/sessions/{sid}/approval", json={"approve": False, "reason": "fraud check"}).json()
    assert r["reply"] == "Sorry, I can't cancel that order."
    assert order_status(app, sid) == "pending"
    tool_msg = llm.seen[-1][-1]
    assert tool_msg.error and "fraud check" in tool_msg.content


def test_approval_survives_a_restart():
    saver = InMemorySaver()
    c1, _ = client(ScriptedLLM(call("cancel_pending_order", order_id=ORDER, reason="no longer needed")), saver)
    sid, r = cancel_until_pending(c1)
    assert r["status"] == "waiting_for_approval"

    # A new process: same checkpointer, empty memory. The store DB is rebuilt by replay.
    c2, app2 = client(ScriptedLLM(say("Done, it's cancelled.")), saver)
    assert c2.get(f"/sessions/{sid}").json()["status"] == "waiting_for_approval"
    r = c2.post(f"/sessions/{sid}/approval", json={"approve": True}).json()
    assert r["reply"] == "Done, it's cancelled."
    assert order_status(app2, sid) == "cancelled"
    assert app2.state.envs["retail"].rebuilds == 1


def test_replay_restores_earlier_writes():
    saver = InMemorySaver()
    c1, app1 = client(ScriptedLLM(call("cancel_pending_order", order_id=ORDER, reason="no longer needed"),
                                  say("Cancelled.")), saver)
    sid, _ = cancel_until_pending(c1)
    c1.post(f"/sessions/{sid}/approval", json={"approve": True})

    c2, app2 = client(ScriptedLLM(call("get_order_details", order_id=ORDER), say("It shows cancelled.")), saver)
    c2.post(f"/sessions/{sid}/messages", json={"content": "Is it cancelled?"})
    assert order_status(app2, sid) == "cancelled"


def test_approval_can_be_turned_off():
    llm = ScriptedLLM(call("cancel_pending_order", order_id=ORDER, reason="no longer needed"), say("Cancelled."))
    c, app = client(llm)
    sid = start(c, require_approval=False)
    r = c.post(f"/sessions/{sid}/messages", json={"content": "cancel it"}).json()
    assert r["status"] == "ok"
    assert order_status(app, sid) == "cancelled"


def test_agent_gives_up_after_too_many_steps():
    llm = ScriptedLLM(*[call("get_order_details", order_id=ORDER) for _ in range(MAX_ROUNDS)])
    c, _ = client(llm)
    sid = start(c)
    r = c.post(f"/sessions/{sid}/messages", json={"content": "check my order"}).json()
    assert r["reply"] == GIVE_UP


def test_unknown_session_and_no_pending_approval():
    c, _ = client(ScriptedLLM(say("Hi!")))
    assert c.post("/sessions/nope/messages", json={"content": "hi"}).status_code == 404
    sid = start(c)
    c.post(f"/sessions/{sid}/messages", json={"content": "hi"})
    assert c.post(f"/sessions/{sid}/approval", json={"approve": True}).status_code == 409


def test_model_failure_is_a_502_and_the_session_still_works():
    class Flaky(ScriptedLLM):
        def __call__(self, messages, tools=None, call_name=""):
            if not self.seen:
                self.seen.append(messages)
                raise ConnectionError("dns failure")
            return super().__call__(messages, tools, call_name)

    c, _ = client(Flaky(say("Hi again!")))
    sid = start(c)
    assert c.post(f"/sessions/{sid}/messages", json={"content": "hi"}).status_code == 502
    r = c.post(f"/sessions/{sid}/messages", json={"content": "hello?"}).json()
    assert r["reply"] == "Hi again!"
