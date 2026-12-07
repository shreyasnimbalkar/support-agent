"""Load test: simulated customers talking to the running API.

Each simulated customer opens a session, authenticates with a real retail
user's name and zip, asks about their orders, and asks a follow-up. If the
agent ever proposes a write, the test plays the supervisor and approves it.

    locust -f loadtest/locustfile.py --host http://localhost:8000 \
        --users 10 --spawn-rate 2 --run-time 5m --headless --csv results/load

Every request goes to the real model, so this costs money (about $0.0002 per
turn with GLM-5.3-Flash). The API's own spending cap still applies.
"""

import random

from locust import HttpUser, between, task  # locust must be imported first (gevent)

from tau2.registry import registry  # noqa: E402

_db = registry.get_env_constructor("retail")().tools.db
CUSTOMERS = [(u.name.first_name, u.name.last_name, u.address.zip)
             for u in _db.users.values() if u.orders][:200]

FOLLOW_UPS = [
    "What items are in that order and what did they cost?",
    "Which payment method did I use for it?",
    "When was it placed, and what is the shipping address?",
]


class Customer(HttpUser):
    wait_time = between(1, 3)  # customer "typing" time between messages

    def say(self, session_id: str, text: str, name: str) -> dict:
        with self.client.post(f"/sessions/{session_id}/messages", json={"content": text},
                              name=name, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"{r.status_code}: {r.text[:200]}")
                return {}
            body = r.json()
        if body.get("status") == "waiting_for_approval":
            self.client.post(f"/sessions/{session_id}/approval", json={"approve": True},
                             name="/sessions/[id]/approval")
        return body

    @task
    def conversation(self):
        first, last, zip_code = random.choice(CUSTOMERS)
        r = self.client.post("/sessions", json={"domain": "retail", "variant": "graph_review"},
                             name="/sessions")
        if r.status_code != 200:
            return
        sid = r.json()["session_id"]
        self.say(sid, f"Hi, I'm {first} {last}, zip code {zip_code}. "
                      "What's the status of my most recent order?", "/messages (auth + lookup)")
        self.say(sid, random.choice(FOLLOW_UPS), "/messages (follow-up)")
