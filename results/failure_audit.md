# Failure audit: graph_single, retail test split

All 17 failed conversations (out of 160) were checked by comparing the agent's write actions with the task's expected actions and reading the transcripts.

| cause | count | conversations |
|---|---|---|
| Simulated customer | 7 | see below |
| Agent mistake | 6 | see below |
| Ambiguous | 4 | see below |

**Simulated customer (7)**
- Ended the call in the same message that asked for the action, so the agent never got a turn (task 108 t3, 79 t0).
- Refused to give the name on the account, which the scenario implies through the username `mei_kovacs_8020`. The agent correctly refused to skip authentication (task 5 t2, 5 t3, 9 t2).
- Told the agent to record "ordered by mistake" when the task expects "no longer needed" (task 38 t1).
- Refused to authorize the only payment method on file, then asked for a supervisor (task 94 t0).

**Agent mistake (6)**
- Exchanged an item for the identical item: new item id = old item id (task 18 t0, 18 t2).
- Picked the wrong replacement variant (task 49 t2, 100 t2).
- Changed an extra item and charged the wrong payment method (task 71 t3).
- Did the right action but never told the customer the order total, which the grader requires (task 68 t1).

**Ambiguous (4)**
- Customer added a constraint the task didn't have (task 97 t2, 97 t3).
- Wrong cancellation reason, and the transcript doesn't settle who chose it (task 38 t3).
- A multi-step "confirm, then change your mind" script where the agent's exchange was arguably what was asked (task 5 t1).

**Takeaway.** At most 10 of the 17 failures are clearly or possibly the agent's fault. Item-id mistakes are the main agent error. These are exactly the "argument not backed by the conversation" errors the reviewer checks for, and graph_review had no failures on task 18 in any of its 4 tries.
