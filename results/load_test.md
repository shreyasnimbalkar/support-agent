# Load test

Locust, 10 simulated customers, 5 minutes, against `docker compose up` (API + Postgres checkpointer + Phoenix tracing) on a laptop. Every message calls the real model (GLM-5.3-Flash via OpenRouter). Each customer opens a session, authenticates with a real retail customer's name and zip and asks about their latest order, then asks one follow-up.

| request | count | failures | median | p95 | p99 |
|---|---|---|---|---|---|
| POST /sessions | 256 | 0 | 9 ms | 2.0 s | 2.1 s |
| POST /messages: authenticate + look up order | 249 | 0 | 6.9 s | 13 s | 19 s |
| POST /messages: follow-up | 249 | 0 | 1.8 s | 3.9 s | 5.1 s |

754 requests, 0 failures, 2.5 requests/s. Cost: $0.29 for 1,488 model calls (about 3 per customer message).

The first message is slow because the agent makes several model calls back to back (find the user, fetch the user, fetch orders, then answer) and passes the reviewer step. Almost all of that time is model latency. Raw numbers: `load_stats.csv`.

An earlier attempt failed every message request: the container lost DNS for a few minutes, so every model call failed. That run led to a fix: the API now returns 502 for model or provider failures (was 500), and the session stays usable afterwards (tested).
