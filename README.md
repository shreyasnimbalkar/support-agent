# support-agent

A customer-support agent built with LangGraph. It's evaluated on [tau2-bench](https://github.com/sierra-research/tau2-bench) (retail and airline) and served as an API with human approval for account changes, Postgres-backed sessions and OpenTelemetry tracing.

The question: does splitting a support agent into a router, specialists and a policy reviewer make it more *reliable* than a single prompt, and what does it cost?

## Versions

| name | what it does |
|---|---|
| `graph_single` | one LLM call per turn, using tau2's own `llm_agent` prompt (baseline) |
| `graph_router` | a router picks a specialist each customer turn; the specialist only gets the write tools it owns |
| `graph_review` | before any state-changing tool call runs, a reviewer checks it against the policy and can send it back once |
| `graph_router_review` | both |

In tau2-bench, an LLM plays a customer from a script, and the conversation is graded on the store's final database (plus things the agent must say). Reliability is reported as pass^k: the chance the agent solves a task on all k of k tries.

## Results

tau2-bench test split, 4 tries per task, 960 graded conversations. Agent: GLM-5.3-Flash. Simulated customer: DeepSeek V4.1 Flash. Retail grader: MiniMax M3, which agrees with tau2's official verdicts 93% of the time (Cohen's kappa 0.79, `scripts/check_judge.py`). 95% confidence intervals come from a bootstrap over tasks; the change vs. baseline is paired by task.

Retail (40 tasks):

| version | pass^1 | pass^4 | pass^4 vs baseline | LLM calls / conversation |
|---|---|---|---|---|
| graph_single | 0.894 [0.83, 0.94] | 0.700 [0.55, 0.85] | - | 13.0 |
| graph_router | 0.919 [0.87, 0.96] | 0.775 [0.65, 0.90] | +0.075 [-0.025, +0.175] | 17.8 |
| graph_review | 0.944 [0.89, 0.99] | 0.875 [0.78, 0.97] | +0.175 [+0.075, +0.300] | 14.5 |
| graph_router_review | 0.844 [0.74, 0.93] | 0.725 [0.57, 0.85] | +0.025 [-0.125, +0.200] | 18.0 |

Airline (20 tasks):

| version | pass^1 | pass^4 | pass^4 vs baseline | LLM calls / conversation |
|---|---|---|---|---|
| graph_single | 0.838 [0.71, 0.94] | 0.650 [0.45, 0.85] | - | 15.8 |
| graph_router | 0.850 [0.71, 0.96] | 0.700 [0.50, 0.90] | +0.050 [-0.100, +0.200] | 20.2 |
| graph_review | 0.850 [0.72, 0.95] | 0.650 [0.45, 0.85] | +0.000 [-0.150, +0.150] | 15.6 |
| graph_router_review | 0.863 [0.74, 0.96] | 0.750 [0.55, 0.90] | +0.100 [-0.100, +0.300] | 21.5 |

What this shows:

- The policy reviewer makes the retail agent more consistent. Its pass^4 is 0.875 vs. 0.700 for the baseline, the only change whose interval excludes zero, for 12% more model calls. Its pass^1 gain (+0.050) is borderline.
- The router doesn't help on its own, and combined with the reviewer it was hurt by a model failure: in 8 retail conversations the agent's tool call looped until the output cap and couldn't be parsed. tau2 files these as infrastructure errors; they are counted as failures here.
- Airline differences are all within noise with 20 tasks.
- Many failures aren't the agent's. Of the baseline's 17 retail failures, 7 came from the simulated customer (for example, ending the call in the same message that asked for the action), 6 were agent mistakes (mostly wrong item ids) and 4 were ambiguous ([audit](results/failure_audit.md)).
- For context, tau2's published runs score gpt-4.1 at 0.74 / 0.53 (retail pass^1 / pass^4). Those use a different simulated customer and all tasks, so the comparison is loose.

The whole evaluation (model selection, grader check, tuning and the final runs) cost $5.08 of a $10 cap, by the spending ledger, which over-counts slightly versus the real bill. Full table: [results/final_test_report.md](results/final_test_report.md).

Load test (10 simulated customers for 5 minutes against Docker Compose with Postgres, real model calls): 754 requests, 0 failures. p95 latency was 13 s for a first message (the agent authenticates the customer and looks up their orders over several model calls) and 3.9 s for a follow-up ([details](results/load_test.md)).

## Service

`session.py` wraps the same graph in a loop that runs tools. Any account-changing action pauses on LangGraph's `interrupt()` until a supervisor approves or declines it.

```
POST /sessions                     {"domain": "retail", "variant": "graph_review"}
POST /sessions/{id}/messages       {"content": "..."}       -> reply, or status "waiting_for_approval"
POST /sessions/{id}/approval       {"approve": true}        -> the action runs and the agent continues
GET  /sessions/{id}
```

- Sessions are LangGraph checkpoints: Postgres in Docker, SQLite locally. A paused approval survives an API restart. The store's database is rebuilt by replaying the session's tool calls.
- Declined actions reach the agent as a failed tool call with the supervisor's reason, so it can explain to the customer.
- Every request is a trace: `agent.turn` → `chat <model>` spans (tokens, cost, router/respond/review step) → `execute_tool` spans. They use the OpenTelemetry GenAI conventions, so they show up in Phoenix.
- The API has its own spending cap (`SUPPORTAGENT_MAX_COST`) and returns 503 when it's reached.

```
docker compose up --build        # API :8000/docs, Phoenix :6006, Postgres
```

Design notes, including why the reviewer fails open and the human gate fails closed: [DESIGN.md](DESIGN.md).

## Setup

```
git clone https://github.com/sierra-research/tau2-bench
python -m venv .venv && .venv\Scripts\activate
pip install -e ./tau2-bench
pip install -e ".[service,dev]"
copy .env.example .env      # OPENROUTER_API_KEY
pytest                      # 31 tests, no API calls
```

## Running the benchmark

```
python scripts/run_bench.py --domain retail --split test --trials 4 \
    --variants graph_single graph_router graph_review graph_router_review \
    --agent-model openrouter/z-ai/glm-5.3-flash \
    --user-model openrouter/deepseek/deepseek-v4.1-flash-1017 \
    --judge-model openrouter/minimax/minimax-m3 --run-name final
python scripts/make_report.py
```

- Every paid call first reserves its worst-case cost against a cap (`--max-cost`, default $10). A call that could pass the cap is never sent. The script also refuses to start if its forecast is more than what's left.
- With `--run-name`, running the same command again continues where it stopped.
- `scripts/check_judge.py` checks the retail grader model against tau2's official verdicts.
- Raw runs and the spend ledger go to `~/support-agent-data` (set `SUPPORTAGENT_DATA` to change). Tables go to `results/`.

## Load test

```
uvicorn supportagent.api:app --port 8000     # or docker compose up
locust -f loadtest/locustfile.py --host http://localhost:8000 --users 10 --spawn-rate 2 --run-time 5m --headless
```
