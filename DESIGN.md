# Design notes

## Two graphs, one agent

`graph.py` is the agent: one invocation produces the agent's next message.

```
START -> [route] -> respond -> [review] -> END
                       ^          |
                       +-rejected-+   (once at most)
```

tau2-bench drives it directly during evaluation: tau2 runs the tools and plays the customer, so the graph never touches the store's database. That keeps the benchmark honest, because the code being scored is the same code the service runs.

`session.py` wraps the same graph for production use. It adds what tau2 normally does for us:

```
START -> agent -> (text only)  -> END
           ^   -> (reads only) -> tools ----+
           |   -> (any write)  -> approve -> tools
           +--------------------------------+
```

- **tools** runs tool calls against the store database.
- **approve** calls LangGraph's `interrupt()`. The run stops, the checkpoint is saved, and the API returns the pending action. A supervisor answers later with `Command(resume=...)`, possibly from a different process. The node does nothing before `interrupt()`, so re-running it on resume is safe.
- A step cap (12 agent steps per customer message) stops tool loops. When it's hit, the agent hands off to a human.

## Router and reviewer

The **router** runs only on customer turns. It picks a specialist (in retail: pending orders, delivered orders, account), and that specialist sees every read tool plus only its own write tools. The router can't do damage by itself: it narrows which writes are possible. An unknown answer falls back to the general agent, which has every tool.

The **reviewer** runs only when a draft message calls a write tool. It checks three things against the policy:
1. Did the customer explicitly confirm?
2. Does the policy allow this action?
3. Is every argument backed by a tool result or something the customer said?

If it rejects, its reason goes back to the respond step once. If its output can't be parsed, the action is allowed (fail open), so a broken reviewer can't trap the agent in a loop. This is the opposite of the human gate in the service, which fails closed: no answer means no action.

## State and persistence

- Session state is plain JSON (tau2 message dicts), so any LangGraph checkpointer can store it: SQLite locally, Postgres in Docker Compose.
- The store's database lives in memory per session. When a process doesn't have a session's database (after a restart, or on another replica), it rebuilds it by replaying the session's successful tool calls in order. Each call is matched to the tool results that directly follow it, because models reuse ids like `call_0`.
- The tests cover approving after a simulated restart and replaying an earlier cancellation.

## Evaluation choices

- **Fair baseline.** `graph_single` uses tau2's own `llm_agent` prompt, so the other versions differ only in structure.
- **Tune, then test.** Prompts and models were picked on the train split. The test split (40 retail + 20 airline tasks) was run once, 4 tries per task.
- **pass^k.** Reported for k = 1 to 4, with 95% bootstrap CIs over tasks. Comparisons with the baseline are paired by task, which removes most of the noise that comes from task difficulty.
- **Models.** Agent: GLM-5.3-Flash. Customer simulator: DeepSeek V4.1 Flash. Retail grader: MiniMax M3. All run through OpenRouter.
  - tau2's retail grader defaults to an OpenAI model. MiniMax M3 was checked against tau2's official verdicts on 114 assertions: 93% agreement, Cohen's kappa 0.79.
  - The customer model was picked after auditing failures. MiniMax M3 as the customer sometimes broke its own script (for example, it was told to keep an item, then asked to return it). DeepSeek followed scripts more closely at half the cost.
- **API errors.** Conversations that hit API errors are excluded from scoring, as tau2 does, and re-run with `--run-name`/`--resume` until none are left.

## Spending guard

Every paid call goes through `budget.py`:
- The call's worst-case cost (prompt size plus a forced output cap) is **reserved** before it is sent.
- Actual usage is recorded afterwards.
- A call that could push the total past the cap is never sent.

The ledger is a JSON file written atomically, so totals survive crashes and add up across runs. The benchmark's cap was $10 with a stop at $9.75. The ledger reads about 30% higher than OpenRouter's real bill, so the error is on the safe side. The API has its own ledger and cap, and it returns 503 instead of exiting.

## Observability

`tracing.py` emits OpenTelemetry spans:
- `agent.turn` / `agent.approval` per request, carrying `session.id`
- `chat <model>` per LLM call, with tokens, cost, the step name (router / respond / review) and the tools offered
- `execute_tool <name>` per tool call, flagging declined actions

Attributes follow the GenAI semantic conventions (`gen_ai.*`), plus the OpenInference keys Phoenix uses for its LLM, tool and session views. Nothing is exported unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set.

## Known limits

- The store database is in memory per process and rebuilt by replay. A real deployment would call the store's real API, and the approval gate would protect that.
- The benchmark's customer is an LLM, so it makes mistakes too. Part of every failure audit was checking whether the agent or the simulator was at fault.
- The test split has 60 tasks in total. CIs are reported because differences of a few points are within noise.
