"""Check that each model answers and can call a tool before spending a long run on it.

    python scripts/check_models.py nvidia_nim/<model> openai/gpt-4.1-mini
"""

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

import litellm  # noqa: E402

from supportagent import budget  # noqa: E402

# Same ledger and cap as run_bench.py, so test calls count toward the $20 too.
DATA = Path(os.getenv("SUPPORTAGENT_DATA", Path.home() / "support-agent-data"))
DATA.mkdir(parents=True, exist_ok=True)
LEDGER = budget.Ledger(DATA / "spend.json", cap=10.0)

TOOL = {
    "type": "function",
    "function": {
        "name": "get_order_details",
        "description": "Look up an order by id.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
}


def check(model: str) -> None:
    request = {
        "messages": [{"role": "user", "content": "What is the status of order #W123? Use the tool."}],
        "tools": [TOOL],
        "max_tokens": 2000,
    }
    try:
        amount = budget.worst_case_cost(model, request)
        LEDGER.reserve(amount)
    except (budget.UnknownModel, budget.BudgetExceeded) as e:
        print(f"SKIP  {model}: {e}")
        return
    start = time.perf_counter()
    try:
        r = litellm.completion(model=model, timeout=120, **request)
    except Exception as e:  # report and keep going
        LEDGER.release(amount)
        print(f"FAIL  {model}: {type(e).__name__}: {str(e)[:200]}")
        return
    took = time.perf_counter() - start
    LEDGER.record(model, r.usage, reserved=amount)
    msg = r.choices[0].message
    calls = msg.tool_calls or []
    if calls and calls[0].function.name == "get_order_details":
        args = json.loads(calls[0].function.arguments or "{}")
        print(f"OK    {model}: tool call {args} in {took:.1f}s")
    else:
        print(f"WARN  {model}: answered without a tool call in {took:.1f}s: {(msg.content or '')[:120]!r}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for m in sys.argv[1:]:
        check(m)
