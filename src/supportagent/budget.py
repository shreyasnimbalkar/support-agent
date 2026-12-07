"""Hard spending cap for paid API calls.

Every LLM call in a run (agent, user simulator, judges) passes through tau2's
llm_utils.completion. install() wraps it so that each paid call is checked
before it is sent and priced from the token usage the API returns. The running
total lives in spend.json at the project root and carries over between runs,
so the cap is for the whole project, not for one run.

Costs are counted at the full input price (no prompt-caching discount), so the
ledger reads a little higher than the real bill, never lower.
"""

import json
import os
import re
import sys
import threading
from pathlib import Path

# USD per 1M tokens (input, output), keyed by LiteLLM model name.
# OpenAI: https://developers.openai.com/api/docs/pricing (standard tier, checked 2026-12-06)
# OpenRouter paid models: add the price from the model's openrouter.ai page before using
# it; where providers differ, use the highest listed price.
PRICES = {
    "openai/gpt-4.1": (2.00, 8.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-5.4": (2.50, 15.00),
    "openai/gpt-5.4-mini": (0.75, 4.50),
    "openai/gpt-5.4-nano": (0.20, 1.25),
    "openai/gpt-5.5": (5.00, 30.00),
    # https://openrouter.ai/minimax/minimax-m3 lists $0.23/$0.96; a provider page lists
    # $0.30/$1.20. The higher one is used (checked 2026-12-06).
    "openrouter/minimax/minimax-m3": (0.30, 1.20),
    # From OpenRouter's model list (openrouter.ai/api/v1/models), 2026-12-06.
    # Pinned snapshots only, so the model can't change in the middle of the project.
    "openrouter/z-ai/glm-5.3-flash": (0.036, 0.081),
    "openrouter/deepseek/deepseek-v4.1-flash-1017": (0.020, 0.200),
}
# Output cap put on every paid call, so its worst-case cost is known in advance.
# Leaves room for reasoning models' thinking tokens.
MAX_OUTPUT_TOKENS = 16000
# Providers used only with free-tier keys in this project.
FREE_PROVIDERS = {"nvidia_nim", "groq", "ollama", "ollama_chat"}
# Charged when a paid response comes back without token usage.
UNKNOWN_USAGE_CHARGE = 0.05


class BudgetExceeded(RuntimeError):
    pass


class UnknownModel(ValueError):
    pass


def price_of(model: str) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens, or None for a free model.
    Raises UnknownModel rather than guessing, so nothing paid is counted as free."""
    provider, _, name = model.partition("/") if "/" in model else ("openai", "", model)
    if provider in FREE_PROVIDERS:
        return None
    if provider == "openrouter" and name.endswith(":free"):
        return None
    if provider == "openai":
        # tau2 sends gpt-5 models through the Responses API as openai/responses/<name>
        name = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", name.removeprefix("responses/"))
    key = f"{provider}/{name}"
    if key in PRICES:
        return PRICES[key]
    raise UnknownModel(
        f"Don't know whether {model!r} costs money. Add its price to PRICES "
        "or its provider to FREE_PROVIDERS in supportagent/budget.py."
    )


def worst_case_cost(model: str, kwargs: dict) -> float:
    """Upper bound for one call, before it is sent: prompt size estimated at
    3 characters per token (real text averages about 4) plus the full output cap."""
    prices = price_of(model)
    if prices is None:
        return 0.0
    chars = len(json.dumps(kwargs.get("messages"), default=str))
    chars += len(json.dumps(kwargs.get("tools"), default=str))
    max_out = kwargs.get("max_tokens") or MAX_OUTPUT_TOKENS
    return (chars / 3 * prices[0] + max_out * prices[1]) / 1_000_000


class Ledger:
    def __init__(self, path: Path, cap: float, margin: float = 0.25):
        """Before a paid call is sent, its worst-case cost is reserved. The call
        is refused if spent + reserved + that would pass cap - margin, so the
        total can't go over the cap even with several calls in flight."""
        self.path = Path(path)
        self.cap = cap
        self.margin = margin
        self.lock = threading.Lock()
        self.reserved = 0.0
        self.data = {"total_usd": 0.0, "paid_calls": 0, "by_model": {}}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))

    @property
    def total(self) -> float:
        return self.data["total_usd"]

    @property
    def remaining(self) -> float:
        return max(0.0, self.cap - self.margin - self.total - self.reserved)

    def reserve(self, amount: float) -> None:
        with self.lock:
            if self.total + self.reserved + amount > self.cap - self.margin:
                raise BudgetExceeded(
                    f"Spent ${self.total:.2f} of the ${self.cap:.2f} cap; the next call could cost "
                    f"up to ${amount:.3f}, which would pass the ${self.cap - self.margin:.2f} stop."
                )
            self.reserved += amount

    def release(self, amount: float) -> None:
        with self.lock:
            self.reserved = max(0.0, self.reserved - amount)

    def check(self) -> None:
        self.reserve(0.0)

    def record(self, model: str, usage, reserved: float = 0.0) -> float:
        prices = price_of(model)
        if prices is None:
            return 0.0
        prompt = getattr(usage, "prompt_tokens", None) if usage is not None else None
        completion = getattr(usage, "completion_tokens", None) if usage is not None else None
        if prompt is None or completion is None:
            cost = max(UNKNOWN_USAGE_CHARGE, reserved)
        else:
            cost = (prompt * prices[0] + completion * prices[1]) / 1_000_000
        with self.lock:
            self.reserved = max(0.0, self.reserved - reserved)
            self.data["total_usd"] += cost
            self.data["paid_calls"] += 1
            m = self.data["by_model"].setdefault(model, {"usd": 0.0, "calls": 0})
            m["usd"] += cost
            m["calls"] += 1
            self._save()
        return cost

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)


def _hard_stop(message: str) -> None:
    print(f"\nBUDGET STOP: {message}\nFinished conversations are saved; nothing else was sent.", file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(3)  # end every thread now so no more paid calls go out


def register_prices_with_litellm() -> None:
    """Tell LiteLLM our prices so tau2's own cost fields work (and it stops
    logging an error for every call to a model it has no price for)."""
    import litellm

    litellm.register_model({
        model: {
            "input_cost_per_token": pin / 1_000_000,
            "output_cost_per_token": pout / 1_000_000,
            "litellm_provider": model.split("/")[0],
            "mode": "chat",
        }
        for model, (pin, pout) in PRICES.items()
    })


def install(ledger: Ledger, on_exceed=_hard_stop) -> None:
    import tau2.utils.llm_utils as llm_utils

    register_prices_with_litellm()
    original = llm_utils.completion

    def guarded(*args, **kwargs):
        model = str(kwargs.get("model", ""))
        if price_of(model) is None:
            return original(*args, **kwargs)
        # Cap output so a call can never cost more than what was reserved for it.
        kwargs["max_tokens"] = min(kwargs.get("max_tokens") or MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS)
        amount = worst_case_cost(model, kwargs)
        try:
            ledger.reserve(amount)
        except BudgetExceeded as e:
            on_exceed(str(e))
            raise
        try:
            response = original(*args, **kwargs)
        except Exception:
            ledger.release(amount)  # failed requests are not billed
            raise
        ledger.record(model, getattr(response, "usage", None), reserved=amount)
        return response

    llm_utils.completion = guarded
