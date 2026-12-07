import types

import pytest

from supportagent import budget


def usage(prompt, completion):
    return types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def test_prices():
    assert budget.price_of("nvidia_nim/moonshotai/kimi-k3") is None
    assert budget.price_of("openrouter/minimax/minimax-m3:free") is None
    assert budget.price_of("openai/gpt-4.1") == (2.00, 8.00)
    assert budget.price_of("gpt-4.1-mini-2025-04-14") == (0.40, 1.60)  # bare name = OpenAI
    assert budget.price_of("openai/responses/gpt-5.4-mini") == (0.75, 4.50)  # tau2's gpt-5 rewrite


@pytest.mark.parametrize("model", ["openai/gpt-5.4-pro", "openrouter/minimax/minimax-m4", "anthropic/claude-x", "gemini/x"])
def test_unknown_models_are_refused_not_counted_as_free(model):
    with pytest.raises(budget.UnknownModel):
        budget.price_of(model)


def test_ledger_prices_calls_and_persists(tmp_path):
    path = tmp_path / "spend.json"
    ledger = budget.Ledger(path, cap=20)
    cost = ledger.record("openai/gpt-4.1", usage(1_000_000, 100_000))
    assert cost == pytest.approx(2.00 + 0.80)
    assert ledger.record("nvidia_nim/x", usage(10**9, 10**9)) == 0
    again = budget.Ledger(path, cap=20)  # a new run sees what earlier runs spent
    assert again.total == pytest.approx(2.80)
    assert again.data["paid_calls"] == 1


def test_missing_usage_is_still_charged(tmp_path):
    ledger = budget.Ledger(tmp_path / "s.json", cap=20)
    assert ledger.record("openai/gpt-4.1", None) == budget.UNKNOWN_USAGE_CHARGE


def test_reservation_refuses_a_call_that_could_pass_the_cap(tmp_path):
    ledger = budget.Ledger(tmp_path / "s.json", cap=10, margin=0.25)
    ledger.data["total_usd"] = 9.70
    ledger.reserve(0.04)  # 9.74 <= 9.75
    with pytest.raises(budget.BudgetExceeded):
        ledger.reserve(0.02)  # 9.76 would pass the stop
    ledger.release(0.04)
    ledger.reserve(0.05)


def test_worst_case_is_an_upper_bound():
    kwargs = {"messages": [{"role": "user", "content": "x" * 30_000}], "max_tokens": 1000}
    # 30k chars / 3 = 10k tokens at $0.30/M + 1000 at $1.20/M
    assert budget.worst_case_cost("openrouter/minimax/minimax-m3", kwargs) == pytest.approx(0.0042, rel=0.01)
    assert budget.worst_case_cost("nvidia_nim/minimaxai/minimax-m3", kwargs) == 0


def fake_api(sent, prompt=100_000, completion=1_000):
    def completion_fn(**kwargs):
        sent.append(kwargs)
        return types.SimpleNamespace(usage=usage(prompt, completion))
    return completion_fn


def test_guard_caps_output_and_blocks_when_full(tmp_path, monkeypatch):
    import tau2.utils.llm_utils as llm_utils

    sent, stops = [], []
    monkeypatch.setattr(llm_utils, "completion", fake_api(sent))
    ledger = budget.Ledger(tmp_path / "s.json", cap=1.0, margin=0.25)
    budget.install(ledger, on_exceed=stops.append)

    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(budget.BudgetExceeded):
        for _ in range(1000):
            llm_utils.completion(model="openrouter/minimax/minimax-m3", messages=msgs)
    assert sent[0]["max_tokens"] == budget.MAX_OUTPUT_TOKENS
    assert stops
    assert ledger.total <= 0.75
    n = len(sent)
    llm_utils.completion(model="nvidia_nim/minimaxai/minimax-m3", messages=msgs)  # free: never blocked
    assert len(sent) == n + 1


def test_failed_calls_release_their_reservation(tmp_path, monkeypatch):
    import tau2.utils.llm_utils as llm_utils

    def broken(**kwargs):
        raise TimeoutError("provider down")
    monkeypatch.setattr(llm_utils, "completion", broken)
    ledger = budget.Ledger(tmp_path / "s.json", cap=10)
    budget.install(ledger, on_exceed=lambda m: None)
    with pytest.raises(TimeoutError):
        llm_utils.completion(model="openrouter/minimax/minimax-m3", messages=[])
    assert ledger.reserved == 0 and ledger.total == 0


def test_total_never_passes_cap_under_concurrency(tmp_path, monkeypatch):
    """8 threads race; even if every call used its full output cap, spend stays under the cap."""
    import threading
    import time
    import tau2.utils.llm_utils as llm_utils

    def slow_worst_case(**kwargs):
        time.sleep(0.001)
        chars = len(__import__("json").dumps(kwargs["messages"]))
        return types.SimpleNamespace(usage=usage(chars // 3, kwargs["max_tokens"]))

    monkeypatch.setattr(llm_utils, "completion", slow_worst_case)
    ledger = budget.Ledger(tmp_path / "s.json", cap=2.0, margin=0.25)
    budget.install(ledger, on_exceed=lambda m: None)
    msgs = [{"role": "user", "content": "y" * 20_000}]

    def worker():
        try:
            while True:
                llm_utils.completion(model="openrouter/minimax/minimax-m3", messages=msgs)
        except budget.BudgetExceeded:
            pass

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert 1.70 < ledger.total <= 1.75  # used nearly all of it, never more
