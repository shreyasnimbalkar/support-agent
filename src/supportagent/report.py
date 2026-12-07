"""Summaries computed from tau2's saved result JSON, so they work on old runs too."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def pass_hat_k(n: int, c: int, k: int) -> float:
    return math.comb(c, k) / math.comb(n, k)


def _pass_hat(successes: dict[str, list[bool]]) -> dict[int, float]:
    trials = min(len(v) for v in successes.values())
    out = {}
    for k in range(1, trials + 1):
        scores = [pass_hat_k(len(v), sum(v), k) for v in successes.values()]
        out[k] = sum(scores) / len(scores)
    return out


def summarize(path: str | Path) -> dict:
    """path: a tau2 results .json file, or a run folder saved in directory format."""
    path = Path(path)
    if path.is_dir():
        from tau2.data_model.simulation import Results

        data = Results.load(path).model_dump(mode="json")
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    sims = data["simulations"]
    info = data.get("info", {})

    full, db_only = defaultdict(list), defaultdict(list)
    prompt_tok = completion_tok = agent_msgs = llm_calls = 0
    reviews = rejections = unparsed = 0
    routes: Counter = Counter()
    terminations: Counter = Counter()

    infra_errors = 0
    for s in sims:
        if s.get("termination_reason") == "infrastructure_error":
            infra_errors += 1  # API failure, not the agent's fault; tau2 leaves these out too
            continue
        r = s.get("reward_info") or {}
        full[s["task_id"]].append((r.get("reward") or 0.0) >= 1 - 1e-6)
        db = r.get("db_check") or {}
        db_only[s["task_id"]].append(bool(db.get("db_match")))
        terminations[s.get("termination_reason", "?")] += 1
        for m in s.get("messages", []):
            if m.get("role") != "assistant":
                continue
            agent_msgs += 1
            usage = m.get("usage") or {}
            prompt_tok += usage.get("prompt_tokens", 0)
            completion_tok += usage.get("completion_tokens", 0)
            extra = (m.get("raw_data") or {}).get("supportagent")
            if not extra:
                llm_calls += 1
                continue
            llm_calls += extra["llm_calls"]
            for e in extra["events"]:
                if "route" in e:
                    routes[e["route"]] += 1
                if "review" in e:
                    reviews += 1
                    rejections += not e["approved"]
                    unparsed += not e["parsed"]

    n = len(sims)
    scored = max(n - infra_errors, 1)
    agent_info = info.get("agent_info", {})
    return {
        "file": Path(path).name,
        "agent": agent_info.get("implementation"),
        "agent_llm": agent_info.get("llm"),
        "user_llm": info.get("user_info", {}).get("llm"),
        "simulations": n - infra_errors,
        "infra_errors": infra_errors,
        "tasks": len(full),
        "pass_hat_k": _pass_hat(full),
        "pass_hat_k_db_only": _pass_hat(db_only),
        "agent_prompt_tokens_per_sim": prompt_tok / scored,
        "agent_completion_tokens_per_sim": completion_tok / scored,
        "agent_llm_calls_per_sim": llm_calls / scored,
        "agent_messages_per_sim": agent_msgs / scored,
        "reviews": reviews,
        "review_rejections": rejections,
        "review_unparsed": unparsed,
        "routes": dict(routes),
        "terminations": dict(terminations),
    }


def markdown_table(rows: list[dict]) -> str:
    ks = sorted({k for r in rows for k in r["pass_hat_k"]})
    head = ["agent", "tasks x trials"] + [f"pass^{k}" for k in ks] + ["pass^1 (DB only)", "agent tokens/sim", "LLM calls/sim", "review rejects"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        trials = r["simulations"] // max(r["tasks"], 1)
        cells = [r["agent"] or r["file"], f"{r['tasks']} x {trials}"]
        cells += [f"{r['pass_hat_k'].get(k, float('nan')):.3f}" for k in ks]
        cells += [
            f"{r['pass_hat_k_db_only'][1]:.3f}",
            f"{r['agent_prompt_tokens_per_sim'] + r['agent_completion_tokens_per_sim']:,.0f}",
            f"{r['agent_llm_calls_per_sim']:.1f}",
            f"{r['review_rejections']}/{r['reviews']}" if r["reviews"] else "-",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
