"""Final results table from the saved test-split runs, with 95% confidence intervals.

    python scripts/make_report.py [--run-name final]

CIs come from a bootstrap over tasks (the trials of a task stay together), the
usual way to put error bars on pass^k. "vs single" is a paired bootstrap of the
per-task success-rate difference against graph_single on the same tasks, so it
says whether a version's gain is bigger than run-to-run noise.
"""

import argparse
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportagent.report import pass_hat_k  # noqa: E402

DATA = Path(os.getenv("SUPPORTAGENT_DATA", Path.home() / "support-agent-data"))
VARIANTS = ["graph_single", "graph_router", "graph_review", "graph_router_review"]
B = 5000

# tau2-bench's bundled reference runs (tau2 v2 repo, results/final/, all tasks, gpt-4.1 user).
REFERENCE = {
    "retail": [("gpt-4.1", 0.74, 0.53), ("claude-3.7-sonnet", 0.79, 0.60),
               ("o4-mini", 0.71, 0.46), ("gpt-4.1-mini", 0.66, 0.39)],
    "airline": [("gpt-4.1", 0.56, 0.40), ("claude-3.7-sonnet", 0.50, 0.36),
                ("o4-mini", 0.59, 0.38), ("gpt-4.1-mini", 0.51, 0.26)],
}


def load(run_dir: Path) -> list[dict]:
    from tau2.data_model.simulation import Results

    return Results.load(run_dir).model_dump(mode="json")["simulations"]


def malformed(s: dict) -> bool:
    """The agent's own output could not be parsed (it ran into the output cap
    repeating itself). tau2 files this under infrastructure errors; we count it
    as a failure, because it is the agent's doing."""
    return (s.get("termination_reason") == "infrastructure_error"
            and (s.get("info") or {}).get("error_type") == "JSONDecodeError")


def excluded(s: dict) -> bool:
    """Real API/network errors: not scored, as in tau2."""
    return s.get("termination_reason") == "infrastructure_error" and not malformed(s)


def per_task(sims: list[dict], key: str = "full") -> dict[str, list[bool]]:
    out = defaultdict(list)
    for s in sims:
        if excluded(s):
            continue
        if malformed(s):
            out[s["task_id"]].append(False)
            continue
        r = s.get("reward_info") or {}
        ok = (r.get("reward") or 0) >= 1 - 1e-6 if key == "full" else bool((r.get("db_check") or {}).get("db_match"))
        out[s["task_id"]].append(ok)
    return out


def pass_k(tasks: dict[str, list[bool]], k: int, ids=None) -> float:
    ids = list(tasks) if ids is None else ids
    return sum(pass_hat_k(len(tasks[t]), sum(tasks[t]), k) for t in ids) / len(ids)


def ci(tasks, k, rng) -> tuple[float, float]:
    ids = list(tasks)
    vals = sorted(pass_k(tasks, k, [rng.choice(ids) for _ in ids]) for _ in range(B))
    return vals[int(0.025 * B)], vals[int(0.975 * B)]


def paired(a, b, k, rng) -> tuple[float, float, float]:
    ids = sorted(set(a) & set(b))
    diff = {t: pass_hat_k(len(a[t]), sum(a[t]), k) - pass_hat_k(len(b[t]), sum(b[t]), k) for t in ids}
    mean = sum(diff.values()) / len(ids)
    vals = sorted(sum(diff[rng.choice(ids)] for _ in ids) / len(ids) for _ in range(B))
    return mean, vals[int(0.025 * B)], vals[int(0.975 * B)]


def stats(sims: list[dict]) -> dict:
    scored = [s for s in sims if not excluded(s)]
    n = max(len(scored), 1)
    cost = calls = tokens = 0.0
    reviews = rejects = 0
    rejected_sims, rejected_ok = 0, 0
    nl_only = 0
    ends = Counter()
    for s in scored:
        r = s.get("reward_info") or {}
        ok = (r.get("reward") or 0) >= 1 - 1e-6
        ends[s.get("termination_reason")] += 1
        if not ok and (r.get("db_check") or {}).get("db_match"):
            nl_only += 1  # right final DB state, failed a communication check
        had_reject = False
        for m in s.get("messages", []):
            if m.get("role") != "assistant":
                continue
            cost += m.get("cost") or 0
            u = m.get("usage") or {}
            tokens += u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
            extra = (m.get("raw_data") or {}).get("supportagent") or {}
            calls += extra.get("llm_calls", 1)
            for e in extra.get("events", []):
                if "review" in e:
                    reviews += 1
                    if not e["approved"]:
                        rejects += 1
                        had_reject = True
        if had_reject:
            rejected_sims += 1
            rejected_ok += ok
    return {"n": len(scored), "infra": len(sims) - len(scored), "agent_cost": cost / n,
            "llm_calls": calls / n, "tokens": tokens / n, "reviews": reviews, "rejects": rejects,
            "rejected_sims": rejected_sims, "rejected_ok": rejected_ok, "nl_only": nl_only,
            "malformed": sum(malformed(s) for s in sims),
            "ends": dict(ends)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="final")
    p.add_argument("--split", default="test")
    args = p.parse_args()
    rng = random.Random(0)
    out = [f"# Results ({args.split} split)\n",
           "Agent: GLM-5.3-Flash. Customer simulator: DeepSeek V4.1 Flash. "
           "Retail grader: MiniMax M3 (93% agreement with tau2's official verdicts, kappa 0.79). "
           "pass^k = chance that all k tries of a task succeed. 95% CIs: bootstrap over tasks.\n"]
    for domain in ("retail", "airline"):
        runs = {}
        for v in VARIANTS:
            d = DATA / "runs" / f"{args.run_name}_{domain}_{args.split}_{v}"
            if d.exists():
                runs[v] = load(d)
        if not runs:
            continue
        base = per_task(runs["graph_single"]) if "graph_single" in runs else None
        out.append(f"\n## {domain}\n")
        out.append("| version | tasks x tries | pass^1 [95% CI] | pass^4 [95% CI] | pass^1 DB-only | "
                   "vs single: pass^1 change [95% CI] | vs single: pass^4 change [95% CI] | "
                   "agent LLM calls/conv | agent tokens/conv | reviewer blocks |")
        out.append("|---|---|---|---|---|---|---|---|---|---|")
        notes = []
        for v, sims in runs.items():
            t = per_task(sims)
            st = stats(sims)
            k = min(len(x) for x in t.values())
            lo1, hi1 = ci(t, 1, rng)
            lok, hik = ci(t, k, rng)
            vs = []
            for kk in (1, k):
                if base is not None and v != "graph_single":
                    m, lo, hi = paired(t, base, kk, rng)
                    vs.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                else:
                    vs.append("-")
            blocks = f"{st['rejects']}/{st['reviews']}" if st["reviews"] else "-"
            out.append(f"| {v} | {len(t)} x {k} | {pass_k(t, 1):.3f} [{lo1:.2f}, {hi1:.2f}] | "
                       f"{pass_k(t, k):.3f} [{lok:.2f}, {hik:.2f}] | {pass_k(per_task(sims, 'db'), 1):.3f} | "
                       f"{vs[0]} | {vs[1]} | {st['llm_calls']:.1f} | {st['tokens']:,.0f} | {blocks} |")
            if st["infra"]:
                notes.append(f"- {v}: {st['infra']} conversations hit API errors and are not scored.")
            if st["malformed"]:
                notes.append(f"- {v}: conversations counted as failures because the agent's output looped until "
                             f"the token cap and could not be parsed, even after tau2's 3 retries: {st['malformed']}.")
            if st["rejected_sims"]:
                notes.append(f"- {v}: conversations where the reviewer blocked an action: {st['rejected_sims']} "
                             f"({st['rejected_ok']} of them passed after the agent revised).")
            if domain == "retail" and st["nl_only"]:
                notes.append(f"- {v}: failures with the correct final database that only missed a required "
                             f"statement to the customer: {st['nl_only']}.")
        out.append("\nReference (tau2-bench's own runs, all tasks, gpt-4.1 as customer): " + "; ".join(
            f"{m} {a:.2f} / {b:.2f}" for m, a, b in REFERENCE[domain]) + " (pass^1 / pass^4). "
            "Not directly comparable: different customer model and the test split only.\n")
        out.extend(notes)
    text = "\n".join(out) + "\n"
    dest = ROOT / "results" / f"{args.run_name}_{args.split}_report.md"
    dest.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    if not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    main()
