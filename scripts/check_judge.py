"""How well does a cheaper model agree with tau2's official NL-assertion grader?

Re-grades conversations from tau2's bundled retail runs, whose official verdicts
are stored in the results, and reports agreement and Cohen's kappa.

    python scripts/check_judge.py openrouter/minimax/minimax-m3 --max-sims 80
"""

import argparse
import glob
import json
import os
import random
import sys

# tau2 writes result files with the platform default encoding, which on Windows
# is cp1252 and crashes on characters like arrows in model replies. UTF-8 mode
# makes every open() and the console use UTF-8, so relaunch in it.
if not sys.flags.utf8_mode:
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA = Path(os.getenv("SUPPORTAGENT_DATA", Path.home() / "support-agent-data"))

import tau2.evaluator.evaluator_nl_assertions as nl_eval  # noqa: E402
from tau2.data_model.simulation import SimulationRun  # noqa: E402

from supportagent import budget  # noqa: E402

RESULTS = "C:/Users/Shreyas/tau2-bench/data/tau2/results/final/*_retail_*_4trials.json"
JUDGE_ARGS = {"temperature": 0.0, "response_format": {"type": "json_object"}}


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--max-sims", type=int, default=80)
    p.add_argument("--max-cost", type=float, default=10.0)
    args = p.parse_args()

    sims = []
    for f in sorted(glob.glob(RESULTS)):
        for s in json.loads(Path(f).read_text(encoding="utf-8"))["simulations"]:
            if (s.get("reward_info") or {}).get("nl_assertions"):
                sims.append(s)
    # Keep every conversation with a failed assertion (the rare, important case), then fill up.
    with_fail = [s for s in sims if any(not a["met"] for a in s["reward_info"]["nl_assertions"])]
    rest = [s for s in sims if s not in with_fail]
    random.Random(0).shuffle(rest)
    picked = (with_fail + rest)[: args.max_sims]
    print(f"{len(sims)} graded conversations available; re-grading {len(picked)} "
          f"({len(with_fail)} contain a failed assertion)")

    ledger = budget.Ledger(DATA / "spend.json", cap=args.max_cost)
    budget.install(ledger)
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS = args.model
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS_ARGS = JUDGE_ARGS
    spent_before = ledger.total

    def grade(s):
        sim = SimulationRun.model_validate(s)
        official = s["reward_info"]["nl_assertions"]
        try:
            checks = nl_eval.NLAssertionsEvaluator.evaluate_nl_assertions(
                sim.messages, [a["nl_assertion"] for a in official]
            )
        except Exception as e:
            return None, f"{type(e).__name__}: {str(e)[:120]}"
        if len(checks) != len(official):
            return None, f"returned {len(checks)} verdicts for {len(official)} assertions"
        return [(a["met"], c.met) for a, c in zip(official, checks)], None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(grade, picked))

    pairs, errors = [], []
    for r, err in results:
        if err:
            errors.append(err)
        else:
            pairs.extend(r)
    if not pairs:
        sys.exit(f"no usable verdicts; errors: {errors[:5]}")
    off = [a for a, _ in pairs]
    new = [b for _, b in pairs]
    agree = sum(a == b for a, b in pairs) / len(pairs)
    fails = [(a, b) for a, b in pairs if not a]
    print(f"\nassertions compared: {len(pairs)}  (unusable conversations: {len(errors)})")
    print(f"agreement with official grader: {agree:.1%}")
    print(f"Cohen's kappa: {kappa(off, new):.2f}")
    if fails:
        print(f"official 'failed' assertions also failed by {args.model}: "
              f"{sum(not b for _, b in fails)}/{len(fails)}")
    passes = [(a, b) for a, b in pairs if a]
    print(f"official 'passed' assertions also passed: {sum(b for _, b in passes)}/{len(passes)}")
    for e in errors[:5]:
        print("  error:", e)
    print(f"cost of this check: ${ledger.total - spent_before:.3f}; total spent ${ledger.total:.3f}")


if __name__ == "__main__":
    main()
