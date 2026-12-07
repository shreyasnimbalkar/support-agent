"""Run one or more agent variants on a tau2 domain and save the results.

Example:
    python scripts/run_bench.py --domain retail --split train --num-tasks 5 --trials 1 \
        --variants graph_single graph_router_review \
        --agent-model nvidia_nim/<model> --user-model openai/gpt-4.1 --judge-model openai/gpt-4.1-mini

Paid calls are capped by --max-cost (default $10) across all runs; see supportagent/budget.py.
A run stopped by the cap can be continued later with --resume runs/<run folder>.
"""

import argparse
import json
import os
import sys

# tau2 writes result files with the platform default encoding, which on Windows
# is cp1252 and crashes on characters like arrows in model replies. UTF-8 mode
# makes every open() and the console use UTF-8, so relaunch in it.
if not sys.flags.utf8_mode:
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
# Runs and the spend ledger live outside the repo (and outside OneDrive, which locks
# files while syncing). Override with SUPPORTAGENT_DATA.
DATA = Path(os.getenv("SUPPORTAGENT_DATA", Path.home() / "support-agent-data"))

import tau2.evaluator.evaluator_nl_assertions as nl_eval  # noqa: E402
import tau2.utils.llm_utils as llm_utils  # noqa: E402
from tau2.data_model.semantic_communication import (  # noqa: E402
    CommunicateScoring,
    SemanticCommunicateSettings,
)
from tau2.data_model.simulation import TextRunConfig  # noqa: E402
from tau2.runner import get_tasks, run_tasks  # noqa: E402

from supportagent import budget  # noqa: E402
from supportagent.report import markdown_table, summarize  # noqa: E402
from supportagent.tau_agent import register  # noqa: E402

# Rough tokens per conversation, from tau2's bundled gpt-4.1 runs plus ~20% for
# the router/reviewer calls. Output is tripled to leave room for reasoning tokens.
KEY_FOR_PROVIDER = {
    "nvidia_nim": "NVIDIA_NIM_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
}

PER_CONVERSATION = {"agent": (70_000, 3_600), "user": (6_000, 900), "judge": (5_000, 1_200)}


class RateLimiter:
    """Sliding-window requests-per-minute cap, shared across threads."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self.times: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.times and now - self.times[0] >= 60:
                    self.times.popleft()
                if len(self.times) < self.rpm:
                    self.times.append(now)
                    return
                delay = 60 - (now - self.times[0])
            time.sleep(delay)


def limit_requests(rpm_by_provider: dict[str, int], default_rpm: int) -> None:
    """Every LLM call in tau2 (agent, user simulator, judges) goes through
    llm_utils.completion, so one wrapper rate-limits all of them."""
    limiters: dict[str, RateLimiter] = {}
    lock = threading.Lock()
    original = llm_utils.completion

    def limited(*args, **kwargs):
        provider = str(kwargs.get("model", "")).split("/")[0]
        with lock:
            if provider not in limiters:
                limiters[provider] = RateLimiter(rpm_by_provider.get(provider, default_rpm))
        limiters[provider].wait()
        return original(*args, **kwargs)

    llm_utils.completion = limited


def forecast(models: dict[str, str], conversations: int, domain: str) -> float:
    total = 0.0
    for role, model in models.items():
        prices = budget.price_of(model)
        if prices is None or (role == "judge" and domain != "retail"):
            continue
        tin, tout = PER_CONVERSATION[role]
        total += conversations * (tin * prices[0] + tout * prices[1]) / 1_000_000
    return total


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="retail", choices=["retail", "airline"])
    p.add_argument("--split", default="train", help="train for development, test for reported numbers")
    p.add_argument("--variants", nargs="+", default=["graph_single"],
                   help="graph_single, graph_router, graph_review, graph_router_review, or tau2's llm_agent")
    p.add_argument("--agent-model", required=True)
    p.add_argument("--user-model", required=True)
    p.add_argument("--judge-model", required=True, help="grades retail NL assertions (and communicate info if --communicate semantic)")
    p.add_argument("--agent-args", default='{"temperature": 0.0}')
    p.add_argument("--user-args", default='{"temperature": 0.0}')
    p.add_argument("--communicate", default="substring", choices=["substring", "semantic"])
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--num-tasks", type=int)
    p.add_argument("--task-ids", nargs="+")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--rpm", type=int, default=30, help="default requests/minute per provider")
    p.add_argument("--provider-rpm", default='{"openrouter": 300}',
                   help="per-provider override; OpenRouter has no hard limit on paid models")
    p.add_argument("--max-cost", type=float, default=10.0, help="total USD cap on paid calls, across all runs")
    p.add_argument("--margin", type=float, default=0.25, help="paid calls stop at max-cost minus this")
    p.add_argument("--allow-partial", action="store_true", help="start even if the forecast exceeds what is left")
    p.add_argument("--resume", type=Path, help="continue a stopped run (one variant, same settings)")
    p.add_argument("--dry-run", action="store_true", help="print the plan and forecast, send nothing")
    p.add_argument("--run-name", help="fixed run name: running the same command again continues it "
                   "(and re-runs conversations that hit API errors)")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    models = {"agent": args.agent_model, "user": args.user_model, "judge": args.judge_model}
    try:
        for m in models.values():
            budget.price_of(m)
    except budget.UnknownModel as e:
        sys.exit(str(e))
    missing = sorted({KEY_FOR_PROVIDER[m.split("/")[0]] for m in models.values()
                      if m.split("/")[0] in KEY_FOR_PROVIDER and not os.getenv(KEY_FOR_PROVIDER[m.split("/")[0]])})
    if missing and not args.dry_run:
        sys.exit(f"Missing in .env: {', '.join(missing)}")
    if args.resume and len(args.variants) != 1:
        sys.exit("--resume continues one run, so pass exactly one variant")

    tasks = get_tasks(args.domain, task_split_name=args.split, task_ids=args.task_ids, num_tasks=args.num_tasks)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")

    def run_dir_for(variant: str) -> Path:
        if args.resume:
            return args.resume
        if args.run_name:
            return DATA / "runs" / f"{args.run_name}_{args.domain}_{args.split}_{variant}"
        return DATA / "runs" / f"{stamp}_{args.domain}_{args.split}_{variant}{'_' + args.tag if args.tag else ''}"

    def finished(run_dir: Path) -> int:
        """Conversations already saved (API-error ones get re-run, so they don't count)."""
        done = 0
        for f in (run_dir / "simulations").glob("*.json"):
            if '"infrastructure_error"' not in f.read_text(encoding="utf-8")[-3000:]:
                done += 1
        return done

    total = len(tasks) * args.trials * len(args.variants)
    already = sum(finished(run_dir_for(v)) for v in args.variants)
    conversations = total - already
    DATA.mkdir(parents=True, exist_ok=True)
    ledger = budget.Ledger(DATA / "spend.json", cap=args.max_cost, margin=args.margin)
    estimate = forecast(models, conversations, args.domain)
    print(f"{len(tasks)} {args.domain}/{args.split} tasks x {args.trials} trials x {len(args.variants)} variants "
          f"= {total} conversations" + (f" ({already} already done, {conversations} to go)" if already else ""))
    print(f"spent so far ${ledger.total:.2f} of ${args.max_cost:.2f}; this run is forecast at about ${estimate:.2f}")
    if estimate > ledger.remaining and not args.allow_partial:
        sys.exit(f"Forecast ${estimate:.2f} is more than the ${ledger.remaining:.2f} left before the stop. "
                 "Run fewer tasks, or pass --allow-partial to run until the cap stops it.")

    if args.dry_run:
        return

    register()
    limit_requests(json.loads(args.provider_rpm), args.rpm)
    budget.install(ledger)  # outermost: the budget is checked before waiting on the rate limit

    # tau2 pins its NL-assertion judge to an OpenAI model; point it at ours.
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS = args.judge_model
    # JSON mode: tau2 parses the reply with json.loads, so code fences would crash it.
    nl_eval.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {"temperature": 0.0, "response_format": {"type": "json_object"}}

    if args.communicate == "semantic":
        scoring = CommunicateScoring(
            scorer="semantic",
            judge=SemanticCommunicateSettings(model=args.judge_model, model_args={"temperature": 0.0}),
        )
    else:
        scoring = CommunicateScoring(scorer="substring")

    summaries = []
    for variant in args.variants:
        config = TextRunConfig(
            domain=args.domain,
            agent=variant,
            llm_agent=args.agent_model,
            llm_args_agent=json.loads(args.agent_args),
            user="user_simulator",
            llm_user=args.user_model,
            llm_args_user=json.loads(args.user_args),
            num_trials=args.trials,
            max_concurrency=args.concurrency,
            communicate_scoring=scoring,
            task_split_name=args.split,
            auto_resume=bool(args.resume) or bool(args.run_name and run_dir_for(variant).exists()),
            max_retries=3,
            retry_delay=30.0,  # rate-limit errors need more than tau2's 1s default
            log_level="ERROR",
        )
        run_dir = run_dir_for(variant)
        if args.resume is None and args.run_name is None and run_dir.exists():
            sys.exit(f"{run_dir} already exists; pass --resume {run_dir} to continue it")
        # One file per conversation, so a hard stop can never leave a half-written results file.
        spent_before = ledger.total
        run_tasks(config, tasks, save_path=run_dir / "results.json", results_format="dir",
                  console_display=False)
        summary = summarize(run_dir)
        summaries.append(summary)
        per_conv = (ledger.total - spent_before) / max(summary["simulations"], 1)
        print(f"{variant} done: measured ${per_conv:.4f} per conversation; spent so far ${ledger.total:.2f}")
        if summary["infra_errors"]:
            print(f"  {summary['infra_errors']} conversations ended in an error (API failure, or agent output "
                  f"that could not be parsed); see scripts/make_report.py for how each kind is scored. "
                  f"Re-run API failures with --resume {run_dir}")

    table = markdown_table(summaries)
    print("\n" + table)
    out = ROOT / "results" / f"{args.run_name or stamp}_{args.domain}_{args.split}.md"
    out.write_text(
        f"agent model: {args.agent_model}\nuser model: {args.user_model}\njudge model: {args.judge_model}\n"
        f"communicate scoring: {args.communicate}\n\n{table}\n",
        encoding="utf-8",
    )
    print(f"\nsaved {out.relative_to(ROOT)}; total paid spend ${ledger.total:.2f}")


if __name__ == "__main__":
    main()
