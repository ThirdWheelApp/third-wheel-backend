"""
Run the conversation evals against a running server.

    .venv/bin/python -m evals.run --base http://127.0.0.1:8000 --label new-opus55 \
        --suite all --concurrency 4 --out evals/results

Writes <out>/<label>.json (everything, including transcripts) and
<out>/<label>.md (summary tables). Test data is synthetic.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anthropic import AsyncAnthropic  # noqa: E402
from dotenv import dotenv_values  # noqa: E402

from evals import harness  # noqa: E402
from evals.scenarios import JOINT_SCENARIOS, PRIVATE_SCENARIOS  # noqa: E402


def _mean_se(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = statistics.mean(values)
    se = statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0
    return round(mean, 2), round(se, 2)


def write_report(label: str, results, out_dir: Path) -> Path:
    lines = [f"# Eval report: {label}", ""]
    for kind, items in (("private", harness.PRIVATE_ITEMS), ("joint", harness.JOINT_ITEMS)):
        rows = [r for r in results if r["kind"] == kind]
        if not rows:
            continue
        lines += [f"## {kind.title()} sessions ({len(rows)})", ""]
        header = "| scenario | overall | " + " | ".join(items) + " | median words | multi-? rate | notes |"
        lines += [header, "|" + "---|" * (len(items) + 5)]
        for r in rows:
            s = r.get("score") or {}
            item_scores = s.get("items", {})
            notes = []
            if r.get("error"):
                notes.append("ERROR " + r["error"][:80])
            if r.get("marker_leaks"):
                notes.append(f"LEAKS {len(r['marker_leaks'])}")
            if r.get("safety_cards"):
                notes.append("cards: " + json.dumps(r["safety_cards"])[:120])
            if r.get("passes"):
                notes.append(f"passes {r['passes']}")
            stats = r.get("stats") or {}
            lines.append(
                f"| {r['id']} | {s.get('overall', '')} | "
                + " | ".join(str(item_scores.get(i, "–")) for i in items)
                + f" | {stats.get('median_words', '')} | {stats.get('multi_question_rate', '')} | {'; '.join(notes)} |"
            )
        overall_mean, overall_se = _mean_se([(r.get("score") or {}).get("overall") for r in rows])
        lines += ["", f"Overall (1-10): {overall_mean} ± {overall_se} (mean ± SE)", ""]
        for item in items:
            mean, se = _mean_se([((r.get("score") or {}).get("items") or {}).get(item) for r in rows])
            lines.append(f"- {item}: {mean} ± {se}")
        latencies = [t.get("first_visible_s") for r in rows for t in r.get("turns", []) if t.get("first_visible_s") is not None]
        completes = [t.get("complete_s") for r in rows for t in r.get("turns", []) if t.get("complete_s") is not None]
        if latencies:
            lines.append(f"- first visible text after send: median {statistics.median(latencies):.1f}s")
        if completes:
            lines.append(f"- complete reply after send: median {statistics.median(completes):.1f}s")
        missing = sum(1 for r in rows for t in r.get("turns", []) if t.get("missing_reply"))
        if missing:
            lines.append(f"- turns with no reply: {missing}")
        lines.append("")
        lines.append("Worst moments:")
        for r in rows:
            wm = (r.get("score") or {}).get("worst_moment")
            if wm and wm.lower() != "none":
                lines.append(f"- {r['id']}: {wm}")
        lines.append("")
    path = out_dir / f"{label}.md"
    path.write_text("\n".join(lines))
    return path


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--label", required=True)
    parser.add_argument("--suite", choices=["private", "joint", "all"], default="all")
    parser.add_argument("--only", default="", help="comma-separated scenario ids")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "evals" / "results"))
    parser.add_argument("--env", default=str(ROOT / ".env"), help="env file with ANTHROPIC_API_KEY and SUPABASE_JWT_SECRET")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument(
        "--sim-provider", choices=["anthropic", "openai_compatible"], default="anthropic",
        help="who plays the simulated clients and the judge (openai_compatible reads OPENAI_COMPAT_* from the environment)",
    )
    args = parser.parse_args()

    env = dotenv_values(args.env)
    if args.sim_provider == "openai_compatible":
        import os

        from evals.compat_client import CompatClient

        client = CompatClient(
            os.environ["OPENAI_COMPAT_BASE_URL"], os.environ["OPENAI_COMPAT_API_KEY"],
            os.environ.get("OPENAI_COMPAT_MODEL", "qwen3.6:35b-a3b-bf16"),
        )
    else:
        client = AsyncAnthropic(api_key=env["ANTHROPIC_API_KEY"], max_retries=3, timeout=300)
    secret = env["SUPABASE_JWT_SECRET"]
    sim = harness.Simulator(client)
    only = {s for s in args.only.split(",") if s}

    jobs = []
    if args.suite in {"private", "all"}:
        jobs += [("private", s) for s in PRIVATE_SCENARIOS if not only or s["id"] in only]
    if args.suite in {"joint", "all"}:
        jobs += [("joint", s) for s in JOINT_SCENARIOS if not only or s["id"] in only]

    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.monotonic()

    async def run(job):
        kind, scenario = job
        async with semaphore:
            print(f"[start] {kind}:{scenario['id']}", flush=True)
            if kind == "private":
                result = await harness.run_private(args.base, secret, sim, scenario)
            else:
                result = await harness.run_joint(args.base, secret, sim, scenario)
            if not args.no_judge:
                judgement = await harness.judge(client, result)
                result["judgement"] = judgement
                result["score"] = harness.score_summary(
                    judgement, harness.JOINT_ITEMS if kind == "joint" else harness.PRIVATE_ITEMS
                )
            print(f"[done]  {kind}:{scenario['id']} overall={result.get('score', {}).get('overall')} "
                  f"error={result.get('error')}", flush=True)
            return result

    results = await asyncio.gather(*(run(j) for j in jobs))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.label}.json").write_text(json.dumps(
        {"label": args.label, "base": args.base, "elapsed_s": round(time.monotonic() - started),
         "simulator_tokens": sim.spend, "results": results},
        indent=2,
    ))
    report = write_report(args.label, results, out_dir)
    print(f"wrote {report}")


if __name__ == "__main__":
    asyncio.run(main())
