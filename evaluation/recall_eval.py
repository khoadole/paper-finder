"""Part 3 evaluation: is the recall estimate calibrated, and does the stopping rule save work?

    python -m evaluation.recall_eval outputs/validation_sampled.jsonl

Uses a finished benchmark run (no new LLM calls):
1. Calibration. On queries with known relevant papers, compare estimated recall with the
   measured recall of those known papers (treated as a sample of all relevant papers).
   Misses are split into "retrieved but never judged" (what the estimate is meant to see) and
   "never retrieved by any search" (outside its scope).
2. Stopping rule. A result is "first round" if a search found it and "expansion" if only
   citation-following did. For each target t, the adaptive policy keeps the first round when
   its estimated recall >= t, else also expands. Measured recall and expansion judging calls
   are compared with always and never expanding.
3. Yield. Known-paper sets are small, so the rule is also scored on every query by the
   relevant papers that only expansion found, against the judging calls it spent.
"""

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from evaluation.benchmark import GOLD_FILE, gold_ids, load_split  # noqa: E402

TARGETS = (0.5, 0.6, 0.7, 0.8, 0.9)
SEARCH_PREFIXES = ("s2_snippet:", "openalex_semantic:", "s2_search:", "openalex_search:", "arxiv:")
FIG_DIR = Path("report/figures")


def recall_of(results: list[dict[str, Any]], gold: dict[str, set[str]]) -> float:
    pool = {k for r in results for k in r["keys"]}
    return sum(1 for keys in gold.values() if keys & pool) / len(gold)


def expansion_calls(trace: list[str]) -> int:
    for line in trace:
        m = re.match(r"judged (\d+) citation-expansion candidates", line)
        if m:
            return int(m.group(1))
    return 0


def expansion_finds(results: list[dict[str, Any]]) -> int:
    return sum(1 for r in results if not any(t.startswith(SEARCH_PREFIXES) for t in r["found_by"]))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.recall_eval")
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.run.read_text().splitlines()]
    rows = [r for r in rows if "error" not in r and r.get("estimate_final")]
    items = {i["input"]["query_id"]: i for i in load_split(args.split)}
    resolved: dict[str, list[str]] = json.loads(GOLD_FILE.read_text())

    points: list[tuple[float, float, str]] = []
    pool_points: list[tuple[float, float, str]] = []  # vs recall within the retrieved pool
    missed_unjudged = missed_unretrieved = found_total = 0
    policy: dict[str, list[tuple[float, int]]] = {"always": [], "never": []}
    policy |= {f"adaptive@{t}": [] for t in TARGETS}
    for row in rows:
        item = items[row["query_id"]]
        gold = {g: set(resolved[g]) | {f"corpus:{g}"} for g in gold_ids(item) if resolved.get(g)}
        if not gold:
            continue
        results = row["results"]
        first = [r for r in results if any(t.startswith(SEARCH_PREFIXES) for t in r["found_by"])]
        measured = recall_of(results, gold)
        points.append((row["estimate_final"]["recall"], measured, row["type"]))
        pool = set(row["pool"])
        found_keys = {k for r in results for k in r["keys"]}
        in_pool = found_here = 0
        for keys in gold.values():
            if keys & found_keys:
                found_total += 1
                found_here += 1
                in_pool += 1
            elif keys & pool:
                missed_unjudged += 1
                in_pool += 1
            else:
                missed_unretrieved += 1
        if in_pool:
            pool_points.append((row["estimate_final"]["recall"], found_here / in_pool, row["type"]))
        exp_calls = expansion_calls(row["trace"])
        policy["always"].append((measured, exp_calls))
        policy["never"].append((recall_of(first, gold), 0))
        first_recall = row["estimate_first"]["recall"]
        for t in TARGETS:
            stop = first_recall >= t
            outcome = (recall_of(first, gold), 0) if stop else (measured, exp_calls)
            policy[f"adaptive@{t}"].append(outcome)

    est, meas = [p[0] for p in points], [p[1] for p in points]
    print(f"Calibration on {len(points)} queries with known relevant papers")
    print(
        f"  mean estimated recall {statistics.mean(est):.3f}; "
        f"mean measured recall {statistics.mean(meas):.3f}"
    )
    if len(set(est)) > 1 and len(set(meas)) > 1:
        print(f"  Pearson r = {statistics.correlation(est, meas):.3f}")
    total = found_total + missed_unjudged + missed_unretrieved
    print(
        f"  known papers: found {found_total}/{total}; missed but retrieved (unjudged) "
        f"{missed_unjudged}; never retrieved by any search {missed_unretrieved}"
    )
    for qtype in sorted({p[2] for p in points}):
        sub = [p for p in points if p[2] == qtype]
        print(
            f"  {qtype:9s} n={len(sub):2d}  estimated {statistics.mean(p[0] for p in sub):.3f}"
            f"  measured {statistics.mean(p[1] for p in sub):.3f}"
        )

    pe, pm = [p[0] for p in pool_points], [p[1] for p in pool_points]
    if pool_points:
        print(
            f"\nWithin the retrieved pool ({len(pool_points)} queries whose known papers were "
            f"retrieved): mean estimated {statistics.mean(pe):.3f}, "
            f"measured {statistics.mean(pm):.3f}"
        )
        if len(set(pe)) > 1 and len(set(pm)) > 1:
            print(f"  Pearson r = {statistics.correlation(pe, pm):.3f}")
        under = sum(1 for e, m in zip(pe, pm, strict=True) if e <= m)
        print(f"  estimate <= measured (conservative) on {under}/{len(pe)} queries")

    print("\nStopping rule (measured recall of known papers vs expansion judging calls)")
    always_calls = sum(c for _, c in policy["always"]) or 1
    for name, outcomes in policy.items():
        rec = statistics.mean(r for r, _ in outcomes)
        calls = sum(c for _, c in outcomes)
        print(
            f"  {name:13s} recall {rec:.3f}  expansion judging calls {calls:4d}  "
            f"saved {1 - calls / always_calls:5.1%}"
        )

    print("\nYield on all queries (relevant papers found only by citation expansion)")
    runs = [
        (r["estimate_first"]["recall"], expansion_calls(r["trace"]), expansion_finds(r["results"]))
        for r in rows
    ]
    calls_all = sum(c for _, c, _ in runs) or 1
    finds_all = sum(f for _, _, f in runs) or 1
    print(f"  always expand: {finds_all} finds from {calls_all} judging calls")
    for t in (0.3, *TARGETS):
        stopped = [(c, f) for e, c, f in runs if e >= t]
        calls, finds = sum(c for c, _ in stopped), sum(f for _, f in stopped)
        print(
            f"  adaptive@{t}: stops on {len(stopped):2d}/{len(runs)} queries, saves "
            f"{calls / calls_all:5.1%} of calls, loses {finds / finds_all:5.1%} of expansion finds"
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 3.6))
    colors = {"semantic": "#1f77b4", "specific": "#ff7f0e", "metadata": "#2ca02c"}
    for qtype, color in colors.items():
        xs = [p[0] for p in points if p[2] == qtype]
        ys = [p[1] for p in points if p[2] == qtype]
        if xs:
            ax.scatter(xs, ys, s=22, alpha=0.75, color=color, label=qtype)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set_xlabel("estimated recall (sampled unjudged pool)")
    ax.set_ylabel("measured recall of known papers")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = FIG_DIR / "recall_calibration.pdf"
    fig.savefig(out)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main()
