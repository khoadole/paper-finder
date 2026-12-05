"""Run the agent on PaperFindingBench (AstaBench) and score it.

    python -m evaluation.benchmark --split validation --limit 40 --name full   (40 per type)
    python -m evaluation.benchmark --split validation --limit 40 --name no_expansion --no-expansion

Scoring, per query type:
- specific / metadata: the benchmark lists the complete answer set (`corpus_ids`), so we report
  exact recall (and recall@10).
- semantic: the benchmark lists some known-relevant papers (`known_to_be_good`, often empty)
  plus weighted relevance criteria. We report recall of the known papers, and precision@10 from
  an independent LLM judge that applies the BENCHMARK's criteria (not the agent's own), so the
  agent is not grading itself.
Gold papers are Semantic Scholar CorpusIds; they are matched to our results through DOI, arXiv
ID or normalized title, looked up once with the Semantic Scholar batch API (cached).
"""

import argparse
import asyncio
import json
import logging
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from paperfinder.agent import (
    ALL_SOURCES,
    LABEL_POINTS,
    AgentConfig,
    CriterionJudgement,
    Judged,
    _paper_text,
)
from paperfinder.config import ROOT
from paperfinder.llm import LLM
from paperfinder.models import Paper, normalize_title
from paperfinder.runtime import open_agent
from paperfinder.sources import Sources

log = logging.getLogger("evaluation")
BENCH_DIR = ROOT / "data" / "benchmarks"
OUT_DIR = ROOT / "outputs"
# Gemini pricing used for cost estimates (USD per 1M tokens), gemini-3.5-flash-lite.
PRICE_IN, PRICE_OUT = 0.30, 2.50


def load_split(split: str) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads((BENCH_DIR / f"pfb_{split}_2025_05.json").read_text())
    return data


def gold_ids(item: dict[str, Any]) -> list[str]:
    criteria = item["scorer_criteria"]
    return [str(i) for i in criteria.get("corpus_ids") or criteria.get("known_to_be_good") or []]


GOLD_FILE = BENCH_DIR / "pfb_gold_resolved.json"


async def resolve_gold(sources: Sources, ids: list[str]) -> dict[str, set[str]]:
    """CorpusId -> identity keys (DOI, arXiv, title) used to match our results.

    Needed once, so it is patient (Semantic Scholar throttles hard), and the result is saved to
    a file that later runs reuse.
    """
    saved: dict[str, list[str]] = json.loads(GOLD_FILE.read_text()) if GOLD_FILE.exists() else {}
    missing = [i for i in ids if i not in saved]
    for start in range(0, len(missing), 400):
        chunk = missing[start : start + 400]
        for attempt in range(1, 21):
            try:
                papers = await sources.s2_batch([f"CorpusId:{i}" for i in chunk])
                break
            except RuntimeError:
                log.info("gold lookup throttled (attempt %d), waiting 30s", attempt)
                await asyncio.sleep(30)
        else:
            raise RuntimeError("could not resolve gold papers from Semantic Scholar")
        for corpus_id, paper in zip(chunk, papers, strict=True):
            saved[corpus_id] = sorted(identity_keys(paper)) if paper else []
        GOLD_FILE.write_text(json.dumps(saved))
    return {i: set(saved[i]) | {f"corpus:{i}"} for i in ids if saved.get(i)}


def identity_keys(p: Paper) -> set[str]:
    keys = {"title:" + normalize_title(p.title)}
    if p.doi:
        keys.add("doi:" + p.doi.lower())
    if p.arxiv_id:
        keys.add("arxiv:" + p.arxiv_id.split("v")[0])
    if p.corpus_id:
        keys.add(f"corpus:{p.corpus_id}")
    return keys


def recall(found: list[set[str]], gold: dict[str, set[str]], k: int | None = None) -> float | None:
    """Share of gold papers present among the first k results (all results if k is None)."""
    if not gold:
        return None
    pool = set().union(*found[:k]) if found else set()
    hits = sum(1 for keys in gold.values() if keys & pool)
    return hits / len(gold)


# --- independent precision judge (benchmark criteria) ----------------------------------------


class BenchVerdict(BaseModel):
    criteria: list[CriterionJudgement]


BENCH_JUDGE_SYSTEM = """\
You are an expert annotator checking whether a paper satisfies each relevance criterion of a
literature search request. Label each criterion "perfect" (clearly satisfied), "somewhat"
(partly or indirectly) or "not". Leave evidence empty. Use only the paper text shown.
"""


async def bench_relevance(llm: LLM, item: dict[str, Any], paper: Paper) -> float:
    criteria = item["scorer_criteria"]["relevance_criteria"]
    text = "\n".join(f"- {c['name']}: {c['description']}" for c in criteria)
    prompt = (
        f"Request: {item['input']['query']}\n\nCriteria:\n{text}\n\nPaper:\n{_paper_text(paper)}"
    )
    verdict = await llm.structured("bench_judge", BENCH_JUDGE_SYSTEM, prompt, BenchVerdict)
    weights = {c["name"]: c["weight"] for c in criteria}
    score = sum(float(weights.get(c.name, 0)) * LABEL_POINTS[c.label] for c in verdict.criteria)
    return min(1.0, score)


# --- run -------------------------------------------------------------------------------------


def select(items: list[dict[str, Any]], limit_per_type: int) -> list[dict[str, Any]]:
    """The first `limit_per_type` queries of each type (semantic, specific, metadata)."""
    counts: dict[str, int] = {}
    chosen = []
    for item in items:
        qtype = item["input"]["query_id"].rsplit("_", 1)[0]
        if counts.get(qtype, 0) < limit_per_type:
            counts[qtype] = counts.get(qtype, 0) + 1
            chosen.append(item)
    return chosen


async def run(split: str, limit: int, name: str, config: AgentConfig, concurrency: int) -> Path:
    items = select(load_split(split), limit)
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"{split}_{name}.jsonl"
    async with open_agent() as (agent, deps):
        deps.config = config
        all_gold = sorted({g for item in items for g in gold_ids(item)})
        gold_map = await resolve_gold(deps.sources, all_gold)
        log.info("resolved %d/%d gold papers", len(gold_map), len(all_gold))
        judge_llm = deps.llm  # same cache and accounting; separate "bench_judge" step
        semaphore = asyncio.Semaphore(concurrency)

        async def one(item: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                started = time.perf_counter()
                try:
                    state = await agent.ainvoke({"query": item["input"]["query"], "trace": []})
                except Exception as exc:  # noqa: BLE001 - one failed query must not end the run
                    log.warning("query %s failed: %s", item["input"]["query_id"], exc)
                    return {"query_id": item["input"]["query_id"], "error": str(exc)}
                seconds = time.perf_counter() - started
                results: list[Judged] = state["results"]
                found = [identity_keys(j.paper) for j in results]
                gold = {g: gold_map[g] for g in gold_ids(item) if g in gold_map}
                precision = None
                if item["scorer_criteria"].get("relevance_criteria") and results:
                    scores = await asyncio.gather(
                        *(bench_relevance(judge_llm, item, j.paper) for j in results[:10])
                    )
                    precision = sum(s > 0.25 for s in scores) / len(scores)
                return {
                    "query_id": item["input"]["query_id"],
                    "type": item["input"]["query_id"].rsplit("_", 1)[0],
                    "n_results": len(results),
                    "recall": recall(found, gold),
                    "recall@10": recall(found, gold, 10),
                    "n_gold": len(gold),
                    "precision@10": precision,
                    "seconds": round(seconds, 1),
                    "unverified_quotes": sum(j.unverified_quotes for j in results),
                    "quotes": sum(len(j.evidence) for j in results),
                    "trace": state["trace"],
                    "estimate_first": _as_dict(state.get("first_round_estimate")),
                    "estimate_final": _as_dict(state.get("recall_estimate")),
                    # every candidate the searches retrieved, to locate misses afterwards
                    # (the metadata route filters exactly, so its results are its pool)
                    "pool": sorted(
                        {
                            k
                            for p in state.get("candidates") or [j.paper for j in results]
                            for k in identity_keys(p)
                        }
                    ),
                    "results": [
                        {
                            "title": j.paper.title,
                            "score": j.score,
                            "year": j.paper.year,
                            "found_by": j.paper.found_by,
                            "keys": sorted(identity_keys(j.paper)),
                        }
                        for j in results
                    ],
                }

        rows = await asyncio.gather(*(one(item) for item in items))
        usage = deps.llm.usage
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print_summary(name, rows, config, usage.tokens_by_step, usage.cached_calls)
    return out_path


def _as_dict(value: Any) -> dict[str, Any] | None:
    return None if value is None else asdict(value)


def describe_config(config: AgentConfig) -> dict[str, Any]:
    return {k: sorted(v) if isinstance(v, frozenset) else v for k, v in asdict(config).items()}


def print_summary(
    name: str,
    rows: list[dict[str, Any]],
    config: AgentConfig,
    tokens_by_step: dict[str, list[int]],
    cached_calls: int,
) -> None:
    ok = [r for r in rows if "error" not in r]

    def mean(key: str, subset: list[dict[str, Any]]) -> str:
        values = [r[key] for r in subset if r.get(key) is not None]
        return f"{statistics.mean(values):.3f} (n={len(values)})" if values else "-"

    print(f"\n== {name}  config={describe_config(config)}")
    print(f"queries ok {len(ok)}/{len(rows)}")
    for qtype in ("specific", "metadata", "semantic"):
        sub = [r for r in ok if r["type"] == qtype]
        if sub:
            print(
                f"  {qtype:9s} recall {mean('recall', sub)}  recall@10 {mean('recall@10', sub)}"
                f"  precision@10 {mean('precision@10', sub)}"
            )

    def cost(steps: list[str]) -> float:
        return sum(
            (
                tokens_by_step.get(st, [0, 0])[0] * PRICE_IN
                + tokens_by_step.get(st, [0, 0])[1] * PRICE_OUT
            )
            / 1e6
            for st in steps
        )

    agent_cost, eval_cost = cost(["analyze", "judge"]), cost(["bench_judge"])
    print(
        f"  median seconds {statistics.median(r['seconds'] for r in ok):.0f}; new LLM spend: "
        f"agent ${agent_cost:.3f} (${agent_cost / max(len(ok), 1):.4f}/query), "
        f"evaluation judge ${eval_cost:.3f}; {cached_calls} calls served from cache"
    )
    print(f"  tokens by step: {tokens_by_step}")
    quotes = sum(r["quotes"] for r in ok)
    unverified = sum(r["unverified_quotes"] for r in ok)
    print(f"  evidence quotes shown {quotes}, rejected as unverifiable {unverified}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.benchmark")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--limit", type=int, default=40, help="queries per type")
    parser.add_argument("--name", default="full")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--no-expansion", action="store_true")
    parser.add_argument("--no-variants", action="store_true")
    parser.add_argument("--sources", default=",".join(sorted(ALL_SOURCES)))
    parser.add_argument("--recall-sample", type=int, default=AgentConfig().recall_sample)
    parser.add_argument(
        "--adaptive-stop",
        type=float,
        default=None,
        help="skip citation expansion when estimated recall >= this value",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "paperfinder.http", "paperfinder.agent", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    config = replace(
        AgentConfig(),
        expansion=not args.no_expansion,
        query_variants=not args.no_variants,
        sources=frozenset(args.sources.split(",")),
        recall_sample=args.recall_sample,
        adaptive_stop=args.adaptive_stop is not None,
        stop_recall=args.adaptive_stop or 0.8,
    )
    asyncio.run(run(args.split, args.limit, args.name, config, args.concurrency))


if __name__ == "__main__":
    main()
