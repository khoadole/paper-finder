# PaperFinder

An LLM agent that finds research papers from a plain-language description. It is built with
LangGraph over public scholarly APIs (Semantic Scholar, OpenAlex, arXiv).

It also does something current paper finders do not: it **estimates how many relevant papers it
probably missed**, and uses that estimate to decide whether citation-following is worth the cost.

```
"a random sample of 8 unjudged candidates had 2 relevant, so about 74 more remain
 among 266 unjudged candidates: estimated recall 28%"
```

The report is in `report/` (LaTeX, built on Overleaf).

## How it works

```
analyze ──► search ──► judge ──► [expand ──► judge expansion] ──► rank
   └──► metadata search (authors / venues / years / "cites X" as exact filters)
```

**1. Analyze.** One Gemini call, with structured output, does three things:
- classifies the query as semantic, specific or metadata
- writes weighted relevance criteria
- writes two kinds of queries: short keyword queries for keyword engines, and sentence
  paraphrases for semantic engines

**2. Search.** About 11 searches run in parallel:
- Semantic Scholar: keyword search and snippet search
- OpenAlex: keyword search and semantic search
- arXiv

The results are fused with reciprocal rank fusion and de-duplicated by DOI, arXiv ID and title. If
a source is throttled, the result is weaker but the query still succeeds.

**3. Judge.** For each of the top 30 candidates, one LLM call labels every criterion as
perfect / somewhat / not. Evidence quotes are checked against the paper text, and any quote that
does not match is dropped.

**4. Estimate recall** (Part 3). The agent judges a random sample of 8 of the remaining candidates
and estimates the relevant papers left unjudged as `(hits + 0.5) / (8 + 1) × unsampled`. A
conditional edge runs citation expansion only while estimated recall is below a target
(`--adaptive-stop`).

**5. Expand.** The agent follows references and citations of up to 5 highly relevant papers, and
judges the 15 best new candidates.

Every API and LLM response is cached in `.cache/cache.sqlite`, so re-runs are free and
reproducible.

| Path | What it is |
|------|------------|
| `paperfinder/agent.py` | LangGraph graph, prompts, ranking, metadata route |
| `paperfinder/sources.py` | Semantic Scholar, OpenAlex and arXiv clients |
| `paperfinder/recall.py` | recall estimator |
| `paperfinder/service.py` | FastAPI service that streams each step (SSE) |
| `paperfinder/static/` | demo page |
| `evaluation/` | PaperFindingBench runner, recall calibration, source analysis |

## Setup

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
uv run pytest
```

Fill in `.env`:
- `GEMINI_API_KEY`
- `S2_API_KEY`: strongly recommended, because keyless search is heavily rate-limited

## Use

**CLI:**

```bash
uv run python -m paperfinder "LLM agents that follow citation graphs to find related papers" --top 10 -v
```

**Web demo:** run the command below, then open http://localhost:8000.

```bash
uv run uvicorn paperfinder.service:app --port 8000
```

The endpoint is `POST /api/find {"query": ...}`. It streams `step` events, then a `result`.

## Reproduce the evaluation

PaperFindingBench is part of the gated Hugging Face dataset `allenai/asta-bench`. Accept its terms,
then download it with a token:

```bash
mkdir -p data/benchmarks
for f in validation_2025_05.json test_2025_05.json normalizer_reference.json; do
  curl -sL -H "Authorization: Bearer $HF_TOKEN" -o data/benchmarks/pfb_$f \
    "https://huggingface.co/datasets/allenai/asta-bench/resolve/main/tasks/paper_finder_bench/$f"
done
```

Run the following commands:

```bash
# Agent on the first 40 semantic, 10 specific and 8 metadata validation queries
uv run python -m evaluation.benchmark --split validation --limit 40 --name final
uv run python -m evaluation.benchmark --split validation --limit 40 --name no_expansion --no-expansion

# Recall calibration, stopping rule and the calibration figure (no new LLM calls)
uv run python -m evaluation.recall_eval outputs/validation_final.jsonl
# Which source found the relevant papers (no new LLM calls)
uv run python -m evaluation.source_eval outputs/validation_final.jsonl
```

**Cost:** a cold run costs about $0.016 per query (Gemini 3.5 Flash-Lite) and has a median
latency of about 2 minutes. Semantic Scholar throttling makes latency vary.

## Results (PaperFindingBench validation)

| | Full | No expansion |
|---|---|---|
| Specific (navigational) recall, n=10 | 0.77 | 0.77 |
| Metadata recall, n=8 | 0.26 | 0.26 |
| Semantic known-paper recall, n=9 | 0.47 | 0.47 |
| Semantic precision@10 (LLM judge with the benchmark's criteria), n=40 | 0.96 | 0.97 |
| Relevant papers returned on semantic queries | 1,102 | 890 |

**Recall estimate:**
- Within the retrieved pool, the estimate is conservative: estimated 0.42, measured 0.77, r = 0.43.
- With a target of 0.3, the stopping rule skips 24.5% of expansion judging calls and loses 13% of
  expansion's finds.

The report gives the details and the limitations.
