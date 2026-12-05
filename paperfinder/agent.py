"""The paper-finding agent: a LangGraph state machine over search tools and an LLM judge.

    analyze → search → prerank → judge → expand → judge_expansion → rank

Design choices, each informed by reading Ai2 Find Papers (docs: notes-find-papers):
- Separate query styles per engine: short keyword queries for keyword engines (Semantic
  Scholar search, OpenAlex search, arXiv), full sentences for semantic engines (Semantic
  Scholar snippet search, OpenAlex semantic search). A long sentence returns nothing from a
  keyword engine; Find Papers' fast mode sends a single query.
- Several independent sources (Semantic Scholar, OpenAlex, arXiv) instead of one, and no
  forced field-of-study filter.
- Relevance is judged per weighted criterion (perfect / somewhat / not), comparable to Find
  Papers, but each evidence quote is verified against the paper's real text; unverifiable
  quotes are dropped.
- Citation expansion is seeded by papers the judge rated highly relevant.
Every step is bounded (query counts, candidates judged, expansion seeds), so cost per query
is bounded.
"""

import asyncio
import logging
import operator
import re
from dataclasses import dataclass, field
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from paperfinder.llm import LLM
from paperfinder.models import Paper, normalize_title
from paperfinder.recall import RecallEstimate, estimate_recall, sample_pool
from paperfinder.sources import Sources

log = logging.getLogger(__name__)

# Budgets: they bound cost (LLM calls) and latency per query.
RESULTS_PER_SEARCH = 40
JUDGE_INITIAL = 30
JUDGE_EXPANSION = 15
EXPANSION_SEEDS = 5
EXPANSION_PER_SEED = 40
RRF_K = 60
ABSTRACT_CHARS = 1200
SNIPPET_CHARS = 300

Label = Literal["perfect", "somewhat", "not"]
LABEL_POINTS: dict[str, float] = {"perfect": 1.0, "somewhat": 1 / 3, "not": 0.0}
RELEVANT_SCORE = 0.25  # above this a paper is returned (Find Papers: level >= 1)
HIGHLY_RELEVANT_SCORE = 0.67  # used to pick citation-expansion seeds


# --- LLM output schemas -----------------------------------------------------------------------


class Criterion(BaseModel):
    name: str = Field(description="Short name, e.g. 'Clustering-based attention'.")
    description: str = Field(description="What a paper must show to satisfy it.")
    weight: float = Field(ge=0, le=1)


class QueryAnalysis(BaseModel):
    query_type: Literal["semantic", "specific", "metadata"]
    title: str | None = Field(None, description="Title or name of the one paper sought, if any.")
    criteria: list[Criterion] = Field(min_length=1, max_length=4)
    keyword_queries: list[str] = Field(min_length=1, max_length=4)
    semantic_queries: list[str] = Field(min_length=1, max_length=3)
    year_from: int | None = None
    year_to: int | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str | None = None


class MetadataPlan(BaseModel):
    """A structured query for requests defined by metadata rather than topic."""

    authors: list[str] = Field(default_factory=list, description="Papers by any of these.")
    cites: list[str] = Field(
        default_factory=list, description="Titles or names of papers every result must cite."
    )
    year_from: int | None = None
    year_to: int | None = None
    min_citations: int | None = Field(None, description="Results must have more citations.")
    venue: str | None = Field(None, description="Venue name or acronym, e.g. 'ACL', 'Nature'.")


class CriterionJudgement(BaseModel):
    name: str
    label: Label
    evidence: str | None = Field(None, description="Exact quote from the paper text, <= 25 words.")


class PaperJudgement(BaseModel):
    criteria: list[CriterionJudgement]
    summary: str | None = Field(
        None, description="If any criterion is met: why the paper is relevant, <= 20 words."
    )


ANALYZE_SYSTEM = """\
You plan a literature search. Given a description of the papers a researcher wants, return:
- query_type: "specific" if they want one known paper (by title or name), "metadata" if the
  request is mainly about authors, venues or years, otherwise "semantic".
- title: for "specific", the paper's title or common name.
- criteria: 1-4 criteria a paper must satisfy, with weights summing to 1. Keep the relations
  between concepts (e.g. "X applied to Y" is one criterion, not two).
- keyword_queries: 2-4 short keyword queries (3-6 words, no stop words) for keyword search
  engines, covering synonyms and alternative phrasings.
- semantic_queries: 1-3 full-sentence paraphrases of the information need for semantic search.
- year_from / year_to, authors, venue: only when the request states them explicitly.
"""

METADATA_SYSTEM = """\
Turn a request for papers defined by metadata into a structured filter. Fill only what the
request states: authors, papers every result must cite (by title or well-known name, e.g.
"BERT", "T5"), year range, a minimum citation count, and a venue. Leave the rest empty.
"""

JUDGE_SYSTEM = """\
You judge whether a research paper matches a search request, criterion by criterion. Label:
- "perfect": the paper clearly satisfies the criterion;
- "somewhat": partly, indirectly, or only as a minor aspect;
- "not": it does not.
For "perfect" and "somewhat", give evidence: an EXACT quote (at most 25 words) copied from the
paper text shown; never paraphrase it. For "not", give no evidence. Write the summary only if
at least one criterion is met. Use the paper text only.
"""


# --- State ------------------------------------------------------------------------------------


@dataclass
class Judged:
    paper: Paper
    score: float
    labels: dict[str, Label]
    evidence: dict[str, str]  # criterion -> verified quote
    summary: str
    unverified_quotes: int = 0


class AgentState(TypedDict, total=False):
    query: str
    analysis: QueryAnalysis
    candidates: list[Paper]  # merged, in pre-rank order
    judged: dict[str, Judged]  # by Paper.key
    expansion: list[Paper]
    results: list[Judged]
    first_round_estimate: RecallEstimate | None
    recall_estimate: RecallEstimate | None
    # Human-readable log of what the agent did. The reducer appends each step's lines; without
    # it LangGraph would replace the list and keep only the last step's.
    trace: Annotated[list[str], operator.add]


ALL_SOURCES = frozenset(
    {"s2_search", "s2_snippet", "openalex_search", "openalex_semantic", "arxiv"}
)


@dataclass(frozen=True)
class AgentConfig:
    """Switches used to measure what each component contributes (ablations)."""

    sources: frozenset[str] = ALL_SOURCES
    query_variants: bool = True  # False: only the first keyword and semantic query
    expansion: bool = True  # citation expansion from highly relevant seeds
    judge_initial: int = JUDGE_INITIAL
    judge_expansion: int = JUDGE_EXPANSION
    # Part 3: skip citation expansion when the first round's estimated recall is already high.
    adaptive_stop: bool = False
    stop_recall: float = 0.8
    # Random unjudged candidates judged to estimate what the top-N missed (0 disables it).
    recall_sample: int = 8


@dataclass
class AgentDeps:
    sources: Sources
    llm: LLM
    config: AgentConfig = field(default_factory=AgentConfig)


# --- Graph ------------------------------------------------------------------------------------


def build_graph(deps: AgentDeps):  # type: ignore[no-untyped-def]
    """Compile the agent graph. `deps` holds the tools; the graph holds the control flow."""

    async def analyze(state: AgentState) -> AgentState:
        analysis = await deps.llm.structured(
            "analyze", ANALYZE_SYSTEM, f"Request: {state['query']}", QueryAnalysis
        )
        total = sum(c.weight for c in analysis.criteria) or 1.0
        for c in analysis.criteria:
            c.weight = c.weight / total
        return {"analysis": analysis, "trace": [_describe_analysis(analysis)]}

    def after_analyze(state: AgentState) -> str:
        """Metadata requests are exact filters over the scholarly graph, not topic search."""
        return "metadata_search" if state["analysis"].query_type == "metadata" else "search"

    async def metadata_search(state: AgentState) -> AgentState:
        plan = await deps.llm.structured(
            "plan_metadata", METADATA_SYSTEM, f"Request: {state['query']}", MetadataPlan
        )
        src = deps.sources
        filters: list[str] = []
        author_ids = [i for name in plan.authors for i in await src.openalex_author_ids(name)]
        if author_ids:
            filters.append("author.id:" + "|".join(author_ids))
        for title in plan.cites:
            work_id = await src.openalex_work_id(title)
            if work_id:
                filters.append(f"cites:{work_id}")
        if plan.year_from:
            filters.append(f"from_publication_date:{plan.year_from}-01-01")
        if plan.year_to:
            filters.append(f"to_publication_date:{plan.year_to}-12-31")
        if plan.min_citations is not None:
            filters.append(f"cited_by_count:>{plan.min_citations}")
        papers = await src.openalex_filtered(filters) if filters else []
        if plan.venue:
            papers = [p for p in papers if _venue_matches(p.venue, plan.venue)] or papers
        results = [Judged(p, 1.0, {}, {}, "Matches the requested metadata.") for p in papers]
        return {
            "results": results,
            "recall_estimate": None,
            "trace": [
                f"metadata filter {filters or 'none'}; venue {plan.venue or 'any'}; "
                f"{len(results)} papers"
            ],
        }

    async def search(state: AgentState) -> AgentState:
        a = state["analysis"]
        year = _year_range(a)
        cfg, src = deps.config, deps.sources
        keyword_queries = list(a.keyword_queries)
        semantic_queries = list(a.semantic_queries)
        if not cfg.query_variants:
            keyword_queries, semantic_queries = keyword_queries[:1], semantic_queries[:1]
        if a.title:
            keyword_queries.insert(0, a.title)
        tasks = []
        for q in keyword_queries:
            if "s2_search" in cfg.sources:
                tasks.append(src.s2_search(q, RESULTS_PER_SEARCH, year))
            if "openalex_search" in cfg.sources:
                tasks.append(src.openalex_search(q, RESULTS_PER_SEARCH, year=year))
            if "arxiv" in cfg.sources:
                tasks.append(src.arxiv_search(q, 20))
        for q in semantic_queries:
            if "s2_snippet" in cfg.sources:
                tasks.append(src.s2_snippet_search(q, RESULTS_PER_SEARCH * 2))
            if "openalex_semantic" in cfg.sources:
                tasks.append(src.openalex_search(q, RESULTS_PER_SEARCH, semantic=True, year=year))
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        ranked_lists = [r for r in outcomes if isinstance(r, list)]
        failures = [r for r in outcomes if isinstance(r, BaseException)]
        for f in failures:
            log.warning("search tool failed: %s", f)
        candidates = rrf_merge(ranked_lists)
        candidates = apply_metadata_filters(candidates, a)
        return {
            "candidates": candidates,
            "trace": [
                f"ran {len(tasks)} searches across {len(cfg.sources)} sources "
                f"({len(failures)} failed); {len(candidates)} unique candidates"
            ],
        }

    async def judge(state: AgentState) -> AgentState:
        cfg = deps.config
        top = state["candidates"][: cfg.judge_initial]
        rest = state["candidates"][cfg.judge_initial :]
        sample = sample_pool(rest, cfg.recall_sample, seed=state["query"])
        judged = await judge_papers(deps.llm, state, top + sample)
        sample_keys = {p.key for p in sample}
        hits = sum(1 for k in sample_keys if k in judged and judged[k].score > RELEVANT_SCORE)
        judged_sample = sum(1 for k in sample_keys if k in judged)
        estimate = estimate_recall(
            found=len(relevant_papers(judged)),
            sample_size=judged_sample,
            sample_hits=hits,
            unsampled_pool=len(rest) - len(sample),
        )
        return {
            "judged": judged,
            "first_round_estimate": estimate,
            "trace": [
                f"judged {len(top)} top and {len(sample)} sampled candidates; "
                + estimate.describe()
            ],
        }

    def after_judge(state: AgentState) -> str:
        """The stopping rule: expand only while estimated recall is below the target."""
        estimate = state.get("first_round_estimate")
        if deps.config.adaptive_stop and estimate and estimate.recall >= deps.config.stop_recall:
            return "rank"
        return "expand"

    async def expand(state: AgentState) -> AgentState:
        if not deps.config.expansion:
            return {"expansion": [], "trace": ["citation expansion disabled"]}
        judged = state["judged"]
        seeds = [
            j.paper
            for j in sorted(judged.values(), key=lambda j: -j.score)
            if j.score >= HIGHLY_RELEVANT_SCORE and _s2_ref(j.paper)
        ][:EXPANSION_SEEDS]
        if not seeds:
            return {
                "expansion": [],
                "trace": ["no highly relevant seed: skipped citation expansion"],
            }
        tasks = [
            deps.sources.s2_citations(_s2_ref(p), direction, EXPANSION_PER_SEED)  # type: ignore[arg-type]
            for p in seeds
            for direction in ("references", "citations")
        ]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        lists = [r for r in outcomes if isinstance(r, list)]
        seen = identity_keys(state["candidates"]) | identity_keys(
            [j.paper for j in judged.values()]
        )
        # Papers linked to several seeds rank first (a co-citation signal), via the fusion.
        new = [p for p in rrf_merge(lists) if not already_seen(p, seen)]
        new = apply_metadata_filters(new, state["analysis"])
        return {
            "expansion": new,
            "trace": [f"followed citations of {len(seeds)} seed papers; {len(new)} new candidates"],
        }

    async def judge_expansion(state: AgentState) -> AgentState:
        extra = await judge_papers(
            deps.llm, state, state["expansion"][: deps.config.judge_expansion]
        )
        return {
            "judged": {**state["judged"], **extra},
            "trace": [f"judged {len(extra)} citation-expansion candidates"],
        }

    async def rank(state: AgentState) -> AgentState:
        results = sorted(
            (j for j in state["judged"].values() if j.score > RELEVANT_SCORE),
            key=lambda j: (-j.score, -(j.paper.citation_count or 0)),
        )
        # Final estimate: everything found (citation expansion included) against the estimated
        # remainder of the search pool from the first-round sample.
        first = state.get("first_round_estimate")
        estimate = None
        if first is not None:
            estimate = estimate_recall(
                found=len(results),
                sample_size=first.sample_size,
                sample_hits=first.sample_hits,
                unsampled_pool=first.unsampled_pool,
            )
        note = estimate.describe() if estimate else "no recall estimate"
        return {
            "results": results,
            "recall_estimate": estimate,
            "trace": [f"{len(results)} papers judged relevant; {note}"],
        }

    graph = StateGraph(AgentState)
    for name, node in [
        ("analyze", analyze),
        ("search", search),
        ("judge", judge),
        ("expand", expand),
        ("judge_expansion", judge_expansion),
        ("rank", rank),
        ("metadata_search", metadata_search),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "analyze")
    graph.add_conditional_edges(
        "analyze", after_analyze, {"search": "search", "metadata_search": "metadata_search"}
    )
    graph.add_edge("metadata_search", END)
    graph.add_edge("search", "judge")
    graph.add_conditional_edges("judge", after_judge, {"expand": "expand", "rank": "rank"})
    graph.add_edge("expand", "judge_expansion")
    graph.add_edge("judge_expansion", "rank")
    graph.add_edge("rank", END)
    return graph.compile()


# --- Steps, kept as plain functions so they can be unit-tested --------------------------------


def relevant_papers(judged: dict[str, Judged]) -> list[Paper]:
    return [j.paper for j in judged.values() if j.score > RELEVANT_SCORE]


def rrf_merge(ranked_lists: list[list[Paper]]) -> list[Paper]:
    """Fuse ranked lists with Reciprocal Rank Fusion, merging the same paper across lists.

    A paper is matched by its identity key (DOI / arXiv ID) or by its normalized title, since
    one source may know the DOI and another only the title. Fused score: sum of 1/(k + rank)
    over the lists that contain the paper (Cormack et al., 2009).
    """
    canonical: dict[str, Paper] = {}
    alias: dict[str, str] = {}  # identity key or title key -> canonical key
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, paper in enumerate(ranked, start=1):
            title_key = "title:" + normalize_title(paper.title)
            ckey = alias.get(paper.key) or alias.get(title_key)
            if ckey is None:
                ckey = paper.key
                canonical[ckey] = paper
            else:
                canonical[ckey].merge(paper)
            alias[paper.key] = alias[title_key] = ckey
            if ckey not in seen_in_list:
                seen_in_list.add(ckey)
                scores[ckey] = scores.get(ckey, 0.0) + 1.0 / (RRF_K + rank)
    return [canonical[k] for k in sorted(canonical, key=lambda k: -scores[k])]


def already_seen(paper: Paper, keys: set[str]) -> bool:
    return paper.key in keys or "title:" + normalize_title(paper.title) in keys


def identity_keys(papers: list[Paper]) -> set[str]:
    return {p.key for p in papers} | {"title:" + normalize_title(p.title) for p in papers}


def apply_metadata_filters(papers: list[Paper], a: QueryAnalysis) -> list[Paper]:
    """Hard filters for explicit year and author constraints (soft venue match is left to the
    judge, because venue names vary too much across sources)."""
    out = []
    for p in papers:
        if p.year is not None:
            if a.year_from and p.year < a.year_from:
                continue
            if a.year_to and p.year > a.year_to:
                continue
        if a.authors and not _has_author(p, a.authors):
            continue
        out.append(p)
    return out


async def judge_papers(llm: LLM, state: AgentState, papers: list[Paper]) -> dict[str, Judged]:
    """Judge each paper on its own: one cached LLM call per (request, criteria, paper).

    Per-paper calls cost slightly more input than batching, but a verdict is then reused by
    every later run that meets the same paper (ablations, the recall-estimation experiments),
    and one malformed answer cannot spoil a whole batch.
    """
    criteria = state["analysis"].criteria
    outcomes = await asyncio.gather(
        *(_judge_one(llm, state["query"], criteria, p) for p in papers), return_exceptions=True
    )
    judged = {}
    for paper, outcome in zip(papers, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            log.warning("judging failed for %r: %s", paper.title[:60], outcome)
            continue  # unjudged rather than irrelevant
        judged[paper.key] = outcome
    return judged


async def _judge_one(llm: LLM, query: str, criteria: list[Criterion], paper: Paper) -> Judged:
    criteria_text = "\n".join(f"- {c.name}: {c.description}" for c in criteria)
    prompt = f"Request: {query}\n\nCriteria:\n{criteria_text}\n\nPaper:\n{_paper_text(paper)}"
    verdict = await llm.structured("judge", JUDGE_SYSTEM, prompt, PaperJudgement)
    weights = {c.name: c.weight for c in criteria}
    source_text = normalize_title(_paper_text(paper))
    labels: dict[str, Label] = {}
    evidence: dict[str, str] = {}
    unverified = 0
    for c in verdict.criteria:
        labels[c.name] = c.label
        if c.evidence and c.label != "not":
            if normalize_title(c.evidence) in source_text:
                evidence[c.name] = c.evidence
            else:
                unverified += 1  # quote not found in the text: never shown to the user
    score = sum(weights.get(name, 0.0) * LABEL_POINTS[label] for name, label in labels.items())
    return Judged(
        paper, round(min(score, 1.0), 4), labels, evidence, verdict.summary or "", unverified
    )


def _paper_text(p: Paper) -> str:
    parts = [f"Title: {p.title}"]
    if p.year or p.venue:
        parts.append(f"Year/venue: {p.year or '?'} {p.venue or ''}".strip())
    if p.authors:
        parts.append("Authors: " + ", ".join(p.authors[:5]))
    if p.abstract:
        parts.append("Abstract: " + p.abstract[:ABSTRACT_CHARS])
    for s in p.snippets[:2]:
        parts.append("Passage: " + s[:SNIPPET_CHARS])
    return "\n".join(parts)


def _venue_matches(venue: str | None, wanted: str) -> bool:
    """Loose venue match: every word of the requested venue appears in the paper's venue."""
    if not venue:
        return False
    have = normalize_title(venue)
    return all(word in have for word in normalize_title(wanted).split())


def _year_range(a: QueryAnalysis) -> str | None:
    if not (a.year_from or a.year_to):
        return None
    return f"{a.year_from or ''}-{a.year_to or ''}"


def _has_author(p: Paper, wanted: list[str]) -> bool:
    names = " ".join(p.authors).lower()
    return any(w.split()[-1].lower() in names for w in wanted if w.split())


def _s2_ref(p: Paper) -> str | None:
    """An identifier Semantic Scholar's citation endpoints accept."""
    if p.s2_id:
        return p.s2_id
    if p.corpus_id:
        return f"CorpusId:{p.corpus_id}"
    if p.doi:
        return f"DOI:{p.doi}"
    if p.arxiv_id:
        return f"arXiv:{re.sub(r'v\d+$', '', p.arxiv_id)}"
    return None


def _describe_analysis(a: QueryAnalysis) -> str:
    crit = "; ".join(f"{c.name} ({c.weight:.2f})" for c in a.criteria)
    return f"query type {a.query_type}; criteria: {crit}"
