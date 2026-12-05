import asyncio
from typing import Any

from paperfinder.agent import (
    Criterion,
    CriterionJudgement,
    PaperJudgement,
    QueryAnalysis,
    _s2_ref,
    apply_metadata_filters,
    judge_papers,
    rrf_merge,
)
from paperfinder.models import Paper


def analysis(**overrides: Any) -> QueryAnalysis:
    base: dict[str, Any] = {
        "query_type": "semantic",
        "criteria": [Criterion(name="A", description="a", weight=1.0)],
        "keyword_queries": ["a"],
        "semantic_queries": ["a"],
    }
    return QueryAnalysis(**(base | overrides))


def test_rrf_merge_rewards_papers_found_by_several_lists() -> None:
    list1 = [Paper("Alpha", doi="10.1/a"), Paper("Beta")]
    list2 = [Paper("Beta", abstract="from list 2"), Paper("Gamma")]
    list3 = [Paper("beta!")]  # same title, different punctuation
    merged = rrf_merge([list1, list2, list3])
    assert [p.title for p in merged] == ["Beta", "Alpha", "Gamma"]
    assert merged[0].abstract == "from list 2"  # fields merged across lists


def test_rrf_merge_matches_by_title_after_a_doi_is_learned() -> None:
    merged = rrf_merge([[Paper("Delta")], [Paper("Delta", doi="10.1/d")], [Paper("Delta")]])
    assert len(merged) == 1 and merged[0].doi == "10.1/d"


def test_metadata_filters_on_year_and_author() -> None:
    papers = [
        Paper("Old", year=2019, authors=["Percy Liang"]),
        Paper("New", year=2024, authors=["Percy Liang"]),
        Paper("Other author", year=2024, authors=["Jane Doe"]),
        Paper("Unknown year", authors=["P. Liang"]),
    ]
    kept = apply_metadata_filters(papers, analysis(year_from=2023, authors=["Percy Liang"]))
    assert [p.title for p in kept] == ["New", "Unknown year"]


class FakeLLM:
    """Returns a canned verdict per paper title."""

    def __init__(self, verdicts: dict[str, PaperJudgement]) -> None:
        self.verdicts = verdicts

    async def structured(self, step: str, system: str, prompt: str, schema: Any) -> Any:
        title = prompt.split("Title: ", 1)[1].split("\n", 1)[0]
        return self.verdicts[title]


def test_judge_scores_by_weighted_criteria_and_drops_unverified_quotes() -> None:
    criteria = [
        Criterion(name="Topic", description="", weight=0.6),
        Criterion(name="Method", description="", weight=0.4),
    ]
    papers = [
        Paper("Paper zero", abstract="We study clustering-based attention for transformers."),
        Paper("Paper one", abstract="Unrelated work."),
    ]
    verdicts = {
        "Paper zero": PaperJudgement(
            summary="Matches.",
            criteria=[
                CriterionJudgement(
                    name="Topic",
                    label="perfect",
                    evidence="clustering-based attention for transformers",
                ),
                CriterionJudgement(
                    name="Method", label="somewhat", evidence="a quote that is not in the paper"
                ),
            ],
        ),
        "Paper one": PaperJudgement(
            criteria=[
                CriterionJudgement(name="Topic", label="not"),
                CriterionJudgement(name="Method", label="not"),
            ]
        ),
    }
    state: Any = {"query": "q", "analysis": analysis(criteria=criteria)}
    judged = asyncio.run(judge_papers(FakeLLM(verdicts), state, papers))  # type: ignore[arg-type]
    top, other = judged[papers[0].key], judged[papers[1].key]
    assert top.score == round(0.6 * 1 + 0.4 / 3, 4)
    assert top.evidence == {"Topic": "clustering-based attention for transformers"}
    assert top.unverified_quotes == 1
    assert other.score == 0.0 and other.summary == ""


def test_judge_skips_papers_whose_judging_failed() -> None:
    class FailingLLM:
        async def structured(self, *_: Any) -> Any:
            raise RuntimeError("no valid output")

    state: Any = {"query": "q", "analysis": analysis()}
    assert asyncio.run(judge_papers(FailingLLM(), state, [Paper("x")])) == {}  # type: ignore[arg-type]


def test_s2_ref_prefers_semantic_scholar_ids() -> None:
    assert _s2_ref(Paper("t", s2_id="abc", doi="10.1/x")) == "abc"
    assert _s2_ref(Paper("t", corpus_id=5)) == "CorpusId:5"
    assert _s2_ref(Paper("t", arxiv_id="2501.10120v2")) == "arXiv:2501.10120"
    assert _s2_ref(Paper("t")) is None
