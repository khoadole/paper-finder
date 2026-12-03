import asyncio
from typing import Any

from paperfinder.agent import (
    Criterion,
    CriterionJudgement,
    JudgementBatch,
    PaperJudgement,
    QueryAnalysis,
    _judge_batch,
    _s2_ref,
    apply_metadata_filters,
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
    def __init__(self, batch: JudgementBatch) -> None:
        self.batch = batch

    async def structured(self, *_: Any) -> JudgementBatch:
        return self.batch


def test_judge_scores_by_weighted_criteria_and_drops_unverified_quotes() -> None:
    criteria = [
        Criterion(name="Topic", description="", weight=0.6),
        Criterion(name="Method", description="", weight=0.4),
    ]
    papers = [
        Paper("Paper zero", abstract="We study clustering-based attention for transformers."),
        Paper("Paper one", abstract="Unrelated work."),
        Paper("Paper two", abstract="Skipped by the model."),
    ]
    batch = JudgementBatch(
        judgements=[
            PaperJudgement(
                index=0,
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
            PaperJudgement(
                index=1,
                summary="No.",
                criteria=[
                    CriterionJudgement(name="Topic", label="not"),
                    CriterionJudgement(name="Method", label="not"),
                ],
            ),
        ]
    )
    judged = asyncio.run(_judge_batch(FakeLLM(batch), "q", criteria, papers))  # type: ignore[arg-type]
    assert [j.paper.title for j in judged] == ["Paper zero", "Paper one"]  # unjudged one omitted
    top = judged[0]
    assert top.score == round(0.6 * 1 + 0.4 / 3, 4)
    assert top.evidence == {"Topic": "clustering-based attention for transformers"}
    assert top.unverified_quotes == 1
    assert judged[1].score == 0.0


def test_s2_ref_prefers_semantic_scholar_ids() -> None:
    assert _s2_ref(Paper("t", s2_id="abc", doi="10.1/x")) == "abc"
    assert _s2_ref(Paper("t", corpus_id=5)) == "CorpusId:5"
    assert _s2_ref(Paper("t", arxiv_id="2501.10120v2")) == "arXiv:2501.10120"
    assert _s2_ref(Paper("t")) is None
