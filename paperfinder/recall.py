"""How complete are the results? Estimating recall from a random judged sample.

No current paper-finding agent tells the user how many relevant papers it probably missed;
Find Papers stops at fixed judging caps (docs: notes-find-papers). This module estimates it.

First attempt, kept for the record: capture-recapture (Chapman; Chao1 over individual
searches), treating search engines as independent captures. On real runs it reported ~100%
recall when measured recall was ~60%, because only the top of the fused ranking is judged,
and that top consists of papers several searches agree on: no judged relevant paper was found
by a single search (f1 = 0), so the estimators see no sign of missing papers.

Method used instead (sampling, as in technology-assisted review; e.g. Cormack & Grossman,
2016; Callaghan & Mueller-Hansen, 2020): the agent judges the top-N candidates, then a uniform
random sample of the remaining candidate pool. The sample's hit rate, smoothed with a Jeffreys
prior so that an empty sample is not taken as proof that nothing is left, estimates how many
relevant papers remain unjudged in the pool:
    remaining = (hits + 0.5) / (sample_size + 1) * unsampled_pool_size
    recall    = found / (found + remaining)
Scope: this is recall with respect to the candidate pool the searches retrieved; relevant
papers no search returned are invisible to it (the evaluation measures that gap separately).
"""

import random
from dataclasses import dataclass

from paperfinder.models import Paper

PRIOR = 0.5  # Jeffreys prior on the sample hit rate


@dataclass(frozen=True)
class RecallEstimate:
    found: int  # relevant papers found (judged top, sample hits, citation expansion)
    sample_size: int
    sample_hits: int
    unsampled_pool: int  # candidates neither judged nor sampled
    remaining_estimate: float
    recall: float

    def describe(self) -> str:
        return (
            f"found {self.found} relevant papers; a random sample of {self.sample_size} unjudged "
            f"candidates had {self.sample_hits} relevant, so about {self.remaining_estimate:.0f} "
            f"more remain among {self.unsampled_pool} unjudged candidates: estimated recall "
            f"{self.recall:.0%}"
        )


def sample_pool(pool: list[Paper], size: int, seed: str) -> list[Paper]:
    """A reproducible uniform sample (seeded by the query, so cached runs repeat exactly)."""
    if size <= 0 or not pool:
        return []
    return random.Random(seed).sample(pool, min(size, len(pool)))


def estimate_recall(
    found: int, sample_size: int, sample_hits: int, unsampled_pool: int
) -> RecallEstimate:
    if sample_size > 0:
        rate = (sample_hits + PRIOR) / (sample_size + 1)
        remaining = rate * unsampled_pool
    else:
        remaining = 0.0  # no sample: no evidence either way
    total = found + remaining
    recall = found / total if total > 0 else 1.0
    return RecallEstimate(
        found=found,
        sample_size=sample_size,
        sample_hits=sample_hits,
        unsampled_pool=unsampled_pool,
        remaining_estimate=round(remaining, 2),
        recall=round(recall, 4),
    )
