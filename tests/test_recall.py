from paperfinder.models import Paper
from paperfinder.recall import estimate_recall, sample_pool


def test_empty_sample_is_not_proof_that_nothing_is_left() -> None:
    # 0 of 8 sampled were relevant; 100 unsampled candidates remain.
    estimate = estimate_recall(found=20, sample_size=8, sample_hits=0, unsampled_pool=100)
    assert estimate.remaining_estimate == round(0.5 / 9 * 100, 2)  # about 5.6, not 0
    assert estimate.recall == round(20 / (20 + 0.5 / 9 * 100), 4)  # about 78%


def test_hits_in_the_sample_lower_estimated_recall() -> None:
    low = estimate_recall(found=20, sample_size=8, sample_hits=4, unsampled_pool=100)
    high = estimate_recall(found=20, sample_size=8, sample_hits=0, unsampled_pool=100)
    assert low.recall < high.recall
    assert low.remaining_estimate == round(4.5 / 9 * 100, 2)  # 50


def test_nothing_left_to_sample_means_full_recall_of_the_pool() -> None:
    estimate = estimate_recall(found=5, sample_size=0, sample_hits=0, unsampled_pool=0)
    assert estimate.recall == 1.0
    assert estimate_recall(found=0, sample_size=0, sample_hits=0, unsampled_pool=0).recall == 1.0


def test_sample_is_reproducible_and_bounded() -> None:
    pool = [Paper(f"p{i}") for i in range(30)]
    first = sample_pool(pool, 8, seed="query")
    assert first == sample_pool(pool, 8, seed="query")
    assert len(first) == 8 and len({p.title for p in first}) == 8
    assert len(sample_pool(pool[:3], 8, seed="q")) == 3
    assert sample_pool(pool, 0, seed="q") == []
