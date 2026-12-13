import numpy as np
import pandas as pd
import pytest

from digest.metrics import (
    DISCOUNTS,
    bootstrap,
    day_metrics,
    evaluate,
    evaluate_days,
    rank_day,
    relevance,
)


def test_precision_and_hitrate():
    rel = np.array([1, 0, 1, 0, 0, 1, 0])
    m = day_metrics(rel, np.ones(7, dtype=bool))
    assert m["Precision@5"] == pytest.approx(0.4)
    assert m["HitRate@5"] == 1.0


def test_ndcg_uses_ideal_with_fewer_than_five_relevant():
    rel = np.array([0, 1, 0, 0, 0, 0])
    m = day_metrics(rel, np.ones(6, dtype=bool))
    assert m["NDCG@5"] == pytest.approx(DISCOUNTS[1] / DISCOUNTS[0])


def test_ndcg_perfect_and_empty():
    assert day_metrics(np.array([1, 1, 0]), np.ones(3, bool))["NDCG@5"] == pytest.approx(1.0)
    assert day_metrics(np.zeros(4), np.ones(4, bool))["NDCG@5"] == 0.0


def test_recall_counts_only_sample_articles():
    rel = np.zeros(60)
    rel[[0, 55]] = 1
    in_sample = np.zeros(60, dtype=bool)
    in_sample[[0, 55]] = True
    m = day_metrics(rel, in_sample)
    assert m["Recall@50"] == pytest.approx(0.5)
    assert m["ранг релевантных"] == pytest.approx((1 + 56) / 2 / 60)
    rel[3] = 1
    assert day_metrics(rel, in_sample)["Recall@50"] == pytest.approx(0.5)


def test_recall_is_nan_without_sample_relevant():
    m = day_metrics(np.array([1, 0]), np.array([False, True]))
    assert np.isnan(m["Recall@50"])


def test_rank_day_breaks_ties_reproducibly():
    scores = np.array([1.0, 1.0, 1.0, 2.0])
    first = rank_day(scores, seed=3)
    assert first[0] == 3
    assert (first == rank_day(scores, seed=3)).all()


def test_relevance_lenient():
    labels = np.array([1, -1, 0])
    assert relevance(labels).tolist() == [1, 0, 0]
    assert relevance(labels, lenient=True).tolist() == [1, 1, 0]


def test_evaluate_averages_days():
    frame = pd.DataFrame(
        {
            "day": ["a"] * 5 + ["b"] * 5,
            "score": [5, 4, 3, 2, 1] * 2,
            "label": [1, 0, 0, 0, 0] + [0, 0, 0, 0, 0],
            "in_sample": [True] * 10,
        }
    )
    per_day = evaluate_days(frame, "score")
    assert per_day.loc["a", "HitRate@5"] == 1.0 and per_day.loc["b", "HitRate@5"] == 0.0
    assert evaluate(frame, "score")["HitRate@5"] == pytest.approx(0.5)


def test_bootstrap_resamples_whole_days():
    rows = []
    for day, labels in (("d1", [1, 0, 0, 0, 0, 0]), ("d2", [0, 0, 0, 0, 0, 0])):
        for i, label in enumerate(labels):
            rows.append({"day": day, "score": -i, "label": label, "in_sample": True})
    frame = pd.DataFrame(rows)
    ci = bootstrap(frame, "score", n_boot=200)
    assert ci.loc["Precision@5", "оценка"] == pytest.approx(0.1)
    assert 0.0 <= ci.loc["Precision@5", "низ"] <= ci.loc["Precision@5", "верх"] <= 0.2
