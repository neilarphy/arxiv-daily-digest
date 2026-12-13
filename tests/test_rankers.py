import numpy as np
import pandas as pd
import pytest

from digest.baseline import KeywordRanker
from digest.evaluation import (
    cross_day,
    digest_summary,
    embed_papers,
    sent_digest,
    unlabeled_top,
    with_labels,
)
from digest.model import EmbeddingRanker, day_threshold, normalize, select_digest
from digest.profile import Profile

VOCAB = ["recommend", "retrieval", "vision", "robot", "graph"]


class BagOfWords:
    name = "fake/bow"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts):
        self.calls += len(texts)
        return np.array([[t.lower().count(w) + 0.01 for w in VOCAB] for t in texts], dtype=float)


def profile(description="recommend retrieval", favorites=("vision robot",)) -> Profile:
    return Profile("u", description, ("recommend",), tuple(favorites))


def test_keyword_ranker_counts_distinct_keywords():
    ranker = KeywordRanker(["Recommend", "retrieval"])
    assert ranker.score(["recommend RETRIEVAL recommend", "vision", "retrieval"]).tolist() == [
        2,
        0,
        1,
    ]


def test_favorite_weight_changes_order():
    texts = ["recommend retrieval", "vision robot"]
    only_description = EmbeddingRanker(BagOfWords(), favorite_weight=0.0).fit(profile())
    mostly_favorites = EmbeddingRanker(BagOfWords(), favorite_weight=0.9).fit(profile())
    assert np.argmax(only_description.score(texts)) == 0
    assert np.argmax(mostly_favorites.score(texts)) == 1


def test_max_aggregation_keeps_all_queries():
    ranker = EmbeddingRanker(BagOfWords(), aggregation="max").fit(profile())
    assert ranker.queries.shape == (2, len(VOCAB))
    with pytest.raises(RuntimeError):
        ranker.update(np.ones((1, len(VOCAB))))


def test_hybrid_puts_keyword_matches_first():
    ranker = EmbeddingRanker(BagOfWords(), favorite_weight=0.9, hybrid=True).fit(profile())
    scores = ranker.score(["vision robot", "recommend graph"])
    assert scores[1] > scores[0]


def test_rocchio_moves_profile_towards_saved():
    embedder = BagOfWords()
    ranker = EmbeddingRanker(embedder, favorite_weight=0.0).fit(profile())
    graph = normalize(embedder.embed(["graph graph"]))
    before = ranker.score_vectors(graph)[0]
    ranker.update(saved=graph, skipped=normalize(embedder.embed(["vision"])))
    assert ranker.score_vectors(graph)[0] > before


def test_select_digest_threshold_and_explore_slot():
    scores = np.linspace(1, 0, 60)
    digest = select_digest(scores, k=5, threshold=0.0, explore=True, seed=1)
    assert digest[:4] == [0, 1, 2, 3]
    assert 5 <= digest[4] < 50
    assert select_digest(scores, threshold=2.0) == []
    assert select_digest(scores, threshold=0.97, explore=False) == [0, 1]


def test_day_threshold_has_floor():
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    assert day_threshold(scores, 0.5, floor=0.0) == pytest.approx(0.25)
    assert day_threshold(scores, 0.5, floor=0.35) == pytest.approx(0.35)


def test_embed_papers_uses_cache(tmp_path):
    papers = pd.DataFrame({"id": ["a", "b"], "text": ["recommend", "vision"]})
    embedder = BagOfWords()
    cache = tmp_path / "emb.npz"
    first = embed_papers(papers, embedder, cache)
    again = embed_papers(papers.iloc[::-1], embedder, cache)
    assert embedder.calls == 2
    assert np.allclose(first[::-1], again)


def test_with_labels_and_pooling():
    pool = pd.DataFrame({"id": list("abcd"), "day": ["d1"] * 4, "s": [4.0, 3.0, 2.0, 1.0]})
    labels = pd.DataFrame(
        {"id": ["a", "d"], "label": [1, 0], "annotator": ["u", "u"], "in_sample": [True, False]}
    )
    frame = with_labels(pool, labels, "u")
    assert frame["label"].tolist() == [1, 0, 0, 0]
    assert frame["in_sample"].tolist() == [True, False, False, False]
    assert unlabeled_top(frame, ["s"], depth=2)["id"].tolist() == ["b"]


def test_cross_day_picks_on_one_day_and_reports_other():
    idx = pd.MultiIndex.from_product([["m1", "m2"], ["d1", "d2"]])
    table = pd.DataFrame(
        {
            "Recall@50": [1.0, 0.5, 0.5, 1.0],
            "NDCG@5": [1, 1, 1, 1],
            "ранг релевантных": [0.1] * 4,
        },
        index=idx,
    )
    result = cross_day(table)
    assert result.set_index("подбор").loc["d1", "выбран"] == "m1"
    assert result.set_index("подбор").loc["d1", "Recall@50"] == 0.5
    assert result.set_index("подбор").loc["d2", "выбран"] == "m2"


def test_sent_digest_marks_main_and_explore_slots():
    frame = pd.DataFrame(
        {
            "day": ["d1"] * 60,
            "id": [f"p{i}" for i in range(60)],
            "score": np.linspace(1.0, 0.0, 60),
            "label": [1] * 3 + [0] * 57,
            "labeled": [True] * 10 + [False] * 50,
        }
    )
    sent = sent_digest(frame, "score", percentile=0.95, floor=0.0)
    assert sent["слот"].tolist() == ["основное"] * 3 + ["широкий отбор"]
    summary = digest_summary(sent, ["d1"]).loc["d1"]
    assert summary["точность основных"] == 1.0 and summary["основных"] == 3
    baseline = sent_digest(frame.assign(score=[2.0] * 2 + [0.0] * 58), "score")
    assert sorted(baseline["id"]) == ["p0", "p1"]
