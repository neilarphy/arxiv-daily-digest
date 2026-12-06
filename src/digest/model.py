from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from digest.baseline import KeywordRanker
from digest.profile import Profile


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class FastEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 16,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.name = model_name
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.threads = threads
        self._model = None

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.name, cache_dir=self.cache_dir, threads=self.threads)
        return np.array(list(self._model.embed(list(texts), batch_size=self.batch_size)))


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class EmbeddingRanker:
    def __init__(
        self,
        embedder: Embedder,
        favorite_weight: float = 0.25,
        aggregation: str = "weighted",
        hybrid: bool = False,
    ) -> None:
        if aggregation not in {"weighted", "max"}:
            raise ValueError(f"неизвестная агрегация: {aggregation}")
        self.embedder = embedder
        self.favorite_weight = favorite_weight
        self.aggregation = aggregation
        self.hybrid = hybrid
        self.queries: np.ndarray | None = None
        self.keywords: KeywordRanker | None = None

    @property
    def name(self) -> str:
        model = self.embedder.name.split("/")[-1]
        profile = "max" if self.aggregation == "max" else f"w={self.favorite_weight:g}"
        return f"{model}, {profile}" + (", гибрид" if self.hybrid else "")

    @classmethod
    def from_vector(cls, embedder: Embedder, vector: np.ndarray) -> EmbeddingRanker:
        ranker = cls(embedder)
        ranker.queries = normalize(np.asarray(vector, dtype=float))[None, :]
        return ranker

    def fit(self, profile: Profile) -> EmbeddingRanker:
        favorites = normalize(self.embedder.embed(profile.favorites)) if profile.favorites else None
        description = (
            normalize(self.embedder.embed([profile.description]))[0]
            if profile.description
            else None
        )
        if favorites is None and description is None:
            raise ValueError("в профиле нет ни описания, ни любимых статей")
        if self.aggregation == "max":
            parts = [p for p in (favorites, description) if p is not None]
            self.queries = normalize(np.vstack(parts))
        elif favorites is None:
            self.queries = description[None, :]
        elif description is None:
            self.queries = normalize(favorites.mean(axis=0))[None, :]
        else:
            w = self.favorite_weight
            self.queries = normalize((1 - w) * description + w * favorites.mean(axis=0))[None, :]
        self.keywords = KeywordRanker.from_profile(profile) if self.hybrid else None
        return self

    def score_vectors(self, vectors: np.ndarray, texts: Sequence[str] | None = None) -> np.ndarray:
        if self.queries is None:
            raise RuntimeError("сначала fit(profile)")
        cosine = (vectors @ self.queries.T).max(axis=1)
        if self.keywords is None:
            return cosine
        if texts is None:
            raise ValueError("гибриду нужны тексты статей")
        return self.keywords.score(texts) + cosine

    def score(self, texts: Sequence[str]) -> np.ndarray:
        return self.score_vectors(normalize(self.embedder.embed(texts)), texts)

    def update(
        self,
        saved: np.ndarray,
        skipped: np.ndarray | None = None,
        beta: float = 0.5,
        gamma: float = 0.1,
    ) -> EmbeddingRanker:
        if self.queries is None or self.queries.shape[0] != 1:
            raise RuntimeError("обновление поддерживается только для взвешенного профиля после fit")
        vector = self.queries[0].copy()
        if len(saved):
            vector = vector + beta * normalize(saved).mean(axis=0)
        if skipped is not None and len(skipped):
            vector = vector - gamma * normalize(skipped).mean(axis=0)
        self.queries = normalize(vector)[None, :]
        return self


def day_threshold(scores: np.ndarray, percentile: float, floor: float) -> float:
    return max(float(np.quantile(scores, percentile)), floor)


def select_digest(
    scores: np.ndarray,
    k: int = 5,
    threshold: float = -np.inf,
    explore: bool = True,
    explore_depth: int = 50,
    seed: int = 0,
) -> list[int]:
    order = np.argsort(-np.asarray(scores), kind="stable")
    main_slots = k - 1 if explore else k
    main = [int(i) for i in order if scores[i] >= threshold][:main_slots]
    if not main or not explore:
        return main
    pool = [int(i) for i in order[k:explore_depth] if int(i) not in main]
    if pool:
        main.append(int(np.random.default_rng(seed).choice(pool)))
    return main
