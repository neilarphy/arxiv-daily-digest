"""Бейзлайн отбора: число ключевых слов пользователя в заголовке и аннотации."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from digest.profile import Profile


class KeywordRanker:
    """Скор статьи – сколько разных ключевых слов профиля встречается в тексте (без регистра).

    Ничьи при ранжировании разбиваются случайно (см. digest.metrics.rank_day)."""

    name = "ключевые слова"

    def __init__(self, keywords: Sequence[str]) -> None:
        self.keywords = [k.lower() for k in keywords if k.strip()]

    @classmethod
    def from_profile(cls, profile: Profile) -> KeywordRanker:
        return cls(profile.keywords)

    def score(self, texts: Sequence[str]) -> np.ndarray:
        lowered = [t.lower() for t in texts]
        return np.array([sum(k in t for k in self.keywords) for t in lowered], dtype=float)
