from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from digest.profile import Profile


class KeywordRanker:
    name = "ключевые слова"

    def __init__(self, keywords: Sequence[str]) -> None:
        self.keywords = [k.lower() for k in keywords if k.strip()]

    @classmethod
    def from_profile(cls, profile: Profile) -> KeywordRanker:
        return cls(profile.keywords)

    def score(self, texts: Sequence[str]) -> np.ndarray:
        lowered = [t.lower() for t in texts]
        return np.array([sum(k in t for k in self.keywords) for t in lowered], dtype=float)
