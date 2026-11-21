"""Профиль интересов пользователя (БТ-1): описание, ключевые слова и любимые статьи."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from digest.preprocess import clean_text


@dataclass(frozen=True)
class Profile:
    annotator: str
    description: str
    keywords: tuple[str, ...]
    favorites: tuple[str, ...]
    """Тексты любимых статей: заголовок и аннотация."""

    @classmethod
    def load(cls, path: Path) -> Profile:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        favorites = tuple(
            clean_text(f"{p['title'].strip()}. {p['abstract'].strip()}")
            for p in raw.get("favorite_papers", [])
        )
        return cls(
            annotator=raw.get("annotator", Path(path).stem.removeprefix("profile_")),
            description=raw.get("description", "").strip(),
            keywords=tuple(k.lower() for k in raw.get("keywords", [])),
            favorites=favorites,
        )
