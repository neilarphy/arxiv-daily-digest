"""Предобработка метаданных arXiv: версии, очистка текста, пул дня и пакет анонса."""

from __future__ import annotations

import re

import pandas as pd

_VERSION = re.compile(r"v\d+$")
_MATH = re.compile(r"\$+([^$]*)\$+")
_COMMAND_WITH_ARG = re.compile(r"\\[a-zA-Z]+\*?\{([^{}]*)\}")
_COMMAND = re.compile(r"\\[a-zA-Z]+\*?|\\.")
_SPACES = re.compile(r"\s+")
ANNOUNCEMENT_CUTOFF = pd.Timedelta(hours=14)


def base_id(arxiv_id: str) -> str:
    """Id без версии: 2610.12345v2 -> 2610.12345."""
    return _VERSION.sub("", arxiv_id)


def deduplicate(papers: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на статью: последняя версия по id без версии."""
    out = papers.assign(id=papers["id"].map(base_id))
    if "version" in out:
        out = out.sort_values("version", kind="stable")
    return out.drop_duplicates("id", keep="last").sort_index()


def clean_text(text: str) -> str:
    """Убирает LaTeX-разметку, оставляя содержимое: $\\mathcal{O}(n)$ -> O(n)."""
    text = _MATH.sub(r"\1", text)
    for _ in range(3):
        text = _COMMAND_WITH_ARG.sub(r"\1", text)
    text = _COMMAND.sub(" ", text).replace("{", "").replace("}", "")
    return _SPACES.sub(" ", text).strip()


def paper_text(papers: pd.DataFrame, clean: bool = True) -> pd.Series:
    """Текст статьи для отбора: заголовок и аннотация."""
    text = papers["title"].str.strip() + ". " + papers["abstract"].str.strip()
    return text.map(clean_text) if clean else text.map(lambda t: _SPACES.sub(" ", t).strip())


def submission_day(published: pd.Series) -> pd.Series:
    """День подачи по UTC в формате YYYY-MM-DD."""
    return pd.to_datetime(published, utc=True).dt.strftime("%Y-%m-%d")


def announcement_batch(published: pd.Series) -> pd.Series:
    """Дата пакета анонса: подача до 14:00 по Нью-Йорку попадает в анонс того же рабочего дня
    (вечером), позже – в следующий; пятница после 14:00 и выходные – в понедельник."""
    local = pd.to_datetime(published, utc=True).dt.tz_convert("America/New_York")
    batch = (local.dt.tz_localize(None) - ANNOUNCEMENT_CUTOFF).dt.normalize() + pd.Timedelta(days=1)
    weekend = batch.dt.day_of_week >= 5
    shift = pd.to_timedelta((7 - batch.dt.day_of_week).where(weekend, 0), unit="D")
    return (batch + shift).dt.strftime("%Y-%m-%d")


def prepare(meta: pd.DataFrame, clean: bool = True) -> pd.DataFrame:
    """Дедупликация, день подачи, пакет анонса и текст для отбора."""
    papers = deduplicate(meta).reset_index(drop=True)
    return papers.assign(
        day=submission_day(papers["published"]),
        batch=announcement_batch(papers["published"]),
        text=paper_text(papers, clean),
    )
