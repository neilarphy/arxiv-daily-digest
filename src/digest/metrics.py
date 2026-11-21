"""Офлайн-метрики отбора на пуле дня с пулингом (2.3, этап 2).

Неразмеченные статьи пула считаются нерелевантными. Precision@5, NDCG@5 и HitRate@5 точны, если
размечены top-10 сравниваемых методов. Recall@50 и средний ранг считаются только по статьям
случайной выборки (in_sample): это несмещенные оценки для всего пула дня."""

from __future__ import annotations

import numpy as np
import pandas as pd

K = 5
RECALL_DEPTH = 50
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))
METRICS = ["Recall@50", "Precision@5", "NDCG@5", "HitRate@5", "ранг релевантных"]


def rank_day(scores: np.ndarray, seed: int = 0) -> np.ndarray:
    """Порядок статей по убыванию скора; ничьи разбиваются случайно, но воспроизводимо."""
    scores = np.asarray(scores, dtype=float)
    tiebreak = np.random.default_rng(seed).random(len(scores))
    return np.lexsort((tiebreak, -scores))


def relevance(labels: np.ndarray, lenient: bool = False) -> np.ndarray:
    """1 – релевантна; «не уверен» (-1) – релевантна только в мягком варианте."""
    labels = np.asarray(labels)
    return ((labels == 1) | (lenient & (labels == -1))).astype(float)


def day_metrics(rel: np.ndarray, in_sample: np.ndarray) -> dict[str, float]:
    """rel и in_sample упорядочены по скору."""
    rel = np.asarray(rel, dtype=float)
    rel_sample = rel * np.asarray(in_sample, dtype=bool)
    top = rel[:K]
    idcg = DISCOUNTS[: int(min(rel.sum(), K))].sum()
    n_sample = rel_sample.sum()
    positions = np.flatnonzero(rel_sample) + 1
    return {
        "Recall@50": rel_sample[:RECALL_DEPTH].sum() / n_sample if n_sample else np.nan,
        "Precision@5": top.mean() if len(top) else 0.0,
        "NDCG@5": (top * DISCOUNTS[: len(top)]).sum() / idcg if idcg else 0.0,
        "HitRate@5": float(top.any()),
        "ранг релевантных": positions.mean() / len(rel) if n_sample else np.nan,
    }


def evaluate_days(
    frame: pd.DataFrame, score: str, lenient: bool = False, seed: int = 0
) -> pd.DataFrame:
    """Метрики по каждому дню. В frame нужны колонки day, label, in_sample и скор."""
    rows = {}
    for day, part in frame.groupby("day"):
        order = rank_day(part[score].to_numpy(), seed)
        rel = relevance(part["label"].to_numpy()[order], lenient)
        rows[day] = day_metrics(rel, part["in_sample"].to_numpy()[order])
    return pd.DataFrame(rows).T


def evaluate(frame: pd.DataFrame, score: str, lenient: bool = False, seed: int = 0) -> dict:
    """Среднее метрик по дням."""
    return evaluate_days(frame, score, lenient, seed).mean().to_dict()


def evaluate_random(frame: pd.DataFrame, lenient: bool = False, n_seeds: int = 200) -> dict:
    """Нижняя граница: случайный порядок, усредненный по seed."""
    constant = frame.assign(_random=0.0)
    runs = [evaluate(constant, "_random", lenient, seed=s) for s in range(n_seeds)]
    return pd.DataFrame(runs).mean().to_dict()


def bootstrap(
    frame: pd.DataFrame,
    score: str,
    lenient: bool = False,
    n_boot: int = 1000,
    level: float = 0.9,
    seed: int = 0,
) -> pd.DataFrame:
    """Перцентильные интервалы: статьи ресэмплируются с возвращением внутри каждого дня."""
    rng = np.random.default_rng(seed)
    days = [part for _, part in frame.groupby("day")]
    draws = []
    for _ in range(n_boot):
        resampled = pd.concat(
            part.iloc[rng.integers(0, len(part), len(part))] for part in days
        ).reset_index(drop=True)
        draws.append(evaluate(resampled, score, lenient))
    draws = pd.DataFrame(draws)
    alpha = (1 - level) / 2
    return pd.DataFrame(
        {
            "оценка": pd.Series(evaluate(frame, score, lenient)),
            "низ": draws.quantile(alpha),
            "верх": draws.quantile(1 - alpha),
        }
    )
