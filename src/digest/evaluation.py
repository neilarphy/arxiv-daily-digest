from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from digest.metrics import METRICS, evaluate_days, rank_day
from digest.model import Embedder, day_threshold, normalize, select_digest
from digest.preprocess import prepare


@dataclass
class GoldSet:
    pool: pd.DataFrame
    labels: pd.DataFrame
    profiles: dict[str, Path] = field(default_factory=dict)

    @property
    def annotators(self) -> list[str]:
        return sorted(self.labels["annotator"].unique())


def load_labels(gold_dir: Path) -> pd.DataFrame:
    frames = []
    for prefix, in_sample in (("gold", True), ("pool", False)):
        for path in sorted(Path(gold_dir).glob(f"{prefix}_*.csv")):
            if path.stem.endswith("_sample"):
                continue
            frames.append(pd.read_csv(path, dtype={"id": str}).assign(in_sample=in_sample))
    if not frames:
        return pd.DataFrame(columns=["id", "label", "annotator", "in_sample"])
    return pd.concat(frames, ignore_index=True)


def load_gold(gold_dir: Path, meta_path: Path, profiles_dir: Path, clean: bool = True) -> GoldSet:
    sample = pd.read_csv(Path(gold_dir) / "gold_sample.csv", dtype={"id": str})
    papers = prepare(pd.read_parquet(meta_path), clean)
    pool = papers[papers["day"].isin(sample["day"].unique())].reset_index(drop=True)
    labels = load_labels(gold_dir)
    profiles = {
        a: Path(profiles_dir) / f"profile_{a}.json"
        for a in labels["annotator"].unique()
        if (Path(profiles_dir) / f"profile_{a}.json").exists()
    }
    return GoldSet(pool=pool, labels=labels, profiles=profiles)


def embed_papers(papers: pd.DataFrame, embedder: Embedder, cache: Path | None = None) -> np.ndarray:
    vectors: dict[str, np.ndarray] = {}
    if cache is not None and Path(cache).exists():
        with np.load(cache) as stored:
            vectors = dict(zip(stored["ids"], stored["vectors"], strict=True))
    missing = papers.loc[~papers["id"].isin(vectors), ["id", "text"]]
    if len(missing):
        new = normalize(embedder.embed(missing["text"].tolist()))
        vectors.update(zip(missing["id"], new, strict=True))
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            ids = np.array(list(vectors))
            np.savez(cache, ids=ids, vectors=np.stack([vectors[i] for i in ids]))
    return np.stack([vectors[i] for i in papers["id"]])


def with_labels(pool: pd.DataFrame, labels: pd.DataFrame, annotator: str) -> pd.DataFrame:
    own = labels[labels["annotator"] == annotator].drop_duplicates("id")
    frame = pool.merge(own[["id", "label", "in_sample"]], on="id", how="left")
    frame["labeled"] = frame["label"].notna()
    frame["label"] = frame["label"].fillna(0).astype(int)
    frame["in_sample"] = frame["in_sample"].fillna(False).astype(bool)
    return frame


def unlabeled_top(frame: pd.DataFrame, scores: list[str], depth: int = 10) -> pd.DataFrame:
    picked = set()
    for _, part in frame.groupby("day"):
        for score in scores:
            order = rank_day(part[score].to_numpy())[:depth]
            picked |= set(part["id"].to_numpy()[order])
    return frame[frame["id"].isin(picked) & ~frame["labeled"]]


def per_day_table(frame: pd.DataFrame, scores: dict[str, str], lenient: bool = False):
    return pd.concat({name: evaluate_days(frame, col, lenient) for name, col in scores.items()})[
        METRICS
    ]


def choose(table: pd.DataFrame, day: str, speed: dict[str, float] | None = None) -> str:
    day_rows = table.xs(day, level=1).copy()
    day_rows["скорость"] = [(speed or {}).get(name, 0.0) for name in day_rows.index]
    ranked = day_rows.sort_values(
        ["Recall@50", "NDCG@5", "ранг релевантных", "скорость"],
        ascending=[False, False, True, True],
        kind="stable",
    )
    return ranked.index[0]


def cross_day(table: pd.DataFrame, speed: dict[str, float] | None = None) -> pd.DataFrame:
    days = sorted(table.index.get_level_values(1).unique())
    rows = []
    for fit_day in days:
        best = choose(table, fit_day, speed)
        for check_day in days:
            if check_day != fit_day:
                rows.append(
                    {"подбор": fit_day, "проверка": check_day, "выбран": best}
                    | table.loc[(best, check_day)].to_dict()
                )
    return pd.DataFrame(rows)


def sent_digest(
    frame: pd.DataFrame,
    score: str,
    percentile: float | None = None,
    floor: float | None = None,
    k: int = 5,
    explore_depth: int = 50,
    seed: int = 0,
) -> pd.DataFrame:
    rows = []
    for day, part in frame.groupby("day"):
        scores = part[score].to_numpy()
        if percentile is None:
            picked = [int(i) for i in rank_day(scores, seed)[:k] if scores[i] > 0]
            slots = ["основное"] * len(picked)
        else:
            threshold = day_threshold(scores, percentile, floor)
            picked = select_digest(scores, k, threshold, True, explore_depth, seed)
            main = len(select_digest(scores, k - 1, threshold, explore=False))
            slots = ["основное"] * main + ["широкий отбор"] * (len(picked) - main)
        for position, (i, slot) in enumerate(zip(picked, slots, strict=True), start=1):
            rows.append(
                {
                    "день": day,
                    "позиция": position,
                    "слот": slot,
                    "id": part["id"].iloc[i],
                    "label": int(part["label"].iloc[i]),
                    "размечена": bool(part["labeled"].iloc[i]),
                }
            )
    return pd.DataFrame(rows, columns=["день", "позиция", "слот", "id", "label", "размечена"])


def digest_summary(sent: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    rows = {}
    for day in days:
        part = sent[sent["день"] == day]
        main = part[part["слот"] == "основное"]
        wide = part[part["слот"] == "широкий отбор"]
        rows[day] = {
            "отправлено": len(part),
            "основных": len(main),
            "релевантных среди основных": int((main["label"] == 1).sum()),
            "точность основных": (main["label"] == 1).mean() if len(main) else np.nan,
            "широкий отбор релевантен": int((wide["label"] == 1).sum()),
            "неразмеченных": int((~part["размечена"]).sum()),
            "есть релевантная": bool((part["label"] == 1).any()),
        }
    return pd.DataFrame(rows).T


def write_pool_sample(missing: pd.DataFrame, path: Path) -> int:
    columns = [c for c in ("id", "day", "primary_category", "title", "abstract") if c in missing]
    fresh = missing[columns]
    if Path(path).exists():
        fresh = pd.concat([pd.read_csv(path, dtype={"id": str}), fresh]).drop_duplicates("id")
    fresh.to_csv(path, index=False, lineterminator="\n")
    return len(fresh)
