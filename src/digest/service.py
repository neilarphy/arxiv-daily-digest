from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from digest.baseline import KeywordRanker
from digest.config import Settings
from digest.db import (
    Click,
    Digest,
    Event,
    Impression,
    LLMCall,
    Paper,
    PaperSummary,
    Reaction,
    Run,
    User,
    from_bytes,
    to_bytes,
)
from digest.fulltext import FullText
from digest.llm import LLM
from digest.metrics import rank_day
from digest.model import Embedder, EmbeddingRanker, day_threshold, normalize, select_digest
from digest.preprocess import clean_text
from digest.profile import Profile
from digest.prompts import PROMPT_VERSION
from digest.summarize import summarize

VARIANTS = ("mvp", "baseline")
ACTIONS = ("save", "skip")
EPOCH = date(2026, 1, 5)
STATUS_EVENTS = {"paused": "pause", "active": "resume"}


class NotFound(LookupError):
    pass


@dataclass(frozen=True)
class Batch:
    batch: date
    ids: list[str]
    texts: list[str]
    vectors: np.ndarray


def stable_hash(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def variant(user_id: int, batch: date) -> str:
    day = int(np.busday_count(EPOCH, batch))
    return VARIANTS[(stable_hash(user_id) + day) % 2]


def favorite_text(paper: Mapping) -> str:
    return clean_text(f"{paper['title'].strip()}. {paper['abstract'].strip()}")


def user_profile(user: User) -> Profile:
    return Profile(
        annotator=str(user.id),
        description=user.description,
        keywords=tuple(user.keywords),
        favorites=tuple(favorite_text(f) for f in user.favorites),
    )


def fit_user(user: User, embedder: Embedder, settings: Settings) -> EmbeddingRanker:
    profile = user_profile(user)
    ranker = EmbeddingRanker(embedder, settings.favorite_weight).fit(profile)
    user.vector = to_bytes(ranker.queries[0])
    user.favorite_vectors = (
        to_bytes(normalize(embedder.embed(list(profile.favorites)))) if profile.favorites else None
    )
    return ranker


def learn(ranker: EmbeddingRanker, paper: np.ndarray, action: str, settings: Settings) -> None:
    paper = paper[None, :]
    empty = np.empty((0, paper.shape[1]))
    saved, skipped = (paper, empty) if action == "save" else (empty, paper)
    ranker.update(saved, skipped, settings.beta, settings.gamma)


def onboard(
    session: Session,
    embedder: Embedder,
    settings: Settings,
    user_id: int,
    description: str = "",
    keywords: Sequence[str] = (),
    favorites: Sequence[Mapping] = (),
) -> User:
    user = session.get(User, user_id) or User(id=user_id)
    user.description = description.strip()
    user.keywords = [k.strip().lower() for k in keywords if k.strip()]
    user.favorites = [
        {"id": f.get("id"), "title": f["title"], "abstract": f["abstract"]} for f in favorites
    ]
    fit_user(user, embedder, settings)
    user.status = "active"
    session.add(user)
    session.add(Event(user_id=user_id, kind="onboard"))
    session.commit()
    return user


def get_user(session: Session, user_id: int) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise NotFound(f"user {user_id}")
    return user


def set_status(session: Session, user_id: int, status: str) -> User:
    user = get_user(session, user_id)
    if user.status != status:
        session.add(Event(user_id=user_id, kind=STATUS_EVENTS.get(status, status)))
    user.status = status
    session.commit()
    return user


def delete_user(session: Session, user_id: int) -> None:
    session.delete(get_user(session, user_id))
    session.add(Event(user_id=user_id, kind="delete"))
    session.commit()


def record_run(
    session: Session, kind: str, batch: date | None, started: datetime, ok: bool, stats: dict
) -> Run:
    run = Run(
        kind=kind,
        batch=batch,
        started_at=started,
        finished_at=datetime.now(UTC),
        ok=ok,
        stats=stats,
    )
    session.add(run)
    session.commit()
    return run


def ingest(
    session: Session,
    embedder: Embedder,
    papers: pd.DataFrame,
    known: Mapping[str, np.ndarray] | None = None,
) -> int:
    if papers.empty:
        return 0
    ids = papers["id"].tolist()
    existing = set(session.scalars(select(Paper.id).where(Paper.id.in_(ids))))
    new = papers[~papers["id"].isin(existing)].reset_index(drop=True)
    if new.empty:
        return 0
    known = known or {}
    missing = [i for i, pid in enumerate(new["id"]) if pid not in known]
    computed = {}
    if missing:
        embedded = normalize(embedder.embed(new.loc[missing, "text"].tolist()))
        computed = dict(zip(new.loc[missing, "id"], embedded, strict=True))
    vectors = [known[pid] if pid in known else computed[pid] for pid in new["id"]]
    session.add_all(
        Paper(
            id=row.id,
            batch=date.fromisoformat(row.batch),
            title=row.title,
            abstract=row.abstract,
            authors=[str(a) for a in row.authors],
            categories=[str(c) for c in row.categories],
            text=row.text,
            embedding=to_bytes(vector),
        )
        for row, vector in zip(new.itertuples(index=False), vectors, strict=True)
    )
    session.commit()
    return len(new)


def reembed(session: Session, embedder: Embedder, settings: Settings) -> dict[str, int]:
    papers = session.scalars(select(Paper).order_by(Paper.id)).all()
    for start in range(0, len(papers), 256):
        part = papers[start : start + 256]
        vectors = normalize(embedder.embed([p.text for p in part]))
        for paper, vector in zip(part, vectors, strict=True):
            paper.embedding = to_bytes(vector)
    users = session.scalars(select(User)).all()
    replayed = 0
    for user in users:
        ranker = fit_user(user, embedder, settings)
        reactions = session.scalars(
            select(Reaction)
            .join(Impression)
            .join(Digest)
            .where(Digest.user_id == user.id, Digest.variant == "mvp")
            .order_by(Reaction.created_at, Reaction.id)
        ).all()
        for reaction in reactions:
            learn(
                ranker, from_bytes(reaction.impression.paper.embedding), reaction.action, settings
            )
        user.vector = to_bytes(ranker.queries[0])
        replayed += len(reactions)
    session.commit()
    return {"papers": len(papers), "users": len(users), "reactions": replayed}


def latest_batch(session: Session) -> date | None:
    return session.scalar(select(func.max(Paper.batch)))


def load_batch(session: Session, batch: date) -> Batch:
    rows = session.execute(
        select(Paper.id, Paper.text, Paper.embedding).where(Paper.batch == batch).order_by(Paper.id)
    ).all()
    if not rows:
        raise NotFound(f"batch {batch}")
    return Batch(
        batch=batch,
        ids=[r.id for r in rows],
        texts=[r.text for r in rows],
        vectors=np.vstack([from_bytes(r.embedding) for r in rows]),
    )


def find_digest(session: Session, user_id: int, batch: date) -> Digest | None:
    return session.scalar(
        select(Digest)
        .where(Digest.user_id == user_id, Digest.batch == batch)
        .options(
            selectinload(Digest.impressions)
            .selectinload(Impression.paper)
            .selectinload(Paper.summary),
            selectinload(Digest.impressions).selectinload(Impression.reaction),
        )
    )


def references(session: Session, user: User) -> tuple[list[dict], np.ndarray]:
    refs, vectors = [], []
    if user.favorite_vectors and user.favorites:
        stored = from_bytes(user.favorite_vectors).reshape(len(user.favorites), -1)
        for favorite, vector in zip(user.favorites, stored, strict=True):
            refs.append({"id": favorite.get("id"), "title": favorite["title"], "kind": "favorite"})
            vectors.append(vector)
    rows = session.execute(
        select(Paper.id, Paper.title, Paper.embedding)
        .join(Impression, Impression.paper_id == Paper.id)
        .join(Digest)
        .join(Reaction)
        .where(Digest.user_id == user.id, Reaction.action == "save")
        .distinct()
    ).all()
    for row in rows:
        refs.append({"id": row.id, "title": row.title, "kind": "saved"})
        vectors.append(from_bytes(row.embedding))
    return refs, np.vstack(vectors) if vectors else np.empty((0, 0))


def reasons(
    session: Session, data: Batch, user: User, picked: Sequence[int], min_similarity: float
) -> list[dict]:
    refs, matrix = references(session, user)
    out = []
    for i in picked:
        text = data.texts[i].lower()
        reason: dict = {"keywords": [k for k in user.keywords if k and k in text], "similar": None}
        if refs:
            scores = matrix @ data.vectors[i]
            for j in np.argsort(-scores, kind="stable"):
                if refs[j]["id"] == data.ids[i]:
                    continue
                if scores[j] >= min_similarity:
                    reason["similar"] = {**refs[j], "score": round(float(scores[j]), 3)}
                break
        out.append(reason)
    return out


def build_digest(session: Session, data: Batch, user: User, settings: Settings) -> Digest:
    existing = find_digest(session, user.id, data.batch)
    if existing is not None:
        return existing
    chosen = variant(user.id, data.batch)
    seed = stable_hash(user.id, data.batch) % 2**32
    k = settings.digest_size
    if chosen == "mvp":
        scores = data.vectors @ from_bytes(user.vector)
        threshold = day_threshold(scores, settings.percentile, settings.floor)
        picked = select_digest(scores, k, threshold, True, settings.explore_depth, seed)
        main = len(select_digest(scores, k - 1, threshold, explore=False))
        slots = ["main"] * main + ["explore"] * (len(picked) - main)
    else:
        scores = KeywordRanker(user.keywords).score(data.texts)
        threshold = None
        picked = [int(i) for i in rank_day(scores, seed)[:k] if scores[i] > 0]
        slots = ["main"] * len(picked)
    why = reasons(session, data, user, picked, settings.reason_min_similarity)
    digest = Digest(
        user_id=user.id,
        batch=data.batch,
        variant=chosen,
        threshold=threshold,
        config_version=settings.config_version,
        impressions=[
            Impression(
                paper_id=data.ids[i],
                position=pos,
                score=float(scores[i]),
                slot=slot,
                reason=reason,
            )
            for pos, (i, slot, reason) in enumerate(zip(picked, slots, why, strict=True), start=1)
        ],
    )
    session.add(digest)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        return find_digest(session, user.id, data.batch)
    return find_digest(session, user.id, data.batch)


def build_all(session: Session, data: Batch, settings: Settings) -> dict[str, int]:
    counts = {"digests": 0, "empty": 0}
    for user in session.scalars(select(User).where(User.status == "active")):
        digest = build_digest(session, data, user, settings)
        counts["digests"] += 1
        counts["empty"] += not digest.impressions
    return counts


def get_impression(session: Session, impression_id: int) -> Impression:
    impression = session.get(Impression, impression_id)
    if impression is None:
        raise NotFound(f"impression {impression_id}")
    return impression


def react(
    session: Session, embedder: Embedder, settings: Settings, impression_id: int, action: str
) -> Reaction:
    if action not in ACTIONS:
        raise ValueError(f"неизвестная реакция: {action}")
    impression = get_impression(session, impression_id)
    if impression.reaction is not None:
        impression.reaction.action = action
        session.commit()
        return impression.reaction
    if impression.digest.variant == "mvp":
        user = session.get(User, impression.digest.user_id, with_for_update=True)
        ranker = EmbeddingRanker.from_vector(embedder, from_bytes(user.vector))
        learn(ranker, from_bytes(impression.paper.embedding), action, settings)
        user.vector = to_bytes(ranker.queries[0])
    reaction = Reaction(impression=impression, action=action)
    session.add(reaction)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        return get_impression(session, impression_id).reaction
    return reaction


def click(session: Session, impression_id: int) -> str:
    impression = get_impression(session, impression_id)
    session.add(Click(impression_id=impression.id))
    session.commit()
    return f"https://arxiv.org/abs/{impression.paper_id}"


def saved(session: Session, user_id: int) -> list[Impression]:
    get_user(session, user_id)
    return list(
        session.scalars(
            select(Impression)
            .join(Digest)
            .join(Reaction)
            .where(Digest.user_id == user_id, Reaction.action == "save")
            .order_by(Digest.batch.desc(), Impression.position)
            .options(selectinload(Impression.paper))
        )
    )


def pending_digests(session: Session, batch: date) -> list[Digest]:
    return list(
        session.scalars(
            select(Digest)
            .join(User)
            .where(Digest.batch == batch, Digest.delivered_at.is_(None), User.status == "active")
            .options(selectinload(Digest.impressions).selectinload(Impression.paper))
        )
    )


def mark_delivered(session: Session, digest: Digest) -> None:
    digest.delivered_at = datetime.now(UTC)
    session.commit()


def caps_spent_today(session: Session) -> float:
    today = datetime.now(UTC).date()
    calls = session.scalars(select(LLMCall.caps).where(func.date(LLMCall.created_at) == today))
    return float(sum(calls))


def summarize_batch(
    session: Session,
    batch: date,
    llm: LLM,
    embedder: Embedder,
    fetch: Callable[[str], FullText | None],
    caps_limit: float,
) -> dict[str, float]:
    paper_ids = session.scalars(
        select(Impression.paper_id)
        .join(Digest)
        .join(User)
        .where(Digest.batch == batch, User.status == "active")
        .distinct()
    ).all()
    counts = {"ok": 0, "fallback": 0, "skipped_budget": 0, "cached": 0, "caps": 0.0}
    spent = caps_spent_today(session)
    for paper_id in sorted(paper_ids):
        if session.get(PaperSummary, paper_id) is not None:
            counts["cached"] += 1
            continue
        if spent >= caps_limit:
            counts["skipped_budget"] += 1
            continue
        paper = session.get(Paper, paper_id)
        result = summarize(
            {"title": paper.title, "abstract": paper.abstract}, fetch(paper_id), llm, embedder
        )
        session.add(
            PaperSummary(
                paper_id=paper_id,
                status=result.status,
                reason=result.reason,
                text=result.text,
                source=result.source,
                sections=result.sections,
                figure_url=result.figure_url,
                figure_caption=result.figure_caption,
                claims=result.claims,
                verdicts={str(k): v for k, v in result.verdicts.items()},
                model=llm.model,
                prompt_version=PROMPT_VERSION,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                caps=result.caps,
                cost_usd=result.cost_usd,
                seconds=result.seconds,
            )
        )
        session.add_all(
            LLMCall(
                paper_id=paper_id,
                stage=c.stage,
                model=c.model,
                prompt_version=c.prompt_version,
                input_tokens=c.input_tokens,
                output_tokens=c.output_tokens,
                caps=c.caps,
                cost_usd=c.cost_usd,
                seconds=c.seconds,
                ok=c.ok,
                error=c.error,
            )
            for c in result.calls
        )
        session.commit()
        spent += result.caps
        counts[result.status] += 1
        counts["caps"] += result.caps
    return counts
