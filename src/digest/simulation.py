from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import numpy as np
from sqlalchemy.orm import Session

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
    to_bytes,
)
from digest.monitoring import MSK, send_day
from digest.service import variant

STAGES = (("extract", 14000, 900), ("judge", 2500, 500), ("summary_ru", 900, 350))
REASONS = ("main_unsupported", "too_many_unsupported", "ru_check_failed", "no_fulltext")
FIRST_USER = 9_000_000_000_000


def business_days(start: date, days: int) -> list[date]:
    out, day = [], start
    while len(out) < days:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime.combine(day, time(hour, minute), MSK).astimezone(UTC)


def simulate(
    session: Session,
    start: date,
    days: int = 20,
    users: int = 10,
    base_save: float = 0.12,
    lift: float = 0.08,
    seed: int = 0,
    papers_per_batch: int = 40,
    dim: int = 16,
) -> dict:
    rng = np.random.default_rng(seed)
    batches = business_days(start, days)
    ids = [FIRST_USER + n for n in range(users)]
    for uid in ids:
        session.add(User(id=uid, description="sim", keywords=["sim"], favorites=[], vector=b""))
        session.add(Event(user_id=uid, kind="onboard", created_at=at(batches[0], 3)))
    pause_user, pause_day = ids[min(2, users - 1)], batches[len(batches) // 3]
    counts = {"digests": 0, "impressions": 0, "saves": 0}
    for batch in batches:
        papers = [f"sim{batch:%m%d}.{n:04d}" for n in range(papers_per_batch)]
        for pid in papers:
            vector = rng.normal(size=dim)
            session.add(
                Paper(
                    id=pid,
                    batch=batch,
                    title=f"Synthetic paper {pid}",
                    abstract="Synthetic abstract.",
                    authors=["Sim"],
                    categories=["cs.LG"],
                    text=f"Synthetic paper {pid}",
                    embedding=to_bytes(vector / np.linalg.norm(vector)),
                )
            )
            ok = rng.random() < 0.9
            caps = 0.0
            for stage, tokens_in, tokens_out in STAGES:
                spent = tokens_in * 0.07 + tokens_out * 0.34
                caps += spent
                session.add(
                    LLMCall(
                        paper_id=pid,
                        stage=stage,
                        model="sim",
                        prompt_version="sim",
                        input_tokens=tokens_in,
                        output_tokens=tokens_out,
                        caps=spent,
                        seconds=float(rng.gamma(4, 2)),
                        ok=True,
                        created_at=at(send_day(batch), 4, 30),
                    )
                )
            session.add(
                PaperSummary(
                    paper_id=pid,
                    status="ok" if ok else "fallback",
                    reason="" if ok else str(rng.choice(REASONS)),
                    model="sim",
                    prompt_version="sim",
                    caps=caps,
                    seconds=float(rng.gamma(6, 4)),
                    created_at=at(send_day(batch), 4, 30),
                )
            )
        session.add(
            Run(
                kind="daily",
                batch=batch,
                started_at=at(send_day(batch), 4, 15),
                finished_at=at(send_day(batch), 4, 40),
                ok=True,
                stats={
                    "papers": papers_per_batch,
                    "fetch_s": round(float(rng.uniform(20, 60)), 1),
                    "embed_s": round(float(rng.uniform(60, 90)), 1),
                    "digests_s": round(float(rng.uniform(1, 3)), 1),
                    "summaries_s": round(float(rng.uniform(300, 900)), 1),
                },
            )
        )
        if batch == pause_day:
            session.add(Event(user_id=pause_user, kind="pause", created_at=at(batch, 12)))
            session.get(User, pause_user).status = "paused"
        for uid in ids:
            if uid == pause_user and batch >= pause_day:
                continue
            chosen = variant(uid, batch)
            empty = rng.random() < (0.08 if chosen == "mvp" else 0.03)
            cards = [] if empty else list(rng.choice(papers, size=5, replace=False))
            delivered = None
            if rng.random() > 0.01:
                late = rng.random() < 0.03
                delivered = at(send_day(batch), 9 if late else 8, 40 if late else 55)
            digest = Digest(
                user_id=uid,
                batch=batch,
                variant=chosen,
                threshold=0.7 if chosen == "mvp" else None,
                config_version="sim",
                created_at=at(send_day(batch), 4, 35),
                delivered_at=delivered,
            )
            session.add(digest)
            session.flush()
            counts["digests"] += 1
            chance = base_save + (lift if chosen == "mvp" else 0.0)
            for position, pid in enumerate(cards, start=1):
                slot = "explore" if chosen == "mvp" and position == 5 else "main"
                impression = Impression(
                    digest_id=digest.id,
                    paper_id=pid,
                    position=position,
                    score=float(rng.uniform(0.7, 0.9)),
                    slot=slot,
                    reason={"keywords": ["sim"], "similar": None},
                )
                session.add(impression)
                session.flush()
                counts["impressions"] += 1
                if delivered is None:
                    continue
                roll = rng.random()
                saved = roll < chance * (1.2 - 0.1 * position)
                if saved:
                    counts["saves"] += 1
                    session.add(Reaction(impression_id=impression.id, action="save"))
                elif roll > 0.8:
                    session.add(Reaction(impression_id=impression.id, action="skip"))
                if rng.random() < (0.4 if saved else 0.05):
                    session.add(Click(impression_id=impression.id))
    session.commit()
    return {"batches": len(batches), "users": users, **counts}
