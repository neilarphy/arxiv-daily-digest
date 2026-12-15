from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sqlalchemy import func, select

from digest import monitoring, service
from digest.api import digest_out
from digest.arxiv import Client, digest_batch, fetch_batch
from digest.config import Settings, get_settings, make_embedder, make_llm
from digest.db import Paper, User, make_engine, make_sessions, to_bytes
from digest.fulltext import fetch_fulltext
from digest.model import EmbeddingRanker, normalize
from digest.preprocess import prepare
from digest.profile import Profile

ROOT = Path(__file__).resolve().parents[2]
SEED_BASE = 10**12
log = logging.getLogger("digest.jobs")


def reload_api(settings: Settings) -> None:
    try:
        httpx.post(
            f"{settings.api_url.rstrip('/')}/admin/reload",
            headers={"X-Admin-Token": settings.admin_token},
            timeout=10,
        ).raise_for_status()
    except httpx.HTTPError as exc:
        log.warning("API не перечитал пакет: %s", exc)


def record(settings: Settings, kind: str, batch: date | None, started, ok: bool, stats) -> None:
    try:
        sessions = make_sessions(make_engine(settings.database_url))
        with sessions() as session:
            service.record_run(session, kind, batch, started, ok, stats)
    except Exception as exc:
        log.warning("прогон %s не записан: %s", kind, exc)


def recorded(
    settings: Settings, kind: str, batch: date | None, work: Callable[[], tuple[int, dict]]
) -> int:
    started = datetime.now(UTC)
    try:
        code, stats = work()
    except Exception as exc:
        record(settings, kind, batch, started, False, {"error": str(exc)[:500]})
        raise
    record(settings, kind, batch, started, code == 0, stats)
    print(json.dumps({"batch": str(batch), **stats}, ensure_ascii=False))
    return code


def daily_work(settings: Settings, batch: date) -> tuple[int, dict]:
    sessions = make_sessions(make_engine(settings.database_url))
    started = time.perf_counter()
    papers = fetch_batch(Client(), batch, settings.categories)
    fetched = time.perf_counter()
    if papers.empty:
        return 1, {"papers": 0, "error": "пакет пуст"}
    embedder = make_embedder(settings)
    with sessions() as session:
        added = service.ingest(session, embedder, papers)
        embedded = time.perf_counter()
        counts = service.build_all(session, service.load_batch(session, batch), settings)
        built = time.perf_counter()
        summaries = run_summaries(settings, session, batch, embedder)
    finished = time.perf_counter()
    reload_api(settings)
    return 0, {
        "papers": len(papers),
        "added": added,
        "fetch_s": round(fetched - started, 1),
        "embed_s": round(embedded - fetched, 1),
        "digests_s": round(built - embedded, 1),
        "summaries_s": round(finished - built, 1),
        **counts,
        "summaries": summaries,
    }


def daily(settings: Settings, batch: date | None) -> int:
    batch = batch or digest_batch()
    return recorded(settings, "daily", batch, lambda: daily_work(settings, batch))


def run_summaries(settings: Settings, session, batch: date, embedder) -> dict:
    if not settings.bothub_api_key:
        return {"skipped": "нет BOTHUB_API_KEY"}
    client = Client()
    cache = ROOT / settings.fulltext_cache

    def fetch(paper_id: str):
        return fetch_fulltext(client, paper_id, cache)

    return service.summarize_batch(
        session, batch, make_llm(settings), embedder, fetch, settings.daily_caps_limit
    )


def summarize_cmd(settings: Settings, batch: date | None) -> int:
    sessions = make_sessions(make_engine(settings.database_url))
    with sessions() as session:
        batch = batch or service.latest_batch(session)

    def work() -> tuple[int, dict]:
        started = time.perf_counter()
        with sessions() as session:
            counts = run_summaries(settings, session, batch, make_embedder(settings))
        return 0, {**counts, "seconds": round(time.perf_counter() - started, 1)}

    return recorded(settings, "summarize", batch, work)


def unseed(settings: Settings) -> int:
    sessions = make_sessions(make_engine(settings.database_url))
    with sessions() as session:
        users = session.scalars(select(User).where(User.id >= SEED_BASE)).all()
        for user in users:
            session.delete(user)
        session.commit()
    print(json.dumps({"deleted_users": len(users)}))
    return 0


def reembed(settings: Settings) -> int:
    sessions = make_sessions(make_engine(settings.database_url))
    started = time.perf_counter()
    with sessions() as session:
        counts = service.reembed(session, make_embedder(settings), settings)
    print(
        json.dumps(
            {
                **counts,
                "model": settings.embedding_model,
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
    )
    return 0


def build(settings: Settings, batch: date | None) -> int:
    sessions = make_sessions(make_engine(settings.database_url))
    with sessions() as session:
        batch = batch or service.latest_batch(session)
        started = time.perf_counter()
        counts = service.build_all(session, service.load_batch(session, batch), settings)
    report = {"batch": str(batch), **counts, "build_s": round(time.perf_counter() - started, 2)}
    print(json.dumps(report))
    return 0


async def _send(settings: Settings, batch: date) -> dict[str, int]:
    from digest.bot import make_bot, send_digest

    sessions = make_sessions(make_engine(settings.database_url))
    bot = make_bot(settings)
    counts = {"sent": 0, "failed": 0}
    try:
        with sessions() as session:
            papers = session.scalar(select(func.count(Paper.id)).where(Paper.batch == batch)) or 0
            for digest in service.pending_digests(session, batch):
                try:
                    payload = digest_out(digest, settings.public_url, papers)
                    payload = payload.model_dump(mode="json")
                    await send_digest(bot, digest.user_id, payload)
                except Exception as exc:
                    counts["failed"] += 1
                    log.warning("дайджест %s не доставлен: %s", digest.user_id, exc)
                    continue
                service.mark_delivered(session, digest)
                counts["sent"] += 1
    finally:
        await bot.session.close()
    return counts


def send(settings: Settings, batch: date | None) -> int:
    batch = batch or digest_batch()

    def work() -> tuple[int, dict]:
        counts = asyncio.run(_send(settings, batch))
        return (1 if counts["failed"] else 0), counts

    return recorded(settings, "send", batch, work)


async def notify(settings: Settings, text: str) -> None:
    from digest.bot import make_bot

    bot = make_bot(settings)
    try:
        await bot.send_message(settings.admin_chat_id, text, parse_mode=None)
    finally:
        await bot.session.close()


def report(settings: Settings, batch: date | None) -> int:
    batch = batch or digest_batch()
    sessions = make_sessions(make_engine(settings.database_url))
    with sessions() as session:
        text = monitoring.daily_report(session, settings, batch)
    print(text)
    if settings.admin_chat_id:
        asyncio.run(notify(settings, text))
    return 0


def check(settings: Settings, batch: date | None) -> int:
    batch = batch or digest_batch()
    sessions = make_sessions(make_engine(settings.database_url))
    with sessions() as session:
        missing = monitoring.undelivered(session, batch)
    if not missing:
        print(json.dumps({"batch": str(batch), "undelivered": 0}))
        return 0
    text = f"🚨 Пакет {batch:%d.%m}: к 09:05 МСК не доставлено дайджестов – {missing}"
    print(text)
    if settings.admin_chat_id:
        asyncio.run(notify(settings, text))
    return 1


def seed(
    settings: Settings,
    batch: date,
    users: int,
    meta: Path,
    embeddings: Path,
    profile_path: Path,
    noise: float = 0.03,
) -> int:
    sessions = make_sessions(make_engine(settings.database_url))
    papers = prepare(pd.read_parquet(meta))
    papers = papers[papers["batch"] == batch.isoformat()].reset_index(drop=True)
    wanted = set(papers["id"])
    with np.load(embeddings) as stored:
        known = {
            pid: vector
            for pid, vector in zip(stored["ids"], stored["vectors"], strict=True)
            if pid in wanted
        }
    embedder = make_embedder(settings)
    profile = Profile.load(profile_path)
    base = EmbeddingRanker(embedder, settings.favorite_weight).fit(profile).queries[0]
    rng = np.random.default_rng(0)
    with sessions() as session:
        added = service.ingest(session, embedder, papers, known)
        ids = [SEED_BASE + i for i in range(users)]
        existing = set(session.scalars(select(User.id).where(User.id.in_(ids))))
        session.add_all(
            User(
                id=uid,
                description=profile.description,
                keywords=list(profile.keywords),
                favorites=[],
                vector=to_bytes(normalize(base + rng.normal(0, noise, base.shape))),
                status="active",
            )
            for uid in ids
            if uid not in existing
        )
        session.commit()
    reload_api(settings)
    print(json.dumps({"batch": str(batch), "papers": len(papers), "added": added, "users": users}))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="digest.jobs")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("daily", "send", "build", "summarize", "report", "check"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--batch", type=date.fromisoformat)
    sub.add_parser("init-db")
    sub.add_parser("unseed")
    sub.add_parser("reembed")
    seed_cmd = sub.add_parser("seed")
    seed_cmd.add_argument("--batch", type=date.fromisoformat, default=date(2026, 9, 28))
    seed_cmd.add_argument("--users", type=int, default=1000)
    seed_cmd.add_argument("--meta", type=Path, default=ROOT / "data/raw/arxiv_meta.parquet")
    seed_cmd.add_argument(
        "--embeddings",
        type=Path,
        default=ROOT / "data/raw/embeddings/all-MiniLM-L6-v2-clean.npz",
    )
    seed_cmd.add_argument("--profile", type=Path, default=ROOT / "data/gold/profile_silver.json")
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.command == "init-db":
        make_sessions(make_engine(settings.database_url))
        return 0
    if args.command == "daily":
        return daily(settings, args.batch)
    if args.command == "send":
        return send(settings, args.batch)
    if args.command == "build":
        return build(settings, args.batch)
    if args.command == "summarize":
        return summarize_cmd(settings, args.batch)
    if args.command == "report":
        return report(settings, args.batch)
    if args.command == "check":
        return check(settings, args.batch)
    if args.command == "unseed":
        return unseed(settings)
    if args.command == "reembed":
        return reembed(settings)
    return seed(settings, args.batch, args.users, args.meta, args.embeddings, args.profile)


if __name__ == "__main__":
    sys.exit(main())
