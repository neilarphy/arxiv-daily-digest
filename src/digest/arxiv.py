from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from zoneinfo import ZoneInfo

import feedparser
import httpx
import pandas as pd

from digest.preprocess import prepare

API_URL = "https://export.arxiv.org/api/query"
CATEGORIES = ("cs.LG", "cs.AI")
PAUSE_S = 3.0
USER_AGENT = "arxiv-daily-digest (https://github.com/neilarphy/arxiv-daily-digest)"
NEW_YORK = ZoneInfo("America/New_York")
MOSCOW = ZoneInfo("Europe/Moscow")
CUTOFF = dtime(14, 0)


class Client:
    def __init__(self) -> None:
        self._http = httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True
        )
        self._last = 0.0

    def get(self, url: str, params: dict | None = None, retries: int = 5) -> httpx.Response:
        for attempt in range(retries):
            wait = PAUSE_S - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError:
                if attempt == retries - 1:
                    raise
                time.sleep(PAUSE_S * (attempt + 2))
                continue
            if response.status_code in (429, 500, 502, 503) and attempt < retries - 1:
                limited = response.status_code == 429
                time.sleep(30 * 2**attempt if limited else PAUSE_S * (attempt + 2))
                continue
            return response
        raise RuntimeError("unreachable")


def submitted_query(categories: Sequence[str], start: datetime, end: datetime) -> str:
    cats = " OR ".join(f"cat:{c}" for c in categories)
    span = f"[{start:%Y%m%d%H%M} TO {end:%Y%m%d%H%M}]"
    return f"({cats}) AND submittedDate:{span}"


def parse_entry(entry: feedparser.FeedParserDict) -> dict:
    arxiv_id, _, version = entry.id.rsplit("/", 1)[-1].partition("v")
    return {
        "id": arxiv_id,
        "version": int(version or 1),
        "title": " ".join(entry.title.split()),
        "abstract": " ".join(entry.summary.split()),
        "authors": [a.name for a in entry.get("authors", [])],
        "primary_category": entry.arxiv_primary_category["term"],
        "categories": [t["term"] for t in entry.get("tags", [])],
        "published": entry.published,
        "updated": entry.updated,
        "comment": entry.get("arxiv_comment"),
        "journal_ref": entry.get("arxiv_journal_ref"),
        "doi": entry.get("arxiv_doi"),
    }


def fetch_range(
    client: Client,
    start: datetime,
    end: datetime,
    categories: Sequence[str] = CATEGORIES,
    page_size: int = 1000,
) -> list[dict]:
    query = submitted_query(categories, start.astimezone(UTC), end.astimezone(UTC))
    rows: list[dict] = []
    offset = 0
    while True:
        params = {
            "search_query": query,
            "start": offset,
            "max_results": page_size,
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }
        feed = feedparser.parse(client.get(API_URL, params).text)
        total = int(feed.feed.get("opensearch_totalresults", 0))
        if total and not feed.entries and offset < total:
            feed = feedparser.parse(client.get(API_URL, params).text)
        rows.extend(parse_entry(e) for e in feed.entries)
        offset += page_size
        if offset >= total or not feed.entries:
            return rows


def fetch_day(client: Client, day: date, page_size: int = 1000) -> list[dict]:
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    end = start + timedelta(days=1) - timedelta(minutes=1)
    return fetch_range(client, start, end, CATEGORIES, page_size)


def fetch_ids(client: Client, ids: Sequence[str]) -> list[dict]:
    if not ids:
        return []
    params = {"id_list": ",".join(ids), "max_results": len(ids)}
    feed = feedparser.parse(client.get(API_URL, params).text)
    return [parse_entry(e) for e in feed.entries if "title" in e]


def previous_weekday(day: date) -> date:
    day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def batch_window(batch: date) -> tuple[datetime, datetime]:
    end = datetime.combine(batch, CUTOFF, NEW_YORK)
    start = datetime.combine(previous_weekday(batch), CUTOFF, NEW_YORK)
    return start, end


def digest_batch(now: datetime | None = None) -> date:
    now = now or datetime.now(MOSCOW)
    return previous_weekday(now.astimezone(MOSCOW).date())


def fetch_batch(
    client: Client, batch: date, categories: Sequence[str] = CATEGORIES
) -> pd.DataFrame:
    start, end = batch_window(batch)
    rows = fetch_range(client, start - timedelta(hours=1), end + timedelta(hours=1), categories)
    if not rows:
        return prepare(pd.DataFrame(columns=["id", "version", "title", "abstract", "published"]))
    papers = prepare(pd.DataFrame(rows))
    return papers[papers["batch"] == batch.isoformat()].reset_index(drop=True)
