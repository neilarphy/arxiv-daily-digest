from datetime import date

import pandas as pd
import pytest
from fakes import BagOfWords

from digest.config import Settings
from digest.db import make_engine, make_sessions

BATCH = date(2026, 12, 7)
TOPICS = ["recommend retrieval", "vision robot", "graph", "robot graph", "retrieval graph"]


def make_papers(n: int = 60, batch: date = BATCH) -> pd.DataFrame:
    rows = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        title = f"Paper {i} about {topic}"
        abstract = f"We study {topic}."
        rows.append(
            {
                "id": f"2612.{i:05d}",
                "batch": batch.isoformat(),
                "title": title,
                "abstract": abstract,
                "authors": ["A. Author", "B. Author"],
                "categories": ["cs.LG"],
                "text": f"{title}. {abstract}",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, database_url="sqlite://", floor=0.0, public_url="http://t")


@pytest.fixture
def embedder() -> BagOfWords:
    return BagOfWords()


@pytest.fixture
def sessions():
    return make_sessions(make_engine("sqlite://"))


@pytest.fixture
def session(sessions):
    with sessions() as s:
        yield s
