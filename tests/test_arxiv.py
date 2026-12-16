from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from digest.arxiv import MOSCOW, batch_window, digest_batch, previous_weekday
from digest.preprocess import announcement_batch


def test_previous_weekday_skips_weekend():
    assert previous_weekday(date(2026, 12, 7)) == date(2026, 12, 4)
    assert previous_weekday(date(2026, 12, 8)) == date(2026, 12, 7)


@pytest.mark.parametrize(
    ("now", "batch"),
    [
        (datetime(2026, 12, 7, 4, 15, tzinfo=MOSCOW), date(2026, 12, 4)),
        (datetime(2026, 12, 8, 4, 15, tzinfo=MOSCOW), date(2026, 12, 7)),
        (datetime(2026, 12, 11, 4, 15, tzinfo=MOSCOW), date(2026, 12, 10)),
    ],
)
def test_digest_batch_is_previous_weekday(now, batch):
    assert digest_batch(now) == batch


@pytest.mark.parametrize("batch", [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 4)])
def test_batch_window_matches_announcement_batch(batch):
    start, end = batch_window(batch)
    inside = [start + timedelta(minutes=1), end - timedelta(minutes=1)]
    outside = [start - timedelta(minutes=1), end + timedelta(minutes=1)]
    stamps = pd.Series([t.isoformat() for t in inside + outside])
    assert announcement_batch(stamps).tolist()[:2] == [batch.isoformat()] * 2
    assert batch.isoformat() not in announcement_batch(stamps).tolist()[2:]


def test_monday_window_covers_weekend():
    start, end = batch_window(date(2026, 12, 7))
    assert (start.weekday(), start.hour, end.weekday(), end.hour) == (4, 14, 0, 14)
