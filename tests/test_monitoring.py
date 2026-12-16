import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from digest import monitoring
from digest.service import variant
from digest.simulation import at, business_days, simulate

START = date(2026, 11, 2)


def digests_frame(users: int, days: int, base: float, lift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for uid in range(users):
        for batch in business_days(START, days):
            chosen = variant(uid, batch)
            chance = base + (lift if chosen == "mvp" else 0.0)
            rows.append(
                {
                    "user_id": uid,
                    "batch": batch,
                    "variant": chosen,
                    "delivered": True,
                    "with_save": bool(rng.random() < chance),
                }
            )
    return pd.DataFrame(rows)


def test_srm_detects_imbalance():
    assert monitoring.srm(50, 50) == 1.0
    assert monitoring.srm(0, 0) == 1.0
    assert monitoring.srm(70, 30) < 0.001
    assert 0.3 < monitoring.srm(53, 47) < 0.6


def test_deadline_is_nine_msk_on_next_business_day():
    friday = date(2026, 12, 11)
    assert monitoring.send_day(friday) == date(2026, 12, 14)
    assert monitoring.deadline(friday) == datetime(2026, 12, 14, 6, 0, tzinfo=UTC)


def test_target_effect_finds_lift_and_aa_covers_zero():
    lifted = monitoring.target_effect(digests_frame(30, 20, 0.4, 0.3, 1), 1000, 500)
    assert lifted["effect"] > 0.15 and lifted["ci_low"] > 0
    assert lifted["p_permutation"] < 0.01
    assert lifted["rate_mvp"] > lifted["rate_baseline"]
    null = monitoring.target_effect(digests_frame(30, 20, 0.4, 0.0, 2), 1000, 500)
    assert null["ci_low"] < 0 < null["ci_high"]
    assert null["p_permutation"] > 0.05


def test_target_effect_without_both_variants_is_empty():
    frame = digests_frame(3, 1, 0.5, 0.0, 0)
    result = monitoring.target_effect(frame)
    assert result["effect"] is None and result["users"] == 0


def test_logs_daily_guards_and_overview_on_simulated_pilot(session, settings, tmp_path: Path):
    stats = simulate(session, START, days=10, users=8, seed=3)
    batches = business_days(START, 10)
    logs = monitoring.load_logs(session, START, batches[-1])
    assert len(logs.digests) == stats["digests"]
    assert len(logs.items) == stats["impressions"]
    assert int(logs.items["saved"].sum()) == stats["saves"]
    table = monitoring.daily_table(logs)
    assert len(table) == 10
    assert (table["mvp"] + table["baseline"] == table["digests"]).all()
    assert (table["on_time"] <= table["delivered"]).all()
    now = at(batches[-1], 12) + timedelta(days=30)
    guards = monitoring.guards(logs, settings, now)
    assert guards["disabled_share"]["value"] == 1 / 8
    assert 0 < guards["empty_share_mvp"]["value"] < 0.3
    assert guards["on_time_share"]["value"] > 0.85
    assert guards["rub_per_user_month"]["value"] > 0
    shown = {(p["slot"], p["position"]) for p in monitoring.positions(logs.items)}
    assert ("explore", 5) in shown and ("main", 1) in shown
    view = monitoring.overview(session, settings, 60, tmp_path, today=batches[-1])
    json.dumps(view, allow_nan=False)
    assert view["pilot"]["blinded"] and "effect" not in view["pilot"]
    assert view["llm"]["stages"] and view["runs"]
    open_view = monitoring.overview(
        session, settings.model_copy(update={"pilot_unblind": True}), 60, tmp_path, batches[-1]
    )
    assert open_view["pilot"]["effect"] is not None


def test_daily_report_and_undelivered(session, settings):
    simulate(session, START, days=3, users=4, seed=5)
    batch = business_days(START, 3)[-1]
    text = monitoring.daily_report(session, settings, batch)
    assert f"Пакет {batch:%d.%m}" in text
    assert "Дайджесты: 3" in text and "Прогон: загрузка" in text
    assert monitoring.undelivered(session, batch) <= 4
