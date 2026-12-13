from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from digest.config import Settings
from digest.db import (
    Click,
    Digest,
    Event,
    Impression,
    LLMCall,
    PaperSummary,
    Reaction,
    Run,
    User,
)
from digest.service import EPOCH

MSK = ZoneInfo("Europe/Moscow")
DEADLINE = time(9, 0)
SEND_DAYS_PER_MONTH = 21
PAUSE_LIMIT = timedelta(days=7)
GUARD_NAMES = {
    "empty_share_mvp": "пустые дайджесты MVP",
    "disabled_share": "отключили бота",
    "rub_per_user_month": "₽ на пользователя в месяц",
    "annotation_cards_share": "карточки с аннотацией",
    "on_time_share": "доставка до 09:00",
}
LIMITS = {
    "empty_share_mvp": ("≤", 0.20),
    "disabled_share": ("≤", 0.20),
    "rub_per_user_month": ("≤", 150.0),
    "annotation_cards_share": ("≤", 0.20),
    "on_time_share": ("≥", 0.95),
}


@dataclass
class Logs:
    digests: pd.DataFrame
    items: pd.DataFrame
    calls: pd.DataFrame
    summaries: pd.DataFrame
    runs: pd.DataFrame
    events: pd.DataFrame
    users: pd.DataFrame


def frame(rows, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([tuple(r) for r in rows], columns=columns)


def utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


def send_day(batch: date) -> date:
    return pd.Timestamp(np.busday_offset(np.datetime64(batch, "D"), 1, roll="forward")).date()


def deadline(batch: date) -> datetime:
    return datetime.combine(send_day(batch), DEADLINE, MSK).astimezone(UTC)


def load_logs(session: Session, start: date, end: date) -> Logs:
    in_range = Digest.batch.between(start, end)
    items = frame(
        session.execute(
            select(
                Impression.id,
                Impression.digest_id,
                Digest.user_id,
                Digest.batch,
                Digest.variant,
                Impression.position,
                Impression.slot,
                Impression.paper_id,
                Reaction.action,
                PaperSummary.status,
            )
            .join(Digest, Impression.digest_id == Digest.id)
            .outerjoin(Reaction, Reaction.impression_id == Impression.id)
            .outerjoin(PaperSummary, PaperSummary.paper_id == Impression.paper_id)
            .where(in_range)
        ),
        [
            "impression_id",
            "digest_id",
            "user_id",
            "batch",
            "variant",
            "position",
            "slot",
            "paper_id",
            "action",
            "summary_status",
        ],
    )
    clicks = dict(
        session.execute(
            select(Click.impression_id, func.count())
            .join(Impression, Click.impression_id == Impression.id)
            .join(Digest, Impression.digest_id == Digest.id)
            .where(in_range)
            .group_by(Click.impression_id)
        ).all()
    )
    items["clicks"] = items["impression_id"].map(clicks).fillna(0).astype(int)
    items["saved"] = items["action"] == "save"
    items["skipped"] = items["action"] == "skip"
    digests = frame(
        session.execute(
            select(
                Digest.id,
                Digest.user_id,
                Digest.batch,
                Digest.variant,
                Digest.created_at,
                Digest.delivered_at,
            ).where(in_range)
        ),
        ["id", "user_id", "batch", "variant", "created_at", "delivered_at"],
    )
    per_digest = items.groupby("digest_id").agg(
        cards=("impression_id", "size"),
        saves=("saved", "sum"),
        skips=("skipped", "sum"),
        clicks=("clicks", "sum"),
    )
    digests = digests.join(per_digest, on="id")
    for column in ("cards", "saves", "skips", "clicks"):
        digests[column] = digests[column].fillna(0).astype(int)
    digests["delivered_at"] = utc(digests["delivered_at"])
    digests["delivered"] = digests["delivered_at"].notna()
    limits = digests["batch"].map(deadline)
    digests["on_time"] = digests["delivered"] & (digests["delivered_at"] <= utc(limits))
    digests["empty"] = digests["cards"] == 0
    digests["with_save"] = digests["saves"] > 0
    since = datetime.combine(start, time(0), UTC)
    calls = frame(
        session.execute(
            select(
                LLMCall.created_at,
                LLMCall.paper_id,
                LLMCall.stage,
                LLMCall.input_tokens,
                LLMCall.output_tokens,
                LLMCall.caps,
                LLMCall.seconds,
                LLMCall.ok,
            ).where(LLMCall.created_at >= since)
        ),
        [
            "created_at",
            "paper_id",
            "stage",
            "input_tokens",
            "output_tokens",
            "caps",
            "seconds",
            "ok",
        ],
    )
    calls["created_at"] = utc(calls["created_at"])
    summaries = frame(
        session.execute(
            select(
                PaperSummary.paper_id,
                PaperSummary.status,
                PaperSummary.reason,
                PaperSummary.caps,
                PaperSummary.seconds,
                PaperSummary.source,
                PaperSummary.created_at,
            ).where(PaperSummary.created_at >= since)
        ),
        ["paper_id", "status", "reason", "caps", "seconds", "source", "created_at"],
    )
    summaries["created_at"] = utc(summaries["created_at"])
    runs = frame(
        session.execute(
            select(Run.kind, Run.batch, Run.started_at, Run.finished_at, Run.ok, Run.stats)
            .where(Run.started_at >= since)
            .order_by(Run.started_at)
        ),
        ["kind", "batch", "started_at", "finished_at", "ok", "stats"],
    )
    runs["started_at"] = utc(runs["started_at"])
    runs["finished_at"] = utc(runs["finished_at"])
    events = frame(
        session.execute(select(Event.user_id, Event.kind, Event.created_at).order_by(Event.id)),
        ["user_id", "kind", "created_at"],
    )
    events["created_at"] = utc(events["created_at"])
    users = frame(
        session.execute(select(User.id, User.status, User.created_at)),
        ["id", "status", "created_at"],
    )
    return Logs(digests, items, calls, summaries, runs, events, users)


def srm(first: int, second: int) -> float:
    total = first + second
    if total == 0:
        return 1.0
    chi2 = (first - second) ** 2 / total
    return math.erfc(math.sqrt(chi2 / 2))


def daily_table(logs: Logs) -> pd.DataFrame:
    digests, items = logs.digests, logs.items
    if digests.empty:
        return pd.DataFrame()
    table = digests.groupby("batch").agg(
        digests=("id", "size"),
        mvp=("variant", lambda v: int((v == "mvp").sum())),
        baseline=("variant", lambda v: int((v == "baseline").sum())),
        delivered=("delivered", "sum"),
        on_time=("on_time", "sum"),
        empty=("empty", "sum"),
        with_save=("with_save", "sum"),
        cards=("cards", "sum"),
        saves=("saves", "sum"),
        skips=("skips", "sum"),
        clicks=("clicks", "sum"),
    )
    annotation = (
        items.assign(annotation=items["summary_status"] != "ok")
        .groupby("batch")["annotation"]
        .sum()
    )
    table["annotation_cards"] = annotation.reindex(table.index).fillna(0).astype(int)
    table["srm_p"] = [
        srm(int(a), int(b)) for a, b in zip(table["mvp"], table["baseline"], strict=True)
    ]
    table["with_save_share"] = table["with_save"] / table["delivered"].where(table["delivered"] > 0)
    table.index = table.index.map(str)
    return table


def user_diffs(digests: pd.DataFrame) -> pd.Series:
    delivered = digests[digests["delivered"]]
    if delivered.empty:
        return pd.Series(dtype=float)
    rates = delivered.pivot_table(
        index="user_id", columns="variant", values="with_save", aggfunc="mean"
    )
    if not {"mvp", "baseline"} <= set(rates.columns):
        return pd.Series(dtype=float)
    both = rates.dropna(subset=["mvp", "baseline"])
    return both["mvp"] - both["baseline"]


def permutation_p(digests: pd.DataFrame, observed: float, n_perm: int, seed: int) -> float:
    delivered = digests[digests["delivered"]].reset_index(drop=True)
    users, user_index = np.unique(delivered["user_id"], return_inverse=True)
    pairs = np.array(
        [int(np.busday_count(EPOCH, np.datetime64(b, "D"))) // 2 for b in delivered["batch"]]
    )
    groups, group_index = np.unique(
        np.stack([user_index, pairs], axis=1), axis=0, return_inverse=True
    )
    group_index = group_index.ravel()
    is_mvp = (delivered["variant"] == "mvp").to_numpy()
    saved = delivered["with_save"].to_numpy(dtype=float)
    size = len(users)

    def stat(mvp: np.ndarray) -> float:
        n_m = np.bincount(user_index, weights=mvp, minlength=size)
        n_b = np.bincount(user_index, weights=~mvp, minlength=size)
        s_m = np.bincount(user_index, weights=mvp * saved, minlength=size)
        s_b = np.bincount(user_index, weights=~mvp * saved, minlength=size)
        ok = (n_m > 0) & (n_b > 0)
        return float(np.mean(s_m[ok] / n_m[ok] - s_b[ok] / n_b[ok])) if ok.any() else 0.0

    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        flip = rng.random(len(groups)) < 0.5
        hits += abs(stat(is_mvp ^ flip[group_index])) >= abs(observed) - 1e-12
    return (hits + 1) / (n_perm + 1)


def target_effect(
    digests: pd.DataFrame, n_boot: int = 2000, n_perm: int = 2000, seed: int = 0
) -> dict:
    diffs = user_diffs(digests)
    delivered = digests[digests["delivered"]]
    rates = {
        variant: delivered[delivered["variant"] == variant]
        .groupby("user_id")["with_save"]
        .mean()
        .mean()
        for variant in ("mvp", "baseline")
    }
    result = {
        "users": int(len(diffs)),
        "digests_mvp": int((delivered["variant"] == "mvp").sum()),
        "digests_baseline": int((delivered["variant"] == "baseline").sum()),
        "rate_mvp": rates["mvp"],
        "rate_baseline": rates["baseline"],
        "effect": None,
        "ci_low": None,
        "ci_high": None,
        "p_permutation": None,
    }
    if diffs.empty:
        return result
    values = diffs.to_numpy()
    rng = np.random.default_rng(seed)
    boot = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    effect = float(values.mean())
    result.update(
        effect=effect,
        ci_low=float(np.percentile(boot, 5)),
        ci_high=float(np.percentile(boot, 95)),
        p_permutation=permutation_p(digests, effect, n_perm, seed),
    )
    return result


def disabled_share(logs: Logs, now: datetime) -> float | None:
    participants = set(logs.users["id"]) | set(logs.events["user_id"])
    if not participants:
        return None
    last = logs.events.groupby("user_id").last() if not logs.events.empty else pd.DataFrame()
    status = dict(zip(logs.users["id"], logs.users["status"], strict=True))
    disabled = 0
    for user in participants:
        event = last.loc[user] if user in last.index else None
        if event is not None and event["kind"] == "delete":
            disabled += 1
        elif status.get(user) == "paused":
            since = event["created_at"] if event is not None else None
            if since is None or now - since.to_pydatetime() >= PAUSE_LIMIT:
                disabled += 1
    return disabled / len(participants)


def rub_per_user_month(logs: Logs, settings: Settings) -> float | None:
    send_days = logs.digests["batch"].nunique()
    users = (logs.users["status"] == "active").sum()
    if not send_days or not users:
        return None
    caps = float(logs.calls["caps"].sum())
    return caps / send_days * SEND_DAYS_PER_MONTH / users * settings.rub_per_caps


def guards(logs: Logs, settings: Settings, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    digests = logs.digests
    delivered = digests[digests["delivered"]]
    mvp = delivered[delivered["variant"] == "mvp"]
    values = {
        "empty_share_mvp": float(mvp["empty"].mean()) if len(mvp) else None,
        "disabled_share": disabled_share(logs, now),
        "rub_per_user_month": rub_per_user_month(logs, settings),
        "annotation_cards_share": float((logs.items["summary_status"] != "ok").mean())
        if len(logs.items)
        else None,
        "on_time_share": float(digests["on_time"].mean()) if len(digests) else None,
    }
    out = {}
    for name, value in values.items():
        sign, limit = LIMITS[name]
        ok = None if value is None else (value <= limit if sign == "≤" else value >= limit)
        out[name] = {"value": value, "limit": limit, "sign": sign, "ok": ok}
    return out


def positions(items: pd.DataFrame) -> list[dict]:
    if items.empty:
        return []
    rows = []
    for (slot, position), group in items.groupby(["slot", "position"]):
        rows.append(
            {
                "slot": slot,
                "position": int(position),
                "shown": int(len(group)),
                "save_share": float(group["saved"].mean()),
                "skip_share": float(group["skipped"].mean()),
                "click_share": float((group["clicks"] > 0).mean()),
            }
        )
    return rows


def llm_stats(logs: Logs) -> dict:
    calls, summaries = logs.calls, logs.summaries
    stages = []
    for stage, group in calls.groupby("stage"):
        stages.append(
            {
                "stage": stage,
                "calls": int(len(group)),
                "errors": int((~group["ok"].astype(bool)).sum()),
                "input_tokens_mean": float(group["input_tokens"].mean()),
                "output_tokens_mean": float(group["output_tokens"].mean()),
                "seconds_p50": float(group["seconds"].quantile(0.5)),
                "seconds_p95": float(group["seconds"].quantile(0.95)),
                "caps": float(group["caps"].sum()),
            }
        )
    by_day = []
    if not calls.empty:
        days = calls["created_at"].dt.tz_convert(MSK).dt.date
        by_day = [
            {"day": str(day), "caps": float(group["caps"].sum()), "calls": int(len(group))}
            for day, group in calls.groupby(days)
        ]
    per_day_summaries = []
    if not summaries.empty:
        days = summaries["created_at"].dt.tz_convert(MSK).dt.date
        for day, group in summaries.groupby(days):
            reasons = Counter(r.split(":")[0] for r in group["reason"] if r)
            per_day_summaries.append(
                {
                    "day": str(day),
                    "ok": int((group["status"] == "ok").sum()),
                    "fallback": int((group["status"] != "ok").sum()),
                    "reasons": dict(reasons),
                    "caps_median": float(group["caps"].median()),
                    "seconds_median": float(group["seconds"].median()),
                }
            )
    return {
        "stages": stages,
        "caps_by_day": by_day,
        "summaries_by_day": per_day_summaries,
        "summaries": int(len(summaries)),
        "ok_share": float((summaries["status"] == "ok").mean()) if len(summaries) else None,
        "caps_per_paper_median": float(summaries["caps"].median()) if len(summaries) else None,
    }


def runs_table(logs: Logs) -> list[dict]:
    rows = []
    for run in logs.runs.itertuples(index=False):
        stats = run.stats or {}
        rows.append(
            {
                "kind": run.kind,
                "batch": str(run.batch) if run.batch else None,
                "started_at": run.started_at.isoformat(),
                "seconds": (run.finished_at - run.started_at).total_seconds(),
                "ok": bool(run.ok),
                "stages": {
                    key: stats[key]
                    for key in ("fetch_s", "embed_s", "digests_s", "summaries_s")
                    if key in stats
                },
                "error": stats.get("error"),
            }
        )
    return rows


def offline_reports(root: Path) -> dict:
    out = {}
    selection = root / "reports" / "selection" / "results.json"
    if selection.exists():
        data = json.loads(selection.read_text(encoding="utf-8"))
        out["selection"] = {
            "dev": data.get("dev_compare"),
            "holdout": (data.get("holdout") or {}).get("mean"),
            "threshold": data.get("threshold"),
        }
    for name in ("fulltext_eval", "summaries_eval", "judge_eval"):
        path = root / "reports" / "summaries" / f"{name}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            out[name] = {k: v for k, v in data.items() if k not in ("rows", "items")}
    return out


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, date | datetime):
        return value.isoformat()
    return value


def overview(
    session: Session, settings: Settings, days: int, root: Path, today: date | None = None
) -> dict:
    today = today or datetime.now(MSK).date()
    start = today - timedelta(days=days)
    logs = load_logs(session, start, today)
    table = daily_table(logs)
    digests = logs.digests
    delivered = digests[digests["delivered"]]
    pilot = {"blinded": not settings.pilot_unblind}
    pilot["pooled_with_save_share"] = (
        float(delivered["with_save"].mean()) if len(delivered) else None
    )
    if settings.pilot_unblind:
        pilot.update(target_effect(digests))
    totals = {
        "active_users": int((logs.users["status"] == "active").sum()),
        "users": int(len(logs.users)),
        "digests": int(len(digests)),
        "srm_p": srm(
            int((digests["variant"] == "mvp").sum()), int((digests["variant"] == "baseline").sum())
        ),
        "caps_today": float(
            logs.calls.loc[
                logs.calls["created_at"].dt.tz_convert(MSK).dt.date == today, "caps"
            ].sum()
        )
        if len(logs.calls)
        else 0.0,
        "caps_limit": settings.daily_caps_limit,
        "rub_per_caps": settings.rub_per_caps,
    }
    return clean(
        {
            "generated_at": datetime.now(UTC),
            "start": start,
            "end": today,
            "config_version": settings.config_version,
            "totals": totals,
            "guards": guards(logs, settings),
            "daily": table.reset_index().to_dict("records") if not table.empty else [],
            "positions": positions(logs.items),
            "llm": llm_stats(logs),
            "runs": runs_table(logs),
            "pilot": pilot,
            "offline": offline_reports(root),
        }
    )


def spaced(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def daily_report(session: Session, settings: Settings, batch: date, days: int = 30) -> str:
    logs = load_logs(session, batch - timedelta(days=days), batch)
    today = logs.digests[logs.digests["batch"] == batch]
    items = logs.items[logs.items["batch"] == batch]
    mvp = int((today["variant"] == "mvp").sum())
    baseline = int((today["variant"] == "baseline").sum())
    lines = [
        f"📊 Пакет {batch:%d.%m}, отправка {send_day(batch):%d.%m}",
        f"Активных пользователей: {int((logs.users['status'] == 'active').sum())}",
        f"Дайджесты: {len(today)} (MVP {mvp} / бейзлайн {baseline}, "
        f"SRM p={srm(mvp, baseline):.2f})",
        f"Доставлено: {int(today['delivered'].sum())}, до 09:00: {int(today['on_time'].sum())}",
        f"Пустые: {int(today['empty'].sum())}",
    ]
    if len(items):
        annotation = int((items["summary_status"] != "ok").sum())
        lines.append(f"Карточки с аннотацией вместо пересказа: {annotation} из {len(items)}")
    run = logs.runs[(logs.runs["kind"] == "daily") & (logs.runs["batch"] == batch)]
    if len(run):
        last = run.iloc[-1]
        stats = last["stats"] or {}
        if not last["ok"]:
            lines.append(f"⚠️ Ежедневный прогон упал: {stats.get('error', 'без деталей')}")
        stages = [
            f"{name} {stats[key]:.0f} с"
            for key, name in (
                ("fetch_s", "загрузка"),
                ("embed_s", "эмбеддинги"),
                ("digests_s", "отбор"),
                ("summaries_s", "пересказы"),
            )
            if key in stats
        ]
        if stages:
            lines.append("Прогон: " + ", ".join(stages))
        summaries = stats.get("summaries") or {}
        if summaries.get("skipped_budget"):
            lines.append(f"⚠️ Лимит Caps: без пересказа {summaries['skipped_budget']} статей")
    else:
        lines.append("⚠️ Нет записи ежедневного прогона")
    day = send_day(batch)
    spent = 0.0
    if len(logs.calls):
        spent = float(
            logs.calls.loc[logs.calls["created_at"].dt.tz_convert(MSK).dt.date == day, "caps"].sum()
        )
    lines.append(
        f"Caps за {day:%d.%m}: {spaced(spent)} (≈{spent * settings.rub_per_caps:.0f} ₽), "
        f"лимит {spaced(settings.daily_caps_limit)}"
    )
    failed = [
        GUARD_NAMES[name]
        for name, metric in guards(logs, settings).items()
        if metric["ok"] is False
    ]
    lines.append(
        "Защитные метрики за 30 дней: "
        + ("за порогом – " + ", ".join(failed) if failed else "в норме")
    )
    return "\n".join(lines)


def undelivered(session: Session, batch: date) -> int:
    return int(
        session.scalar(
            select(func.count(Digest.id))
            .join(User, User.id == Digest.user_id)
            .where(Digest.batch == batch, Digest.delivered_at.is_(None), User.status == "active")
        )
        or 0
    )
