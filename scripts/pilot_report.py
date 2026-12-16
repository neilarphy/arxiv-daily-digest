import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from digest import monitoring
from digest.config import get_settings
from digest.db import make_engine, make_sessions

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"


def audit_error(path: Path) -> float | None:
    if not path.exists():
        return None
    labels = pd.read_csv(path)
    labels = labels[labels["label"].isin([0, 1])]
    return float((labels["label"] == 0).mean()) if len(labels) else None


def outcome(effect: dict, guards: dict, audit: float | None) -> tuple[str, list[str]]:
    rate, diff, low = effect.get("rate_mvp"), effect.get("effect"), effect.get("ci_low")
    rub = guards["rub_per_user_month"]["value"]
    reasons = []
    if rate is not None and rate < 0.25 and (diff is None or diff <= 0):
        reasons.append("доля дайджестов с сохранением < 25% и не выше бейзлайна")
    if audit is not None and audit > 0.15:
        reasons.append("ошибок в аудите пересказов > 15%")
    if rub is not None and rub > 300:
        reasons.append("расходы на LLM > 300 ₽ на пользователя в месяц")
    if reasons:
        return "Закрыть", reasons
    failed = [monitoring.GUARD_NAMES[k] for k, v in guards.items() if v["ok"] is False]
    checks = {
        "доля с сохранением в MVP ≥ 50%": rate is not None and rate >= 0.5,
        "разница с бейзлайном ≥ +10 п. п.": diff is not None and diff >= 0.10,
        "нижняя граница 90% ДИ > 0": low is not None and low > 0,
        "защитные метрики в пределах порогов": not failed,
        "ошибок в аудите ≤ 5%": audit is None or audit <= 0.05,
    }
    missed = [name for name, ok in checks.items() if not ok]
    if not missed:
        return "Масштабировать", list(checks)
    return "Доработать", [f"не выполнено: {m}" for m in missed] + [
        f"за порогом: {f}" for f in failed
    ]


def figures(logs: monitoring.Logs, out: Path) -> list[str]:
    paths = []
    delivered = logs.digests[logs.digests["delivered"]]
    if len(delivered):
        share = delivered.groupby(["batch", "variant"])["with_save"].mean().unstack()
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for variant, color, label in (("mvp", BLUE, "MVP"), ("baseline", ORANGE, "Бейзлайн")):
            if variant in share:
                ax.plot(
                    share.index, share[variant], color=color, lw=2, marker="o", ms=4, label=label
                )
        ax.set_ylim(0, 1)
        ax.set_ylabel("доля дайджестов с сохранением")
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left", ncols=2)
        fig.autofmt_xdate()
        fig.tight_layout()
        path = out / "pilot_01_with_save.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path.name)
    rows = monitoring.positions(logs.items)
    if rows:
        frame = pd.DataFrame(rows)
        labels = ["широкий" if r.slot == "explore" else str(r.position) for r in frame.itertuples()]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.bar(labels, frame["save_share"], color=BLUE, width=0.6)
        ax.set_ylabel("доля показов с сохранением")
        ax.set_xlabel("позиция в дайджесте")
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = out / "pilot_02_positions.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path.name)
    return paths


def percent(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def markdown(report: dict) -> str:
    effect, guards = report["effect"], report["guards"]
    lines = [
        f"# Пилот {report['start']} – {report['end']}",
        "",
        f"**Исход: {report['outcome']}**",
        "",
        *[f"- {r}" for r in report["outcome_reasons"]],
        "",
        "## Целевая метрика",
        "",
    ]
    if report["blinded"]:
        lines.append("Сравнение вариантов скрыто: запустите с `--unblind` после конца пилота.")
    else:
        ci = (
            "–"
            if effect["ci_low"] is None
            else f"{100 * effect['ci_low']:+.1f} … {100 * effect['ci_high']:+.1f} п. п."
        )
        diff = "–" if effect["effect"] is None else f"{100 * effect['effect']:+.1f} п. п."
        p_value = "–" if effect["p_permutation"] is None else f"{effect['p_permutation']:.3f}"
        lines += [
            "| Показатель | Значение |",
            "| --- | --- |",
            f"| Доля дайджестов с сохранением, MVP | {percent(effect['rate_mvp'])} |",
            f"| То же, бейзлайн | {percent(effect['rate_baseline'])} |",
            f"| Разница, среднее по пользователям | {diff} |",
            f"| 90% бутстреп-ДИ по пользователям | {ci} |",
            f"| Перестановочный тест внутри пар дней, p | {p_value} |",
            f"| Пользователей с обоими вариантами | {effect['users']} |",
            f"| Дайджестов MVP / бейзлайн | {effect['digests_mvp']} / "
            f"{effect['digests_baseline']} |",
        ]
    lines += ["", "## Защитные метрики", "", "| Метрика | Значение | Порог | Статус |"]
    lines.append("| --- | --- | --- | --- |")
    for key, metric in guards.items():
        value = metric["value"]
        shown = (
            "–"
            if value is None
            else (f"{value:.1f}" if key == "rub_per_user_month" else percent(value))
        )
        limit = (
            f"{metric['limit']:.0f}" if key == "rub_per_user_month" else percent(metric["limit"])
        )
        status = (
            "нет данных" if metric["ok"] is None else ("в норме" if metric["ok"] else "за порогом")
        )
        lines.append(
            f"| {monitoring.GUARD_NAMES[key]} | {shown} | {metric['sign']} {limit} | {status} |"
        )
    lines += [
        f"| ошибки в аудите пересказов | {percent(report['audit_error'])} | ≤ 5,0% | "
        + (
            "нет данных"
            if report["audit_error"] is None
            else "в норме"
            if report["audit_error"] <= 0.05
            else "за порогом"
        )
        + " |",
        "",
        f"SRM по всему пилоту: p = {report['srm_p']:.3f}.",
        "",
        *[f"![{name}]({name})" for name in report["figures"]],
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Итоговый анализ пилота (3.1–3.2)")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--db", help="DATABASE_URL, по умолчанию из .env")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/pilot")
    parser.add_argument("--audit", type=Path, default=ROOT / "reports/summaries/audit_author.csv")
    parser.add_argument("--unblind", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    sessions = make_sessions(make_engine(args.db or settings.database_url))
    with sessions() as session:
        logs = monitoring.load_logs(session, args.start, args.end)
    guards = monitoring.guards(logs, settings)
    effect = monitoring.target_effect(logs.digests) if args.unblind else {}
    audit = audit_error(args.audit)
    result, reasons = outcome(effect, guards, audit) if args.unblind else ("скрыт", [])
    args.out.mkdir(parents=True, exist_ok=True)
    report = monitoring.clean(
        {
            "start": args.start,
            "end": args.end,
            "blinded": not args.unblind,
            "outcome": result,
            "outcome_reasons": reasons,
            "effect": effect,
            "guards": guards,
            "audit_error": audit,
            "srm_p": monitoring.srm(
                int((logs.digests["variant"] == "mvp").sum()),
                int((logs.digests["variant"] == "baseline").sum()),
            ),
            "daily": monitoring.daily_table(logs).reset_index().to_dict("records"),
            "figures": figures(logs, args.out) if args.unblind else [],
        }
    )
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (args.out / "report.md").write_text(markdown(report), encoding="utf-8", newline="\n")
    print(markdown(report))


if __name__ == "__main__":
    main()
