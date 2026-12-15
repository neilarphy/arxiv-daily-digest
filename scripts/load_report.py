import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOAD = ROOT / "reports" / "load"
FIGURES = ROOT / "reports" / "figures"
NAME = re.compile(r"(?P<scenario>\w+?)_c(?P<cores>\d+)w(?P<workers>\d+)_u(?P<users>\d+)_stats")
P95_LIMIT_MS = 500
FAIL_LIMIT = 0.01
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#52514e"]
INK, GRID = "#52514e", "#e6e5e0"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "font.size": 10,
        "svg.hashsalt": "load",
    }
)


def save(fig, path: Path) -> None:
    fig.savefig(path)
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})


def users_axis(ax, users: pd.Series) -> None:
    levels = sorted(users.unique())
    ax.set_xticks(levels, labels=[str(u) for u in levels])
    ax.minorticks_off()


def load_stats() -> pd.DataFrame:
    rows = []
    for path in sorted(LOAD.glob("*_stats.csv")):
        match = NAME.fullmatch(path.stem)
        if match is None:
            continue
        stats = pd.read_csv(path)
        for _, row in stats.iterrows():
            requests = row["Request Count"]
            rows.append(
                {
                    "scenario": match["scenario"],
                    "config": f"ядер: {match['cores']}, воркеров: {match['workers']}",
                    "cores": int(match["cores"]),
                    "users": int(match["users"]),
                    "endpoint": row["Name"],
                    "requests": int(requests),
                    "rps": float(row["Requests/s"]),
                    "p50_ms": float(row["50%"]),
                    "p95_ms": float(row["95%"]),
                    "p99_ms": float(row["99%"]),
                    "fail_share": float(row["Failure Count"]) / requests if requests else 0.0,
                }
            )
    return pd.DataFrame(rows).sort_values(["scenario", "cores", "users", "endpoint"])


def capacity(total: pd.DataFrame) -> dict:
    out = {}
    for (scenario, cores), part in total.groupby(["scenario", "cores"]):
        ok = part[(part["p95_ms"] <= P95_LIMIT_MS) & (part["fail_share"] <= FAIL_LIMIT)]
        best = ok.loc[ok["rps"].idxmax()] if len(ok) else None
        out.setdefault(scenario, {})[f"{cores} cores"] = {
            "max_rps_within_slo": None if best is None else round(best["rps"], 1),
            "users_at_max": None if best is None else int(best["users"]),
            "p95_ms_at_max": None if best is None else best["p95_ms"],
            "peak_rps": round(part["rps"].max(), 1),
        }
    return out


def plot_scenario(total: pd.DataFrame, scenario: str, path: Path, title: str) -> None:
    rows = total[total["scenario"] == scenario]
    if rows.empty:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    for color, (_, part) in zip(COLORS, rows.groupby("cores"), strict=False):
        label = part["config"].iloc[0]
        left.plot(part["users"], part["rps"], marker="o", color=color, label=label)
        right.plot(part["users"], part["p95_ms"], marker="o", color=color, label=label)
    right.axhline(P95_LIMIT_MS, color=INK, linestyle="--", linewidth=1)
    right.text(rows["users"].min(), P95_LIMIT_MS * 1.1, "цель p95 = 500 мс", color=INK, fontsize=9)
    left.set(xscale="log", xlabel="одновременных пользователей", ylabel="запросов в секунду")
    right.set(xscale="log", yscale="log", xlabel="одновременных пользователей", ylabel="p95, мс")
    left.set_title(f"{title}: пропускная способность", loc="left")
    right.set_title("Латентность p95", loc="left")
    users_axis(left, rows["users"])
    users_axis(right, rows["users"])
    left.legend(frameon=False)
    fig.tight_layout()
    save(fig, path)
    plt.close(fig)


def plot_endpoints(stats: pd.DataFrame, cores: int) -> None:
    part = stats[(stats["scenario"] == "mixed") & (stats["cores"] == cores)]
    part = part[part["endpoint"] != "Aggregated"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for color, (endpoint, rows) in zip(COLORS, part.groupby("endpoint"), strict=False):
        ax.plot(rows["users"], rows["p95_ms"], marker="o", color=color, label=endpoint)
    ax.axhline(P95_LIMIT_MS, color=INK, linestyle="--", linewidth=1)
    ax.set(xscale="log", yscale="log", xlabel="одновременных пользователей", ylabel="p95, мс")
    ax.set_title(f"p95 по ручкам, ядер: {cores}", loc="left")
    users_axis(ax, part["users"])
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, FIGURES / "load_02_endpoints.png")
    plt.close(fig)


def main() -> None:
    stats = load_stats()
    total = stats[stats["endpoint"] == "Aggregated"]
    plot_scenario(total, "mixed", FIGURES / "load_01_mixed.png", "Смешанный сценарий")
    plot_endpoints(stats, 2)
    plot_scenario(total, "onboarding", FIGURES / "load_03_onboarding.png", "Онбординг")
    batch_path = LOAD / "batch.json"
    summary = {
        "slo": {"p95_ms": P95_LIMIT_MS, "fail_share": FAIL_LIMIT},
        "capacity": capacity(total),
        "runs": stats.round(3).to_dict(orient="records"),
        "batch": (
            json.loads(batch_path.read_text(encoding="utf-8")) if batch_path.exists() else None
        ),
    }
    (LOAD / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary["capacity"], ensure_ascii=False, indent=2))
    print(total[["scenario", "cores", "users", "rps", "p50_ms", "p95_ms", "p99_ms", "fail_share"]])


if __name__ == "__main__":
    main()
