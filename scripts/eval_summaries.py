import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from digest.arxiv import Client
from digest.config import get_settings, make_embedder, make_llm
from digest.fulltext import fetch_fulltext
from digest.llm import Call
from digest.prompts import PROMPT_VERSION
from digest.summarize import chunks, fragments_for, summarize

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "summaries"
EVAL = REPORTS / "eval"


class Replay:
    def __init__(self, llm, claims: list[dict]):
        self.llm, self.claims, self.model = llm, claims, llm.model

    def complete_json(self, stage: str, system: str, user: str) -> tuple[dict, Call]:
        if stage == "extract":
            call = Call(stage, self.model, PROMPT_VERSION, 0, 0, 0.0, 0.0, 0.0, True, "replayed")
            return {"claims": self.claims}, call
        return self.llm.complete_json(stage, system, user)


def stored(directory: Path) -> dict[str, dict]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    }


def papers(sample: Path, size: int, seed: int, exclude: set[str] = frozenset()) -> pd.DataFrame:
    ids = pd.read_csv(sample, dtype={"id": str})["id"]
    ids = ids[~ids.isin(exclude)]
    chosen = ids.sample(n=min(size, len(ids)), random_state=seed)
    meta = pd.read_parquet(
        ROOT / "data/raw/arxiv_meta.parquet", columns=["id", "title", "abstract"]
    )
    return meta[meta["id"].isin(set(chosen))].drop_duplicates("id").reset_index(drop=True)


def run(frame: pd.DataFrame, out: Path, replay: dict[str, dict]) -> None:
    settings = get_settings()
    llm, embedder = make_llm(settings), make_embedder(settings)
    client, cache = Client(), ROOT / settings.fulltext_cache
    out.mkdir(parents=True, exist_ok=True)
    for n, row in enumerate(frame.itertuples(), 1):
        path = out / f"{row.id}.json"
        if path.exists():
            continue
        fulltext = fetch_fulltext(client, row.id, cache)
        own = replay.get(row.id, {}).get("claims")
        model = Replay(llm, own) if own else llm
        paper = {"title": row.title, "abstract": row.abstract}
        result = summarize(paper, fulltext, model, embedder)
        fragments = {}
        if fulltext and result.claims:
            found = fragments_for(result.claims, chunks(fulltext.text), embedder)
            fragments = {str(k): v for k, v in found.items()}
        record = {
            "id": row.id,
            "title": row.title,
            "abstract": row.abstract,
            "model": llm.model,
            "prompt_version": PROMPT_VERSION,
            "status": result.status,
            "reason": result.reason,
            "source": result.source,
            "tokens_fulltext": fulltext.tokens if fulltext else 0,
            "sections": result.sections,
            "figure_url": result.figure_url,
            "figure_caption": result.figure_caption,
            "claims": result.claims,
            "verdicts": {str(k): v for k, v in result.verdicts.items()},
            "fragments": fragments,
            "calls": [asdict(c) for c in result.calls],
            "caps": result.caps,
            "cost_usd": result.cost_usd,
            "seconds": result.seconds,
        }
        path.write_text(
            json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        print(
            f"[{n}/{len(frame)}] {row.id}: {result.status} {result.reason} {result.caps:.0f} Caps"
        )


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "p90": 0.0}
    return {
        "median": round(float(np.median(values)), 1),
        "p90": round(float(np.percentile(values, 90)), 1),
    }


def aggregate(records: list[dict], rub_per_caps: float) -> dict:
    judged = [r for r in records if r["verdicts"]]
    verdicts = [v for r in judged for v in r["verdicts"].values()]
    mains = [
        r["verdicts"].get(str(c["id"]))
        for r in judged
        for c in r["claims"]
        if c.get("main") and str(c["id"]) in r["verdicts"]
    ]
    calls = [c for r in records for c in r["calls"]]
    stages = {}
    for stage in sorted({c["stage"] for c in calls}):
        own = [c for c in calls if c["stage"] == stage]
        stages[stage] = {
            "calls": len(own),
            "input_tokens_mean": round(float(np.mean([c["input_tokens"] for c in own]))),
            "output_tokens_mean": round(float(np.mean([c["output_tokens"] for c in own]))),
            "seconds": quantiles([c["seconds"] for c in own]),
            "errors": sum(not c["ok"] for c in own),
        }
    ok = [r for r in records if r["status"] == "ok"]
    summary_words = [len(" ".join(r["sections"].values()).split()) for r in ok]
    abstract_words = [len(r["abstract"].split()) for r in records]
    caps = [r["caps"] for r in records if r["calls"]]
    regenerated = [sum(c["stage"] == "summary_ru" for c in r["calls"]) > 1 for r in records]
    return {
        "papers": len(records),
        "model": records[0]["model"] if records else "",
        "prompt_version": records[0]["prompt_version"] if records else "",
        "ok_share": round(len(ok) / len(records), 3) if records else 0.0,
        "fallback_reasons": dict(
            Counter(r["reason"].split(":")[0] for r in records if r["reason"])
        ),
        "sources": dict(Counter(r["source"] or "none" for r in records)),
        "claims_per_paper": round(float(np.mean([len(r["claims"]) for r in judged])), 1)
        if judged
        else 0.0,
        "supported_claims_share": round(float(np.mean(verdicts)), 3) if verdicts else 0.0,
        "main_claim_supported_share": round(float(np.mean(mains)), 3) if mains else 0.0,
        "regenerated_share": round(float(np.mean(regenerated)), 3) if records else 0.0,
        "with_figure_share": round(float(np.mean([bool(r["figure_url"]) for r in ok])), 3)
        if ok
        else 0.0,
        "caps_per_paper": quantiles(caps),
        "rub_per_paper": {k: round(v * rub_per_caps, 2) for k, v in quantiles(caps).items()},
        "usd_per_paper": quantiles([r["cost_usd"] * 1000 for r in records if r["calls"]]),
        "seconds_per_paper": quantiles([r["seconds"] for r in records if r["calls"]]),
        "stages": stages,
        "summary_words": quantiles(summary_words),
        "abstract_words": quantiles(abstract_words),
    }


def samples(records: list[dict], seed: int) -> None:
    rng = np.random.default_rng(seed)
    ok = [r for r in records if r["status"] == "ok"]
    audit = [ok[i] for i in sorted(rng.choice(len(ok), size=min(20, len(ok)), replace=False))]
    pd.DataFrame(
        {
            "id": r["id"],
            "title": r["title"],
            "sections": json.dumps(r["sections"], ensure_ascii=False),
            "figure": r["figure_url"],
            "caption": r["figure_caption"],
            "claims": json.dumps([c["text"] for c in r["claims"]], ensure_ascii=False),
        }
        for r in audit
    ).to_csv(REPORTS / "audit_sample.csv", index=False, lineterminator="\n")
    judged = [r for r in records if r["verdicts"] and r["fragments"]]
    picked = [judged[i] for i in sorted(rng.choice(len(judged), min(10, len(judged)), False))]
    rows = []
    for record in picked:
        accepted = [c for c in record["claims"] if record["verdicts"].get(str(c["id"]))]
        rejected = [c for c in record["claims"] if not record["verdicts"].get(str(c["id"]))]
        chosen = [rng.choice(group) for group in (accepted, rejected) if group]
        if len(chosen) < 2:
            rest = [c for c in record["claims"] if c not in chosen]
            chosen += list(rng.choice(rest, size=min(2 - len(chosen), len(rest)), replace=False))
        for claim in chosen:
            rows.append(
                {
                    "id": f"{record['id']}#{claim['id']}",
                    "title": record["title"],
                    "claim": claim["text"],
                    "fragments": json.dumps(
                        record["fragments"][str(claim["id"])], ensure_ascii=False
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(REPORTS / "claims_sample.csv", index=False, lineterminator="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Этап 4: пересказы на выборке EDA")
    parser.add_argument("--sample", type=Path, default=ROOT / "data/processed/fulltext_sample.csv")
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--out", type=Path, default=EVAL)
    parser.add_argument("--report", default="summaries_eval.json")
    parser.add_argument("--claims-from", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--samples", action="store_true")
    args = parser.parse_args()
    exclude = {path.stem for directory in args.exclude for path in directory.glob("*.json")}
    frame = papers(args.sample, args.size, args.seed, exclude)
    if not args.report_only:
        run(frame, args.out, stored(args.claims_from) if args.claims_from else {})
    records = [
        json.loads((args.out / f"{pid}.json").read_text(encoding="utf-8"))
        for pid in frame["id"]
        if (args.out / f"{pid}.json").exists()
    ]
    report = aggregate(records, get_settings().rub_per_caps)
    (REPORTS / args.report).write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    if args.samples:
        samples(records, args.seed)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
