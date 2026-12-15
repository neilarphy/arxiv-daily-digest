import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from digest import prompts
from digest.arxiv import Client
from digest.config import get_settings, make_embedder, make_llm
from digest.corrupt import corrupt_name, corrupt_number, names
from digest.fulltext import fetch_fulltext
from digest.llm import LLMError
from digest.summarize import SECTIONS, chunks, fragments_for, judge_verdicts

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "summaries"
OUT = REPORTS / "judge_eval.json"


def records() -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((REPORTS / "eval").glob("*.json"))
    ]


def corrupted_claims(record: dict, pool: list[str], text: str, rng, per_kind: int) -> list[dict]:
    accepted = [c for c in record["claims"] if record["verdicts"].get(str(c["id"]))]
    out = []
    for kind in ("number", "name"):
        made = 0
        for claim in rng.permutation(accepted):
            if made == per_kind:
                break
            if kind == "number":
                changed = corrupt_number(claim["text"], rng)
            else:
                changed = corrupt_name(claim["text"], pool, text, rng)
            if changed and changed != claim["text"]:
                out.append({"kind": kind, "original": claim["text"], "text": changed})
                made += 1
    return out


def run_judge(llm, embedder, items: list[dict], text: str) -> tuple[list[bool], float]:
    claims = [{"id": n, "text": item["text"]} for n, item in enumerate(items, 1)]
    fragments = fragments_for(claims, chunks(text), embedder)
    user = prompts.judge_user(claims, fragments)
    data, call = llm.complete_json("judge", prompts.JUDGE, user)
    verdicts = judge_verdicts(data, claims)
    return [verdicts[c["id"]] for c in claims], call.caps


def run_check(llm, record: dict, rng) -> dict | None:
    sections = record["sections"]
    keys = [k for k in SECTIONS if sections.get(k)]
    sentences = [sections[k] for k in keys]
    target = keys.index("result") if "result" in keys else 0
    changed = corrupt_number(sentences[target], rng)
    kind = "number"
    if not changed:
        pool = sorted({n for r in records() for c in r["claims"] for n in names(c["text"])})
        changed = corrupt_name(sentences[target], pool, " ".join(sentences), rng)
        kind = "name"
    if not changed or changed == sentences[target]:
        return None
    sentences = sentences.copy()
    sentences[target] = changed
    supported = [c for c in record["claims"] if record["verdicts"].get(str(c["id"]))]
    data, call = llm.complete_json(
        "check_ru", prompts.CHECK_RU, prompts.check_user(sentences, supported)
    )
    flagged = {
        int(item.get("index", 0))
        for item in data.get("sentences") or []
        if item.get("supported") is not True
    }
    return {
        "id": record["id"],
        "kind": kind,
        "sentence": changed,
        "detected": target + 1 in flagged,
        "false_alarms": len(flagged - {target + 1}),
        "caps": call.caps,
    }


def originals(all_records: list[dict], annotator: str) -> dict:
    labels_path = REPORTS / f"claims_{annotator}.csv"
    if not labels_path.exists():
        return {"labeled": 0}
    labels = pd.read_csv(labels_path, dtype={"id": str})
    labels = labels[labels["label"].isin([0, 1])]
    verdict = {
        f"{r['id']}#{c['id']}": bool(r["verdicts"].get(str(c["id"])))
        for r in all_records
        for c in r["claims"]
    }
    labels["judge"] = labels["id"].map(verdict)
    labels = labels.dropna(subset=["judge"])
    accepted = labels[labels["judge"]]
    rejected = labels[~labels["judge"].astype(bool)]
    return {
        "labeled": int(len(labels)),
        "accepted_by_judge": int(len(accepted)),
        "error_rate_among_accepted": float((accepted["label"] == 0).mean())
        if len(accepted)
        else None,
        "true_claims_rejected": int((rejected["label"] == 1).sum()),
        "agreement": float(((labels["label"] == 1) == labels["judge"].astype(bool)).mean())
        if len(labels)
        else None,
    }


def recall(items: list[dict]) -> float | None:
    return round(float(np.mean([i["detected"] for i in items])), 3) if items else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Этап 5: валидация судьи и второй проверки")
    parser.add_argument("--papers", type=int, default=10)
    parser.add_argument("--per-kind", type=int, default=2)
    parser.add_argument("--summaries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--annotator", default="author")
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    all_records = records()
    if args.labels_only and out.exists():
        report = json.loads(out.read_text(encoding="utf-8"))
        report["originals"] = originals(all_records, args.annotator)
        out.write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
        print(json.dumps(report["originals"], ensure_ascii=False))
        return
    settings = get_settings()
    llm, embedder = make_llm(settings), make_embedder(settings)
    client, cache = Client(), ROOT / settings.fulltext_cache
    rng = np.random.default_rng(args.seed)
    judged = [r for r in all_records if r["verdicts"] and any(r["verdicts"].values())]
    picked = [
        judged[i] for i in sorted(rng.choice(len(judged), min(args.papers, len(judged)), False))
    ]
    judge_items, caps = [], 0.0
    for record in picked:
        pool = sorted(
            {
                n
                for r in all_records
                if r["id"] != record["id"]
                for c in r["claims"]
                for n in names(c["text"])
            }
        )
        fulltext = fetch_fulltext(client, record["id"], cache)
        if fulltext is None:
            continue
        items = corrupted_claims(record, pool, fulltext.text, rng, args.per_kind)
        if not items:
            continue
        try:
            verdicts, spent = run_judge(llm, embedder, items, fulltext.text)
        except LLMError as exc:
            print(f"{record['id']}: {exc}")
            continue
        caps += spent
        for item, supported in zip(items, verdicts, strict=True):
            judge_items.append({"id": record["id"], **item, "detected": not supported})
        print(f"{record['id']}: испорчено {len(items)}, поймано {sum(not v for v in verdicts)}")
    ok = [r for r in all_records if r["status"] == "ok"]
    chosen = [ok[i] for i in sorted(rng.choice(len(ok), min(args.summaries, len(ok)), False))]
    check_items = []
    for record in chosen:
        try:
            item = run_check(llm, record, rng)
        except LLMError as exc:
            print(f"{record['id']}: {exc}")
            continue
        if item:
            caps += item["caps"]
            check_items.append(item)
    by_kind = {
        kind: recall([i for i in judge_items if i["kind"] == kind]) for kind in ("number", "name")
    }
    report = {
        "model": llm.model,
        "prompt_version": prompts.PROMPT_VERSION,
        "judge": {
            "papers": len({i["id"] for i in judge_items}),
            "corrupted": len(judge_items),
            "detected": int(sum(i["detected"] for i in judge_items)),
            "recall": recall(judge_items),
            "recall_by_kind": by_kind,
            "items": judge_items,
        },
        "check_ru": {
            "summaries": len(check_items),
            "detected": int(sum(i["detected"] for i in check_items)),
            "recall": recall(check_items),
            "false_alarms": int(sum(i["false_alarms"] for i in check_items)),
        },
        "originals": originals(all_records, args.annotator),
        "caps": round(caps, 1),
        "items": {"judge": judge_items, "check_ru": check_items},
    }
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
