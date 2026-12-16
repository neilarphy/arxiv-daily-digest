import argparse
import json
import threading
import webbrowser
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold"
ASSIST = ROOT / "data" / "raw" / "label_assist.json"
SUMMARIES = ROOT / "reports" / "summaries"
SETS = {
    "dev": ("Дни подбора 26–27.10", GOLD, "gold_sample.csv", "gold_{a}.csv", "paper"),
    "holdout": (
        "Закрытые дни 09–10.11",
        GOLD,
        "holdout/gold_sample.csv",
        "holdout/gold_{a}.csv",
        "paper",
    ),
    "pool-dev": ("Пулинг, дни подбора", GOLD, "pool_{a}_sample.csv", "pool_{a}.csv", "paper"),
    "pool-holdout": (
        "Пулинг, закрытые дни",
        GOLD,
        "holdout/pool_{a}_sample.csv",
        "holdout/pool_{a}.csv",
        "paper",
    ),
    "claims": ("Утверждения для судьи", SUMMARIES, "claims_sample.csv", "claims_{a}.csv", "claim"),
    "audit": ("Аудит пересказов", SUMMARIES, "audit_sample.csv", "audit_{a}.csv", "audit"),
}


class LabelIn(BaseModel):
    id: str
    label: int | None


def create_app(annotator: str) -> FastAPI:
    app = FastAPI()
    lock = threading.Lock()
    profile_path = GOLD / f"profile_{annotator}.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else {}

    def paths(key: str) -> tuple[str, Path, Path, str]:
        if key not in SETS:
            raise HTTPException(404, "нет такого набора")
        title, base, sample, labels, kind = SETS[key]
        return title, base / sample.format(a=annotator), base / labels.format(a=annotator), kind

    def read_labels(path: Path) -> dict[str, int]:
        if not path.exists():
            return {}
        frame = pd.read_csv(path, dtype={"id": str})
        return dict(zip(frame["id"], frame["label"].astype(int), strict=True))

    def read_sample(path: Path) -> pd.DataFrame:
        return pd.read_csv(path, dtype={"id": str}).fillna("")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/api/sets")
    def sets() -> dict:
        out = []
        for key in SETS:
            title, sample, labels, kind = paths(key)
            if sample.exists():
                ids = set(read_sample(sample)["id"])
                done = sum(1 for i in read_labels(labels) if i in ids)
                out.append(
                    {"key": key, "title": title, "kind": kind, "total": len(ids), "done": done}
                )
        return {
            "annotator": annotator,
            "criterion": profile.get("note", ""),
            "description": profile.get("description", ""),
            "sets": out,
        }

    @app.get("/api/sets/{key}")
    def items(key: str) -> list[dict]:
        _, sample, labels, kind = paths(key)
        if not sample.exists():
            raise HTTPException(404, "файл выборки не найден")
        done = read_labels(labels)
        frame = read_sample(sample)
        assist = {}
        if kind == "paper" and ASSIST.exists():
            assist = json.loads(ASSIST.read_text(encoding="utf-8"))
        return [
            {
                **row,
                "category": row.get("primary_category", ""),
                "label": done.get(row["id"]),
                **assist.get(row["id"], {}),
            }
            for row in frame.to_dict("records")
        ]

    @app.post("/api/sets/{key}/labels")
    def save(key: str, body: LabelIn) -> dict:
        if body.label not in (1, 0, -1, None):
            raise HTTPException(422, "метка 1, 0, -1 или null")
        _, sample, labels, _ = paths(key)
        order = list(read_sample(sample)["id"])
        if body.id not in order:
            raise HTTPException(404, "статьи нет в выборке")
        with lock:
            done = read_labels(labels)
            if body.label is None:
                done.pop(body.id, None)
            else:
                done[body.id] = body.label
            rank = {pid: n for n, pid in enumerate(order)}
            rows = sorted(done.items(), key=lambda kv: rank.get(kv[0], len(rank)))
            frame = pd.DataFrame(rows, columns=["id", "label"]).assign(annotator=annotator)
            tmp = labels.with_suffix(".tmp")
            frame.to_csv(tmp, index=False, lineterminator="\n")
            tmp.replace(labels)
        return {"done": sum(1 for i in done if i in rank), "total": len(order)}

    return app


PAGE = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Веб-разметка gold-набора")
    parser.add_argument("--annotator", default="author")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [f"http://localhost:{args.port}"]).start()
    uvicorn.run(create_app(args.annotator), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
