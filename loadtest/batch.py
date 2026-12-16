import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from sqlalchemy import text

from digest.config import get_settings
from digest.db import make_engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "load" / "batch.json"
META = ROOT / "data" / "raw" / "arxiv_meta.parquet"

EMBED_PROBE = """
import json, sys, time
import pandas as pd, psutil
cpus, n, meta, batch = json.loads(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
if cpus:
    psutil.Process().cpu_affinity(cpus)
from digest.config import get_settings, make_embedder
from digest.preprocess import prepare
papers = prepare(pd.read_parquet(meta))
texts = papers.loc[papers["batch"] == batch, "text"].tolist()[:n]
embedder = make_embedder(get_settings())
embedder.embed(texts[:16])
start = time.perf_counter()
embedder.embed(texts)
seconds = time.perf_counter() - start
rss = psutil.Process().memory_info().rss / 2**20
print(json.dumps({"papers": len(texts), "seconds": seconds, "rss_mb": rss}))
"""

BUILD_PROBE = """
import json, sys, time
import psutil
cpus, batch = json.loads(sys.argv[1]), sys.argv[2]
if cpus:
    psutil.Process().cpu_affinity(cpus)
from datetime import date
from digest import service
from digest.config import get_settings
from digest.db import make_engine, make_sessions
settings = get_settings()
with make_sessions(make_engine(settings.database_url))() as session:
    data = service.load_batch(session, date.fromisoformat(batch))
    start = time.perf_counter()
    counts = service.build_all(session, data, settings)
print(json.dumps({**counts, "seconds": time.perf_counter() - start}))
"""


def cpus_for(cores: int | None) -> list[int]:
    return [] if cores is None else list(range(0, 2 * cores, 2))


def probe(code: str, *args: str, threads: int | None = None) -> dict:
    env = os.environ | ({"EMBEDDING_THREADS": str(threads)} if threads else {})
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", code, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def reset_digests(batch: str) -> None:
    with make_engine(get_settings().database_url).begin() as conn:
        ids = "select id from digests where batch = :b"
        imps = f"select id from impressions where digest_id in ({ids})"
        conn.execute(text(f"delete from clicks where impression_id in ({imps})"), {"b": batch})
        conn.execute(text(f"delete from reactions where impression_id in ({imps})"), {"b": batch})
        conn.execute(text(f"delete from impressions where digest_id in ({ids})"), {"b": batch})
        conn.execute(text("delete from digests where batch = :b"), {"b": batch})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="2026-09-28")
    parser.add_argument("--papers", type=int, default=300)
    parser.add_argument("--cores", nargs="+", default=["1", "2", "4", "all"])
    args = parser.parse_args()
    report = {
        "batch": args.batch,
        "cpu": psutil.cpu_count(logical=False),
        "logical": psutil.cpu_count(),
        "embed": {},
        "build": {},
    }
    for label in args.cores:
        cores = None if label == "all" else int(label)
        cpus = json.dumps(cpus_for(cores))
        started = time.perf_counter()
        embed = probe(EMBED_PROBE, cpus, str(args.papers), str(META), args.batch, threads=cores)
        embed["per_paper_s"] = embed["seconds"] / embed["papers"]
        report["embed"][label] = embed
        reset_digests(args.batch)
        report["build"][label] = probe(BUILD_PROBE, cpus, args.batch)
        elapsed = round(time.perf_counter() - started)
        print(label, embed, report["build"][label], elapsed, flush=True)
    OUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
