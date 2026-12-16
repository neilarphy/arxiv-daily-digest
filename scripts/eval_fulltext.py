import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from digest.arxiv import Client
from digest.config import get_settings
from digest.fulltext import (
    MAX_HTML_ERRORS,
    MAX_TOKENS,
    MIN_HTML_TOKENS,
    cached,
    count_tokens,
    fetch_fulltext,
    html_text,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "summaries" / "fulltext_eval.json"


def html_verdict(client: Client, paper_id: str, cache: Path) -> str:
    status, html = cached(client, f"https://arxiv.org/html/{paper_id}", cache / f"{paper_id}.html")
    if status != 200 or b"ltx_document" not in html:
        return "no_html"
    text, errors = html_text(html)
    if errors > MAX_HTML_ERRORS:
        return "latexml_errors"
    if count_tokens(text) < MIN_HTML_TOKENS:
        return "too_short"
    return "ok"


def percentile(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 1) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Этап 3: метрики извлечения полного текста")
    parser.add_argument("--sample", type=Path, default=ROOT / "data/processed/fulltext_sample.csv")
    args = parser.parse_args()
    ids = pd.read_csv(args.sample, dtype={"id": str})["id"].tolist()
    client, cache = Client(), ROOT / get_settings().fulltext_cache
    rows = []
    for n, paper_id in enumerate(ids, 1):
        html = html_verdict(client, paper_id, cache)
        started = time.perf_counter()
        result = fetch_fulltext(client, paper_id, cache)
        rows.append(
            {
                "id": paper_id,
                "html": html,
                "source": result.source if result else "none",
                "tokens": result.tokens if result else 0,
                "figures": len(result.figures) if result else 0,
                "seconds": round(time.perf_counter() - started, 3),
            }
        )
        if n % 10 == 0:
            print(f"{n}/{len(ids)}")
    frame = pd.DataFrame(rows)
    found = frame[frame["source"] != "none"]
    share = {k: round(v / len(frame), 3) for k, v in Counter(frame["source"]).items()}
    report = {
        "papers": len(frame),
        "extracted_share": round(len(found) / len(frame), 3),
        "source_share": share,
        "html_verdicts": dict(Counter(frame["html"])),
        "tokens_median": percentile(found["tokens"].tolist(), 50),
        "tokens_p90": percentile(found["tokens"].tolist(), 90),
        "truncated_share": round(float((found["tokens"] >= MAX_TOKENS).mean()), 3),
        "html_with_figures_share": round(
            float((found.loc[found["source"] == "html", "figures"] > 0).mean()), 3
        ),
        "parse_seconds_median": round(float(frame["seconds"].median()), 3),
        "parse_seconds_p90": round(float(frame["seconds"].quantile(0.9)), 3),
        "rows": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
