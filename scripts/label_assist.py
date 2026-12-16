import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from digest.arxiv import Client
from digest.config import get_settings, make_llm
from digest.fulltext import cached, html_figures
from digest.llm import LLMError

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold"
OUT = ROOT / "data" / "raw" / "label_assist.json"
FIELDS = ("title_ru", "task", "method", "result")
SYSTEM = """Ты помогаешь исследователю быстро понять, о чем статья arXiv,
по ее заголовку и аннотации.
Верни JSON {"title_ru": "...", "task": "...", "method": "...", "result": "..."} на русском:
- title_ru – перевод заголовка, коротко и по смыслу;
- task – какую задачу решают, одно предложение до 25 слов;
- method – что предлагают, одно предложение до 25 слов;
- result – главный результат с числами, если они есть в аннотации, одно предложение до 25 слов.
Пиши только то, что есть в аннотации, ничего не додумывай. Названия методов, моделей и датасетов
и числа оставляй как в оригинале. Если чего-то в аннотации нет, верни пустую строку."""


def load() -> dict[str, dict]:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def save(data: dict[str, dict]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    tmp.replace(OUT)


def papers() -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype={"id": str}) for p in sorted(GOLD.rglob("*sample.csv"))]
    return pd.concat(frames).drop_duplicates("id")[["id", "title", "abstract"]]


def brief(llm, title: str, abstract: str) -> tuple[dict, float]:
    data, call = llm.complete_json("label_brief", SYSTEM, f"Title: {title}\n\nAbstract: {abstract}")
    return {f: str(data.get(f, "")).strip() for f in FIELDS}, call.caps


def run_briefs(data: dict, frame: pd.DataFrame, workers: int) -> None:
    llm = make_llm(get_settings())
    todo = frame[[not data.get(i, {}).get("task") for i in frame["id"]]]
    lock, caps, done = threading.Lock(), 0.0, 0
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(brief, llm, r.title, r.abstract): r.id for r in todo.itertuples()}
        for job in as_completed(jobs):
            pid = jobs[job]
            try:
                fields, spent = job.result()
            except LLMError as exc:
                print(f"{pid}: {exc}")
                continue
            with lock:
                data.setdefault(pid, {}).update(fields)
                caps += spent
                done += 1
                if done % 20 == 0 or done == len(todo):
                    save(data)
                    print(f"пересказы {done}/{len(todo)}, {caps:.0f} Caps")
    save(data)


def run_figures(data: dict, frame: pd.DataFrame) -> None:
    client, cache = Client(), ROOT / get_settings().fulltext_cache
    todo = [pid for pid in frame["id"] if "figure" not in data.get(pid, {})]
    for n, pid in enumerate(todo, 1):
        status, html = cached(client, f"https://arxiv.org/html/{pid}", cache / f"{pid}.html")
        figures = html_figures(html, limit=1) if status == 200 and b"ltx_document" in html else ()
        url, caption = figures[0] if figures else ("", "")
        data.setdefault(pid, {}).update(figure=url, caption=caption)
        if n % 10 == 0 or n == len(todo):
            save(data)
            print(f"рисунки {n}/{len(todo)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Русские пересказы и рисунки для разметки")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    data, frame = load(), papers()
    print(f"статей в выборках: {len(frame)}")
    run_briefs(data, frame, args.workers)
    if not args.skip_figures:
        run_figures(data, frame)


if __name__ == "__main__":
    main()
