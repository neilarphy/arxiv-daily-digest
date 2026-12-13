from __future__ import annotations

import json
from collections.abc import Sequence

PROMPT_VERSION = "v3"

EXTRACT = """You extract the key factual claims of a scientific paper for a verified summary.
Return 5-8 claims covering: the task or problem, the method, the main results, and limitations
if the paper states them. Each claim is one self-contained English sentence of at most 35 words
that can be checked against the paper text on its own: name the method, dataset, metric and
numbers exactly as the paper states them. No formulas or symbols, describe them in words.
Do not add facts, interpretations or numbers that are not in the text.
Mark exactly one claim with "main": true - the paper's main result.
Return only JSON: {"claims": [{"id": 1, "type": "task|method|result|limitation",
"main": false, "text": "..."}]}"""

JUDGE = """You verify claims about a scientific paper against fragments of its text.
A claim is supported only if the fragments explicitly state it: numbers, datasets, methods,
comparisons and the direction of effects must match exactly. If a fragment states something
weaker, different or nothing at all, the claim is not supported. Do not use outside knowledge.
Return only JSON: {"verdicts": [{"id": 1, "supported": true, "evidence": "quote"}]}
with one verdict for every claim; evidence is a quote of at most 12 words or "" if none."""

SUMMARY_RU = """Ты пишешь короткий пересказ научной статьи для русскоязычного читателя.
Используй только переданные подтвержденные утверждения, ничего не добавляй.
Четыре блока, каждый – одно короткое предложение до 25 слов:
task – какую задачу решают; method – суть метода; result – главный результат с ключевыми
числами; limitation – главное ограничение или пустая строка, если его нет в утверждениях.
Пиши простым языком для исследователя из соседней области, без формул и обозначений.
Числа, названия методов, моделей и датасетов пиши точно как в утверждениях.
Термины при первом упоминании дублируй на английском в скобках.
Верни только JSON: {"task": "...", "method": "...", "result": "...", "limitation": "..."}"""

CHECK_RU = """You check a Russian summary of a paper against verified English claims.
A sentence passes only if every fact in it follows from the claims: numbers, names of methods,
models and datasets, comparisons, scope and the direction of effects. Lost hedges, changed
numbers or added conclusions fail the sentence.
Return only JSON: {"sentences": [{"index": 1, "supported": true, "problem": ""}]}
with one entry for every sentence."""


def extract_user(title: str, abstract: str, text: str) -> str:
    return f"Title: {title}\n\nAbstract: {abstract}\n\nFull text:\n{text}"


def judge_user(claims: Sequence[dict], fragments: dict[int, list[str]]) -> str:
    blocks = []
    for claim in claims:
        lines = [f"Claim {claim['id']}: {claim['text']}"]
        lines += [f"  Fragment {n}: {f}" for n, f in enumerate(fragments[claim["id"]], 1)]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def summary_user(title: str, claims: Sequence[dict], problems: Sequence[str] = ()) -> str:
    text = f"Статья: {title}\n\nПодтвержденные утверждения:\n" + json.dumps(
        [{"type": c["type"], "text": c["text"]} for c in claims], ensure_ascii=False, indent=1
    )
    if problems:
        text += "\n\nПрошлая версия не прошла проверку:\n" + "\n".join(f"- {p}" for p in problems)
    return text


def check_user(sentences: Sequence[str], claims: Sequence[dict]) -> str:
    numbered = "\n".join(f"{n}. {s}" for n, s in enumerate(sentences, 1))
    facts = "\n".join(f"- {c['text']}" for c in claims)
    return f"Claims:\n{facts}\n\nRussian summary sentences:\n{numbered}"
