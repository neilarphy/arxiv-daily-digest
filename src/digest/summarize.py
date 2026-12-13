from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from digest import prompts
from digest.fulltext import FullText
from digest.llm import LLM, Call, LLMCallError, LLMError
from digest.model import Embedder, normalize

CHUNK_WORDS = 150
CHUNK_OVERLAP = 30
FRAGMENTS = 3
CLAIM_TYPES = {"task", "method", "result", "limitation"}
SECTIONS = ("task", "method", "result", "limitation")


@dataclass
class Summary:
    status: str
    reason: str = ""
    text: str = ""
    source: str = ""
    sections: dict[str, str] = field(default_factory=dict)
    figure_url: str = ""
    figure_caption: str = ""
    claims: list[dict] = field(default_factory=list)
    verdicts: dict[int, bool] = field(default_factory=dict)
    calls: list[Call] = field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def caps(self) -> float:
        return sum(c.caps for c in self.calls)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def seconds(self) -> float:
        return sum(c.seconds for c in self.calls)


def chunks(text: str, size: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def fragments_for(
    claims: list[dict], parts: list[str], embedder: Embedder, k: int = FRAGMENTS
) -> dict[int, list[str]]:
    part_vectors = normalize(embedder.embed(parts))
    claim_vectors = normalize(embedder.embed([c["text"] for c in claims]))
    scores = claim_vectors @ part_vectors.T
    return {
        claim["id"]: [parts[i] for i in np.argsort(-row, kind="stable")[:k]]
        for claim, row in zip(claims, scores, strict=True)
    }


def pick_figure(
    figures: tuple[tuple[str, str], ...], claim: str, embedder: Embedder
) -> tuple[str, str]:
    if not figures:
        return "", ""
    captions = [caption or url for url, caption in figures]
    scores = normalize(embedder.embed(captions)) @ normalize(embedder.embed([claim]))[0]
    return figures[int(np.argmax(scores))]


def valid_sections(data: dict) -> dict[str, str]:
    sections = {key: str(data.get(key) or "").strip() for key in SECTIONS}
    if not all(sections[key] for key in ("task", "method", "result")):
        return {}
    return sections


def valid_claims(data: dict) -> list[dict]:
    raw = data.get("claims")
    if not isinstance(raw, list) or not raw:
        raise LLMError("нет утверждений")
    claims = []
    for n, item in enumerate(raw[:10], start=1):
        text = str(item.get("text", "")).strip()
        if text:
            kind = str(item.get("type", "result")).lower()
            claims.append(
                {
                    "id": n,
                    "type": kind if kind in CLAIM_TYPES else "result",
                    "main": bool(item.get("main")),
                    "text": text,
                }
            )
    if not claims:
        raise LLMError("пустые утверждения")
    return claims


def judge_verdicts(data: dict, claims: list[dict]) -> dict[int, bool]:
    verdicts = {c["id"]: False for c in claims}
    for item in data.get("verdicts") or []:
        try:
            claim_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if claim_id in verdicts:
            verdicts[claim_id] = item.get("supported") is True
    return verdicts


def summarize(paper: dict, fulltext: FullText | None, llm: LLM, embedder: Embedder) -> Summary:
    if fulltext is None:
        return Summary("fallback", "no_fulltext")
    result = Summary("fallback", source=fulltext.source)

    def ask(stage: str, system: str, user: str) -> dict:
        try:
            data, call = llm.complete_json(stage, system, user)
        except LLMCallError as exc:
            result.calls.append(exc.call)
            raise
        result.calls.append(call)
        return data

    try:
        claims = valid_claims(
            ask(
                "extract",
                prompts.EXTRACT,
                prompts.extract_user(paper["title"], paper["abstract"], fulltext.text),
            )
        )
        result.claims = claims
        if not any(c["main"] for c in claims):
            result.reason = "no_main_claim"
            return result
        fragments = fragments_for(claims, chunks(fulltext.text), embedder)
        verdicts = judge_verdicts(
            ask("judge", prompts.JUDGE, prompts.judge_user(claims, fragments)), claims
        )
        result.verdicts = verdicts
        supported = [c for c in claims if verdicts[c["id"]]]
        if not any(c["main"] for c in supported):
            result.reason = "main_unsupported"
            return result
        if len(claims) - len(supported) > len(claims) / 3:
            result.reason = "too_many_unsupported"
            return result
        problems: list[str] = []
        for _ in range(2):
            data = ask(
                "summary_ru",
                prompts.SUMMARY_RU,
                prompts.summary_user(paper["title"], supported, problems),
            )
            sections = valid_sections(data)
            if not sections:
                problems = ["нужны непустые task, method и result"]
                continue
            sentences = [sections[key] for key in SECTIONS if sections[key]]
            check = ask("check_ru", prompts.CHECK_RU, prompts.check_user(sentences, supported))
            failed = {
                int(item.get("index", 0)): str(item.get("problem", ""))
                for item in check.get("sentences") or []
                if item.get("supported") is not True
            }
            checked = {int(item.get("index", 0)) for item in check.get("sentences") or []}
            missing = set(range(1, len(sentences) + 1)) - checked
            if not failed and not missing:
                result.status, result.reason, result.text = "ok", "", " ".join(sentences)
                result.sections = sections
                main = next(c["text"] for c in supported if c["main"])
                result.figure_url, result.figure_caption = pick_figure(
                    fulltext.figures, main, embedder
                )
                return result
            problems = [
                f"«{sentences[i - 1]}»: {failed.get(i) or 'не проверено'}"
                for i in sorted(set(failed) | missing)
                if 1 <= i <= len(sentences)
            ]
        result.reason = "ru_check_failed"
        return result
    except (LLMError, KeyError, TypeError, ValueError, AttributeError) as exc:
        result.reason = f"llm_error: {str(exc)[:200]}"
        return result
