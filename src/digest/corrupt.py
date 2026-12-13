from __future__ import annotations

import re

import numpy as np

NUMBER = re.compile(r"(?<![\w.-])(\d+(?:[.,]\d+)?)(?![\w])")
NAME = re.compile(r"\b(?=[A-Za-z0-9-]*[A-Z][A-Za-z0-9-]*[A-Z0-9])[A-Z][A-Za-z0-9-]{1,}\b")
YEARS = range(1900, 2100)


def numbers(text: str) -> list[re.Match]:
    out = []
    for match in NUMBER.finditer(text):
        raw = match.group(1)
        if raw.isdigit() and int(raw) in YEARS:
            continue
        out.append(match)
    return out


def shifted(raw: str) -> str:
    separator = "," if "," in raw else "."
    value = float(raw.replace(",", "."))
    decimals = len(raw.split(separator)[1]) if separator in raw else 0
    if 0 < value <= 1 and decimals:
        new = value * 0.6 if value > 0.3 else min(value + 0.25, 0.99)
    elif value <= 100:
        new = value - 17 if value > 30 else value + 23
    else:
        new = value * 1.8
    text = f"{new:.{decimals}f}"
    return text.replace(".", separator) if decimals else text


def corrupt_number(text: str, rng: np.random.Generator) -> str | None:
    found = numbers(text)
    if not found:
        return None
    match = found[int(rng.integers(len(found)))]
    return text[: match.start(1)] + shifted(match.group(1)) + text[match.end(1) :]


def names(text: str) -> list[str]:
    return sorted({m.group(0) for m in NAME.finditer(text) if not m.group(0).isdigit()})


def corrupt_name(text: str, pool: list[str], source: str, rng: np.random.Generator) -> str | None:
    own = [n for n in names(text) if len(n) > 2]
    lowered = source.lower()
    candidates = [n for n in pool if n not in own and n.lower() not in lowered]
    if not own or not candidates:
        return None
    target = own[int(rng.integers(len(own)))]
    replacement = candidates[int(rng.integers(len(candidates)))]
    return re.sub(rf"\b{re.escape(target)}\b", replacement, text)
