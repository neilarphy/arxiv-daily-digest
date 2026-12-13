from __future__ import annotations

import gzip
import io
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

import pymupdf
from bs4 import BeautifulSoup

from digest.arxiv import Client
from digest.preprocess import clean_text

MAX_TOKENS = 30_000
MIN_HTML_TOKENS = 2_000
MIN_TOKENS = 500
MAX_HTML_ERRORS = 5
TOKENS_PER_WORD = 1.3
_SPACES = re.compile(r"\s+")
_LATEX_COMMENT = re.compile(r"(?<!\\)%.*")
_LATEX_DROP_ENVS = re.compile(
    r"\\begin\{(figure|table|algorithm|tikzpicture|lstlisting|verbatim)\*?\}.*?"
    r"\\end\{\1\*?\}",
    re.S,
)
_LATEX_REFS = re.compile(
    r"\\(cite[a-z]*|ref|eqref|autoref|cref|Cref|label|url)\*?(\[[^\]]*\])?\{[^}]*\}"
)
_LATEX_INPUT = re.compile(r"\\(input|include)\{([^}]+)\}")
_PDF_REFERENCES = re.compile(r"^\s*(references|bibliography)\s*$", re.I | re.M)


@dataclass(frozen=True)
class FullText:
    source: str
    text: str
    tokens: int
    figures: tuple[tuple[str, str], ...] = ()


def count_tokens(text: str) -> int:
    return round(len(text.split()) * TOKENS_PER_WORD)


def truncate(text: str, limit: int = MAX_TOKENS) -> str:
    words = text.split()
    return " ".join(words[: int(limit / TOKENS_PER_WORD)])


def html_figures(html: bytes, limit: int = 12) -> tuple[tuple[str, str], ...]:
    soup = BeautifulSoup(html, "html.parser")
    figures = []
    for figure in soup.select("figure.ltx_figure"):
        image = figure.find("img")
        source = image.get("src", "") if image else ""
        if not source.lower().endswith((".png", ".jpg", ".jpeg", ".gif")):
            continue
        caption = figure.find("figcaption")
        text = _SPACES.sub(" ", caption.get_text(" ", strip=True)) if caption else ""
        figures.append((urljoin("https://arxiv.org/html/", source), text[:300]))
        if len(figures) == limit:
            break
    return tuple(figures)


def html_text(html: bytes) -> tuple[str, int]:
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("article") or soup.body or soup
    errors = len(article.select(".ltx_ERROR"))
    for selector in (
        ".ltx_bibliography",
        ".ltx_appendix",
        "figure",
        ".ltx_note",
        "nav",
        "header",
        "footer",
        "script",
        "style",
    ):
        for node in article.select(selector):
            node.decompose()
    for math in article.find_all("math"):
        math.replace_with(f" {math.get('alttext', '')} ")
    return _SPACES.sub(" ", article.get_text(" ", strip=True)).strip(), errors


def _tex_sources(blob: bytes) -> dict[str, str]:
    data = gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            return {
                member.name: tar.extractfile(member).read().decode("utf-8", "ignore")
                for member in tar.getmembers()
                if member.isfile() and member.name.endswith(".tex")
            }
    except tarfile.TarError:
        text = data.decode("utf-8", "ignore")
        return {"main.tex": text} if "\\documentclass" in text[:20000] else {}


def latex_text(blob: bytes) -> str:
    sources = _tex_sources(blob)
    mains = [name for name, text in sources.items() if "\\documentclass" in text]
    if not mains:
        return ""
    main = max(mains, key=lambda name: len(sources[name]))
    by_stem = {Path(name).with_suffix("").as_posix(): text for name, text in sources.items()}

    def inline(match: re.Match) -> str:
        return by_stem.get(Path(match.group(2)).with_suffix("").as_posix(), "")

    text = _LATEX_COMMENT.sub("", sources[main])
    text = _LATEX_INPUT.sub(lambda m: _LATEX_COMMENT.sub("", inline(m)), text)
    if "\\begin{document}" in text:
        text = text.split("\\begin{document}", 1)[1]
    for stop in ("\\end{document}", "\\bibliography{", "\\begin{thebibliography}", "\\appendix"):
        text = text.split(stop, 1)[0]
    text = _LATEX_DROP_ENVS.sub(" ", text)
    text = _LATEX_REFS.sub(" ", text)
    return clean_text(text)


def pdf_text(blob: bytes) -> str:
    with pymupdf.open(stream=blob, filetype="pdf") as doc:
        text = "\n".join(page.get_text() for page in doc)
    matches = [m for m in _PDF_REFERENCES.finditer(text) if m.start() > len(text) * 0.4]
    if matches:
        text = text[: matches[-1].start()]
    return _SPACES.sub(" ", text).strip()


def cached(client: Client, url: str, path: Path) -> tuple[int, bytes]:
    status_path = path.with_suffix(path.suffix + ".status")
    if status_path.exists():
        status = int(status_path.read_text())
        return status, path.read_bytes() if path.exists() else b""
    path.parent.mkdir(parents=True, exist_ok=True)
    response = client.get(url)
    status_path.write_text(str(response.status_code))
    if response.status_code == 200:
        path.write_bytes(response.content)
        return 200, response.content
    return response.status_code, b""


def fetch_fulltext(client: Client, paper_id: str, cache: Path) -> FullText | None:
    status, html = cached(client, f"https://arxiv.org/html/{paper_id}", cache / f"{paper_id}.html")
    if status == 200 and b"ltx_document" in html:
        text, errors = html_text(html)
        if errors <= MAX_HTML_ERRORS and count_tokens(text) >= MIN_HTML_TOKENS:
            tokens = min(count_tokens(text), MAX_TOKENS)
            return FullText("html", truncate(text), tokens, html_figures(html))
    status, source = cached(
        client, f"https://arxiv.org/e-print/{paper_id}", cache / f"{paper_id}.src"
    )
    if status == 200:
        text = latex_text(source)
        if count_tokens(text) >= MIN_TOKENS:
            return FullText("latex", truncate(text), min(count_tokens(text), MAX_TOKENS))
    status, pdf = cached(client, f"https://arxiv.org/pdf/{paper_id}", cache / f"{paper_id}.pdf")
    if status == 200:
        try:
            text = pdf_text(pdf)
        except (pymupdf.FileDataError, RuntimeError):
            return None
        if count_tokens(text) >= MIN_TOKENS:
            return FullText("pdf", truncate(text), min(count_tokens(text), MAX_TOKENS))
    return None
