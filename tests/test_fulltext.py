import gzip
import io
import tarfile

from digest import fulltext
from digest.fulltext import count_tokens, html_text, latex_text, truncate

BODY = " ".join(["word"] * 2000)
HTML = f"""<html><body><article class="ltx_document">
<h1>Title</h1><p>{BODY}</p>
<p>Energy <math alttext="E=mc^2"><mi>E</mi></math> holds.</p>
<span class="ltx_ERROR">\\badcommand</span>
<section class="ltx_appendix"><p>APPENDIX TEXT</p></section>
<section class="ltx_bibliography"><p>REFERENCE LIST</p></section>
</article></body></html>""".encode()


def tar_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(buffer.getvalue())


def test_html_drops_appendix_and_references_and_keeps_math():
    text, errors = html_text(HTML)
    assert errors == 1
    assert "APPENDIX" not in text and "REFERENCE" not in text
    assert "E=mc^2" in text


def test_latex_inlines_inputs_and_cuts_bibliography():
    main = (
        "\\documentclass{article}\\begin{document}Intro text \\cite{x}. % comment\n"
        "\\input{sections/method}\\begin{figure}FIG\\end{figure}"
        "\\bibliography{refs}\\end{document}"
    )
    blob = tar_bytes({"main.tex": main, "sections/method.tex": "Method \\textbf{bold} text."})
    text = latex_text(blob)
    assert "Intro text" in text and "Method bold text" in text
    assert "comment" not in text and "FIG" not in text and "cite" not in text


def test_truncate_and_count_tokens():
    assert count_tokens("a b c d e f g h i j") == 13
    assert len(truncate(" ".join(["w"] * 100), limit=13).split()) == 10


def test_cascade_falls_back_from_broken_html_to_latex(tmp_path, monkeypatch):
    broken = HTML.replace(b"</article>", b'<span class="ltx_ERROR">x</span>' * 6 + b"</article>")
    source = tar_bytes(
        {"main.tex": "\\documentclass{a}\\begin{document}" + BODY + "\\end{document}"}
    )
    responses = {"html": (200, broken), "e-print": (200, source), "pdf": (404, b"")}

    def fake_cached(client, url, path):
        return next(v for k, v in responses.items() if f"/{k}/" in url)

    monkeypatch.setattr(fulltext, "cached", fake_cached)
    result = fulltext.fetch_fulltext(None, "2612.00001", tmp_path)
    assert result.source == "latex" and result.tokens == count_tokens(BODY)
    responses["e-print"] = (404, b"")
    assert fulltext.fetch_fulltext(None, "2612.00001", tmp_path) is None
