import pytest
from fakes import BagOfWords

from digest.fulltext import FullText
from digest.llm import Call, LLMCallError, parse_json
from digest.summarize import chunks, fragments_for, summarize

PAPER = {"title": "Graph retrieval", "abstract": "We study graph retrieval."}
TEXT = FullText(
    "html",
    " ".join(["graph retrieval robot vision recommend"] * 200),
    1300,
    (("https://x/robot.png", "Figure 1: robot vision"), ("https://x/graph.png", "Figure 2: graph")),
)


def claims(n=6):
    items = []
    for i in range(1, n + 1):
        kind = "result" if i == 1 else "method"
        items.append({"id": i, "type": kind, "main": i == 1, "text": f"graph {i}"})
    return {"claims": items}


class FakeLLM:
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.stages = []

    def complete_json(self, stage, system, user):
        self.stages.append(stage)
        reply = self.replies.pop(0)
        call = Call(stage, self.model, "v", 10, 5, 1.0, 0.001, 0.1, not isinstance(reply, str))
        if isinstance(reply, str):
            raise LLMCallError(reply, call)
        return reply, call


def verdicts(unsupported=(), n=6):
    return {"verdicts": [{"id": i, "supported": i not in unsupported} for i in range(1, n + 1)]}


def check(failed=(), n=3):
    return {"sentences": [{"index": i, "supported": i not in failed} for i in range(1, n + 1)]}


RU = {"task": "Задача.", "method": "Метод.", "result": "Рост на 5%.", "limitation": ""}


def test_all_supported_gives_summary():
    llm = FakeLLM([claims(), verdicts(), RU, check()])
    result = summarize(PAPER, TEXT, llm, BagOfWords())
    assert result.status == "ok" and result.text == "Задача. Метод. Рост на 5%."
    assert result.sections["result"] == "Рост на 5%." and result.sections["limitation"] == ""
    assert result.figure_url == "https://x/graph.png"
    assert llm.stages == ["extract", "judge", "summary_ru", "check_ru"]
    assert result.input_tokens == 40 and result.caps == 4.0


def test_no_fulltext_falls_back_without_calls():
    llm = FakeLLM([])
    result = summarize(PAPER, None, llm, BagOfWords())
    assert (result.status, result.reason, llm.stages) == ("fallback", "no_fulltext", [])


def test_main_claim_unsupported_falls_back():
    result = summarize(PAPER, TEXT, FakeLLM([claims(), verdicts([1])]), BagOfWords())
    assert (result.status, result.reason) == ("fallback", "main_unsupported")


def test_more_than_third_unsupported_falls_back():
    result = summarize(PAPER, TEXT, FakeLLM([claims(), verdicts([2, 3, 4])]), BagOfWords())
    assert result.reason == "too_many_unsupported"
    ok = summarize(PAPER, TEXT, FakeLLM([claims(), verdicts([2, 3]), RU, check()]), BagOfWords())
    assert ok.status == "ok"


def test_russian_check_retries_once():
    llm = FakeLLM([claims(), verdicts(), RU, check([2]), RU, check()])
    assert summarize(PAPER, TEXT, llm, BagOfWords()).status == "ok"
    assert llm.stages.count("summary_ru") == 2


def test_russian_check_fails_twice_falls_back():
    llm = FakeLLM([claims(), verdicts(), RU, check([1]), RU, {"sentences": []}])
    result = summarize(PAPER, TEXT, llm, BagOfWords())
    assert result.reason == "ru_check_failed"


def test_llm_error_falls_back_and_keeps_call():
    result = summarize(PAPER, TEXT, FakeLLM(["HTTP 500"]), BagOfWords())
    assert result.status == "fallback" and result.reason.startswith("llm_error")
    assert len(result.calls) == 1 and not result.calls[0].ok


def test_missing_verdict_counts_as_unsupported():
    partial = {"verdicts": [{"id": 1, "supported": True}]}
    result = summarize(PAPER, TEXT, FakeLLM([claims(), partial]), BagOfWords())
    assert result.reason == "too_many_unsupported"


def test_chunks_overlap_and_fragments_pick_closest():
    parts = chunks(" ".join(str(i) for i in range(400)), size=150, overlap=30)
    assert parts[0].split()[-30:] == parts[1].split()[:30]
    texts = ["vision robot", "graph graph", "recommend retrieval"]
    picked = fragments_for([{"id": 1, "text": "graph"}], texts, BagOfWords(), k=1)
    assert picked == {1: ["graph graph"]}


@pytest.mark.parametrize(
    ("content", "expected"),
    [('{"a": 1}', {"a": 1}), ('```json\n{"a": 1}\n```', {"a": 1}), ('note {"a": 1} end', {"a": 1})],
)
def test_parse_json_tolerates_wrappers(content, expected):
    assert parse_json(content) == expected


def test_parse_json_repairs_latex_escapes_but_keeps_valid_ones():
    content = '{"a": "bound \\mathcal{U} via \\underline{x}, kept \\\\alpha and \\u00e9"}'
    assert parse_json(content) == {"a": "bound \\mathcal{U} via \\underline{x}, kept \\alpha and é"}
