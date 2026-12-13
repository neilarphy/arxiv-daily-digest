import asyncio

import httpx
import pytest
from conftest import make_papers

from digest import service
from digest.api import create_app
from digest.bot import (
    Api,
    ApiError,
    body_text,
    card_keyboard,
    card_text,
    overview_keyboard,
    overview_text,
    reason_text,
)

ITEM = {
    "impression_id": 7,
    "paper_id": "2612.00001",
    "position": 2,
    "slot": "explore",
    "score": 0.8,
    "title": "Ranking <with> & tags",
    "authors": ["A", "B", "C", "D"],
    "abstract": "word " * 400,
    "url": "https://digest.example/r/7",
    "arxiv_url": "https://arxiv.org/abs/2612.00001",
    "reaction": None,
}


def test_card_text_escapes_and_truncates():
    text = card_text(ITEM, 5)
    assert "<b>2/5. Ranking &lt;with&gt; &amp; tags</b>" in text
    assert "A, B, C и др. · широкий отбор" in text
    assert "https://digest.example/r/7" in text
    assert len(text) < 1200


def test_card_text_uses_arxiv_link_for_local_redirect():
    local = ITEM | {"url": "http://localhost:8000/r/7"}
    assert "https://arxiv.org/abs/2612.00001" in card_text(local, 5)


def test_card_keyboard_navigates_and_marks_choice():
    rows = card_keyboard(ITEM | {"reaction": "skip"}, "2026-12-10", 5).inline_keyboard
    assert [b.callback_data for b in rows[0]] == ["v:2026-12-10:1", "noop", "v:2026-12-10:3"]
    assert [b.text for b in rows[1]] == ["★ Сохранить", "✓ Мимо"]
    assert rows[1][0].callback_data == "r:7:save:2026-12-10:2"
    assert rows[2][0].callback_data == "o:2026-12-10"
    first = card_keyboard(ITEM | {"position": 1}, "2026-12-10", 1).inline_keyboard[0]
    assert [b.callback_data for b in first] == ["noop"]


def test_overview_lists_titles_in_one_message():
    digest = {
        "batch": "2026-12-10",
        "papers": 393,
        "items": [ITEM | {"position": 1, "slot": "main"}, ITEM | {"reaction": "save"}],
    }
    text = overview_text(digest)
    assert "Из 393 новых статей под ваши интересы подошли 2" in text
    assert "2. Ranking &lt;with&gt; &amp; tags <i>(широкий отбор)</i> ✓" in text
    keyboard = overview_keyboard(digest).inline_keyboard[0]
    assert [b.callback_data for b in keyboard] == ["v:2026-12-10:1", "v:2026-12-10:2"]


def test_api_client_against_service(settings, embedder, sessions):
    with sessions() as session:
        service.ingest(session, embedder, make_papers())
    app = create_app(settings, embedder, sessions, lambda ids: [])
    api = Api("http://api", transport=httpx.ASGITransport(app=app))

    async def scenario():
        await api.create_user(5, "recommend retrieval", ["retrieval"], [])
        digest = await api.digest(5)
        first = digest["items"][0]["impression_id"]
        await api.react(first, "save")
        again = await api.digest(5, digest["batch"])
        assert again["items"][0]["reaction"] == "save" and again["papers"] == 60
        saved = await api.saved(5)
        await api.set_status(5, "paused")
        await api.delete(5)
        with pytest.raises(ApiError) as missing:
            await api.digest(5)
        return saved, missing.value.status

    saved, status = asyncio.run(scenario())
    assert len(saved) == 1 and status == 404


def test_card_body_shows_summary_or_marked_abstract():
    ok = body_text(ITEM | {"summary": "Кратко <b>", "summary_status": "ok"})
    assert ok.startswith("<i>Пересказ, проверен по тексту статьи:</i>") and "&lt;b&gt;" in ok
    fallback = body_text(ITEM | {"summary": None, "summary_status": "fallback"})
    assert "пересказ не прошел проверку" in fallback
    assert body_text(ITEM).startswith("<i>Аннотация:</i>")


def test_card_body_renders_sections_with_bold_percent():
    sections = {"task": "Задача.", "method": "Метод.", "result": "Рост на 4.5% <x>."}
    body = body_text(ITEM | {"summary_status": "ok", "summary_sections": sections})
    assert "<b>📈 Результат.</b> Рост на <b>4.5%</b> &lt;x&gt;." in body
    assert "Ограничения" not in body


def test_card_shows_reason_line():
    reason = {
        "keywords": ["retrieval", "rag"],
        "similar": {"id": "1", "title": "Dense <retrieval>", "kind": "saved", "score": 0.9},
    }
    text = card_text(ITEM | {"reason": reason}, 5)
    assert "Почему: ключевые слова – retrieval, rag; похожа на сохраненную статью" in text
    assert "&lt;retrieval&gt;" in text
    assert "близка к описанию интересов" in reason_text({"keywords": [], "similar": None})
    assert reason_text(None) == ""
