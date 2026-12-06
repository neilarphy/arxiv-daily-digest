import asyncio

import httpx
import pytest
from conftest import make_papers

from digest import service
from digest.api import create_app
from digest.bot import Api, ApiError, card_keyboard, card_text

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


def test_card_keyboard_marks_choice():
    buttons = card_keyboard(7, "skip").inline_keyboard[0]
    assert [b.text for b in buttons] == ["Сохранить", "✓ Мимо"]
    assert [b.callback_data for b in buttons] == ["r:7:save", "r:7:skip"]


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
        saved = await api.saved(5)
        await api.set_status(5, "paused")
        await api.delete(5)
        with pytest.raises(ApiError) as missing:
            await api.digest(5)
        return saved, missing.value.status

    saved, status = asyncio.run(scenario())
    assert len(saved) == 1 and status == 404
