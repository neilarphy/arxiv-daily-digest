from datetime import date

import numpy as np
from conftest import BATCH, make_papers
from sqlalchemy import func, select

from digest import service
from digest.db import Click, Digest, Impression, Paper, Reaction, User, from_bytes


def user_with_variant(wanted: str, start: int = 1) -> int:
    uid = start
    while service.variant(uid, BATCH) != wanted:
        uid += 1
    return uid


def ready(session, embedder, settings, variant="mvp", **profile):
    service.ingest(session, embedder, make_papers())
    uid = user_with_variant(variant)
    profile.setdefault("description", "recommend retrieval")
    user = service.onboard(session, embedder, settings, uid, **profile)
    return user, service.load_batch(session, BATCH)


def count(session, model) -> int:
    return session.scalar(select(func.count()).select_from(model))


def test_variant_is_balanced_and_alternates_by_weekday():
    share = np.mean([service.variant(u, BATCH) == "mvp" for u in range(400)])
    assert 0.4 < share < 0.6
    friday, monday, tuesday = date(2026, 12, 4), date(2026, 12, 7), date(2026, 12, 8)
    for u in range(50):
        assert service.variant(u, friday) != service.variant(u, monday)
        assert service.variant(u, monday) != service.variant(u, tuesday)


def test_ingest_is_idempotent_and_uses_known_vectors(session, embedder):
    papers = make_papers(10)
    known = {pid: np.ones(5) for pid in papers["id"][:4]}
    assert service.ingest(session, embedder, papers, known) == 10
    assert embedder.calls == 6
    assert service.ingest(session, embedder, papers) == 0
    assert count(session, Paper) == 10


def test_mvp_digest_ranks_by_profile_and_is_stable(session, embedder, settings):
    user, data = ready(session, embedder, settings)
    digest = service.build_digest(session, data, user, settings)
    assert digest.variant == "mvp" and digest.threshold is not None
    items = digest.impressions
    assert 1 <= len(items) <= settings.digest_size
    assert [i.position for i in items] == list(range(1, len(items) + 1))
    assert "recommend retrieval" in items[0].paper.text
    assert all(i.score >= digest.threshold for i in items if i.slot == "main")
    assert set(i.slot for i in items) <= {"main", "explore"}
    again = service.build_digest(session, data, user, settings)
    assert again.id == digest.id and count(session, Digest) == 1


def test_mvp_digest_is_empty_when_nothing_passes_floor(session, embedder, settings):
    strict = settings.model_copy(update={"floor": 1.01})
    user, data = ready(session, embedder, strict)
    assert service.build_digest(session, data, user, strict).impressions == []


def test_baseline_digest_uses_keywords(session, embedder, settings):
    user, data = ready(session, embedder, settings, "baseline", keywords=["Vision"])
    digest = service.build_digest(session, data, user, settings)
    assert digest.variant == "baseline" and digest.threshold is None
    assert len(digest.impressions) == settings.digest_size
    assert all("vision" in i.paper.text for i in digest.impressions)

    other = service.onboard(
        session, embedder, settings, user_with_variant("baseline", user.id + 1), "x", ["absent"]
    )
    assert service.build_digest(session, data, other, settings).impressions == []


def test_reaction_moves_profile_once(session, embedder, settings):
    user, data = ready(session, embedder, settings)
    digest = service.build_digest(session, data, user, settings)
    target = next(i for i in digest.impressions if "recommend" not in i.paper.text)
    paper = from_bytes(target.paper.embedding)
    before = float(from_bytes(user.vector) @ paper)
    service.react(session, embedder, settings, target.id, "save")
    after_vector = from_bytes(session.get(User, user.id).vector).copy()
    assert float(after_vector @ paper) > before
    reaction = service.react(session, embedder, settings, target.id, "skip")
    assert reaction.action == "skip"
    assert np.allclose(from_bytes(session.get(User, user.id).vector), after_vector)
    assert count(session, Reaction) == 1


def test_baseline_reaction_does_not_change_profile(session, embedder, settings):
    user, data = ready(session, embedder, settings, "baseline", keywords=["vision"])
    digest = service.build_digest(session, data, user, settings)
    before = from_bytes(user.vector).copy()
    service.react(session, embedder, settings, digest.impressions[0].id, "save")
    assert np.allclose(from_bytes(session.get(User, user.id).vector), before)
    assert count(session, Reaction) == 1


def test_click_saved_and_delete(session, embedder, settings):
    user, data = ready(session, embedder, settings)
    digest = service.build_digest(session, data, user, settings)
    first = digest.impressions[0]
    assert service.click(session, first.id) == f"https://arxiv.org/abs/{first.paper_id}"
    service.react(session, embedder, settings, first.id, "save")
    assert [i.id for i in service.saved(session, user.id)] == [first.id]
    service.delete_user(session, user.id)
    for model in (User, Digest, Impression, Reaction, Click):
        assert count(session, model) == 0
    assert count(session, Paper) == 60


def test_pending_digests_skip_paused_and_delivered(session, embedder, settings):
    user, data = ready(session, embedder, settings)
    service.build_all(session, data, settings)
    pending = service.pending_digests(session, BATCH)
    assert len(pending) == 1
    service.mark_delivered(session, pending[0])
    assert service.pending_digests(session, BATCH) == []
    service.set_status(session, user.id, "paused")
    assert service.build_all(session, data, settings)["digests"] == 0


def test_summarize_batch_stores_reuses_and_respects_budget(session, embedder, settings):
    from test_summarize import RU, TEXT, FakeLLM, check, claims, verdicts

    from digest.db import LLMCall, PaperSummary

    user, data = ready(session, embedder, settings)
    digest = service.build_digest(session, data, user, settings)
    papers = len(digest.impressions)
    replies = []
    for _ in range(papers):
        replies += [claims(), verdicts(), RU, check()]
    llm = FakeLLM(replies)
    counts = service.summarize_batch(session, BATCH, llm, embedder, lambda pid: TEXT, 1e9)
    assert counts["ok"] == papers and count(session, PaperSummary) == papers
    assert count(session, LLMCall) == 4 * papers
    again = service.summarize_batch(session, BATCH, FakeLLM([]), embedder, lambda pid: TEXT, 1e9)
    assert again["cached"] == papers and again["ok"] == 0
    session.query(PaperSummary).delete()
    session.commit()
    tight = service.summarize_batch(session, BATCH, FakeLLM([]), embedder, lambda pid: TEXT, 0)
    assert tight["skipped_budget"] == papers
