from datetime import UTC, date, datetime

import numpy as np
from conftest import BATCH, make_papers
from sqlalchemy import func, select

from digest import service
from digest.db import (
    Click,
    Digest,
    Event,
    Impression,
    Paper,
    Reaction,
    Run,
    User,
    from_bytes,
)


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


def index_of(data, paper_id):
    return data.ids.index(paper_id)


def test_reason_lists_keywords_in_both_variants(session, embedder, settings):
    for variant in ("mvp", "baseline"):
        user, data = ready(session, embedder, settings, variant, keywords=["retrieval", "robot"])
        digest = service.build_digest(session, data, user, settings)
        assert digest.impressions
        for item in digest.impressions:
            assert set(item.reason["keywords"]) <= {"retrieval", "robot"}
            for keyword in item.reason["keywords"]:
                assert keyword in item.paper.text.lower()
        service.delete_user(session, user.id)


def test_reason_points_to_saved_paper_but_not_to_itself(session, embedder, settings):
    user, data = ready(session, embedder, settings)
    digest = service.build_digest(session, data, user, settings)
    target = digest.impressions[0]
    service.react(session, embedder, settings, target.id, "save")
    topic = target.paper.text.split("We study ")[1]
    twin = next(
        i
        for i, text in enumerate(data.texts)
        if data.ids[i] != target.paper_id and text.endswith(f"We study {topic}")
    )
    similar = service.reasons(session, data, user, [twin], 0.5)[0]["similar"]
    assert similar["id"] == target.paper_id and similar["kind"] == "saved"
    own = service.reasons(session, data, user, [index_of(data, target.paper_id)], 0.5)[0]
    assert own["similar"] is None
    assert service.reasons(session, data, user, [twin], 1.01)[0]["similar"] is None


def test_reason_uses_favorites(session, embedder, settings):
    favorite = {"id": "2601.00001", "title": "Graph paper", "abstract": "graph graph graph"}
    user, data = ready(session, embedder, settings, favorites=[favorite])
    assert user.favorite_vectors is not None
    graph = next(i for i, text in enumerate(data.texts) if text.endswith("We study graph."))
    similar = service.reasons(session, data, user, [graph], 0.5)[0]["similar"]
    assert similar == {**similar, "id": "2601.00001", "kind": "favorite"}


def test_status_changes_and_deletion_leave_events(session, embedder, settings):
    user, _ = ready(session, embedder, settings)
    service.set_status(session, user.id, "paused")
    service.set_status(session, user.id, "paused")
    service.set_status(session, user.id, "active")
    service.delete_user(session, user.id)
    kinds = session.scalars(select(Event.kind).where(Event.user_id == user.id).order_by(Event.id))
    assert list(kinds) == ["onboard", "pause", "resume", "delete"]


def test_record_run_stores_stats(session):
    started = datetime.now(UTC)
    service.record_run(session, "daily", BATCH, started, True, {"papers": 3})
    run = session.scalar(select(Run))
    assert run.kind == "daily" and run.ok and run.stats == {"papers": 3}
    assert run.finished_at >= run.started_at


def test_reembed_rebuilds_profiles_and_replays_mvp_reactions(session, embedder, settings):
    favorite = {"id": "f1", "title": "Vision transformers", "abstract": "Image models."}
    user, data = ready(session, embedder, settings, favorites=[favorite])
    digest = service.build_digest(session, data, user, settings)
    target = next(i for i in digest.impressions if "recommend" not in i.paper.text)
    service.react(session, embedder, settings, target.id, "save")
    expected = from_bytes(session.get(User, user.id).vector).copy()
    papers = {p.id: from_bytes(p.embedding).copy() for p in session.scalars(select(Paper))}
    session.get(User, user.id).vector = np.zeros_like(expected).tobytes()
    session.commit()
    counts = service.reembed(session, embedder, settings)
    assert counts == {"papers": len(papers), "users": 1, "reactions": 1}
    assert np.allclose(from_bytes(session.get(User, user.id).vector), expected, atol=1e-6)
    for paper in session.scalars(select(Paper)):
        assert np.allclose(from_bytes(paper.embedding), papers[paper.id], atol=1e-6)
