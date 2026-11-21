import pandas as pd

from digest.preprocess import (
    announcement_batch,
    base_id,
    clean_text,
    deduplicate,
    prepare,
    submission_day,
)


def test_base_id_strips_version():
    assert base_id("2610.12345v3") == "2610.12345"
    assert base_id("2610.12345") == "2610.12345"


def test_deduplicate_keeps_latest_version():
    papers = pd.DataFrame(
        {"id": ["1v1", "1v2", "2v1"], "version": [1, 2, 1], "title": ["old", "new", "x"]}
    )
    out = deduplicate(papers)
    assert sorted(out["id"]) == ["1", "2"]
    assert out.set_index("id").loc["1", "title"] == "new"


def test_clean_text_removes_latex_but_keeps_content():
    assert clean_text(r"Regret $\tilde{O}(d\sqrt{T})$ bound") == "Regret O(dT) bound"
    assert clean_text(r"\textbf{Bold}  and  \emph{it}") == "Bold and it"
    assert clean_text("no latex\nhere") == "no latex here"


def test_submission_day_is_utc():
    days = submission_day(pd.Series(["2026-10-26T23:30:00Z", "2026-10-27T00:10:00Z"]))
    assert days.tolist() == ["2026-10-26", "2026-10-27"]


def test_announcement_batch_cutoff_and_weekend():
    published = pd.Series(
        [
            "2026-10-26T17:00:00Z",  # пн 13:00 ET – до отсечки, анонс в тот же день вечером
            "2026-10-26T19:00:00Z",  # пн 15:00 ET – после отсечки, следующий день
            "2026-10-30T19:00:00Z",  # пт 15:00 ET – понедельник
            "2026-10-31T15:00:00Z",  # сб – понедельник
        ]
    )
    assert announcement_batch(published).tolist() == [
        "2026-10-26",
        "2026-10-27",
        "2026-11-02",
        "2026-11-02",
    ]


def test_prepare_adds_day_and_text():
    meta = pd.DataFrame(
        {
            "id": ["1"],
            "version": [1],
            "title": [" A $x$ "],
            "abstract": ["B"],
            "published": ["2026-10-26T10:00:00Z"],
        }
    )
    out = prepare(meta)
    assert out.loc[0, "day"] == "2026-10-26"
    assert out.loc[0, "text"] == "A x. B"
