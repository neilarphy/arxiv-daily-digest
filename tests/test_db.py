from sqlalchemy import text

from digest.db import make_engine, make_sessions, upgrade_schema


def test_upgrade_schema_adds_missing_columns_once():
    engine = make_engine("sqlite://")
    make_sessions(engine)
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE impressions DROP COLUMN reason"))
    assert upgrade_schema(engine) == ["impressions.reason"]
    assert upgrade_schema(engine) == []
