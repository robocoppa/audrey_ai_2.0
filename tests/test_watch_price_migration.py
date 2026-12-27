"""Schema 55 keeps queued public checks intact and price history owner-bound."""

import sqlite3
from contextlib import closing

import pytest
from test_watch_store import _create, _key
from test_watch_store import state as state

from audrey.app_state import ApplicationStore


async def _price(store, owner):
    return await store.watches.create(
        user_id=owner.user_id, title="Disk price", request_id="price", url="https://example.com/disk",
        price_target={"product": "2 TB disk", "under_cents": 10_000, "duration_days": 7},
        schedule={"kind": "interval", "timezone": "UTC", "interval_minutes": 60},
    )


async def test_schema55_rolls_back_then_replays_with_queued_watch_and_saved_price_terms(state, tmp_path):
    watch = await _create(state, enabled=False)
    queued = await state.store.watches.run_now(**_key(state, watch))
    path = tmp_path / "schema54.sqlite"
    # The price table and its trigger are the only additions in 55. Work on a
    # copy so the legacy fixture keeps the real request digest and run inputs.
    with closing(sqlite3.connect(path)) as db, db:
        state.store._conn.backup(db)
        db.execute("DROP TABLE app_watch_price_targets")
        db.execute("ALTER TABLE app_agent_events DROP COLUMN workspace_json")
        db.execute("DELETE FROM app_schema_migrations WHERE version>=55")
        db.execute("CREATE TRIGGER reject_schema55 BEFORE INSERT ON app_schema_migrations "
                   "WHEN NEW.version=55 BEGIN SELECT RAISE(ABORT,'fixture'); END")
    with pytest.raises(sqlite3.IntegrityError, match="fixture"):
        ApplicationStore(path)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT MAX(version) FROM app_schema_migrations").fetchone()[0] == 54
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE tbl_name='app_watch_price_targets'").fetchall()
        db.execute("DROP TRIGGER reject_schema55")

    with closing(ApplicationStore(path)) as upgraded:
        upgraded.watches._clock = state.clock
        assert upgraded.schema_version == 56
        assert not upgraded._conn.execute("SELECT 1 FROM app_watch_price_targets").fetchone()
        owner = state.owner.user_id
        assert await upgraded.watches.get(user_id=owner, watch_id=watch["id"]) == queued
        price = await _price(upgraded, state.owner)
        with upgraded._conn as db:
            db.execute("UPDATE app_watch_price_targets SET summary_json=json_set(summary_json,'$.missed_checks',2)")
            db.execute("DELETE FROM app_schema_migrations WHERE version=55")

    with closing(ApplicationStore(path)) as replayed:
        replayed.watches._clock = state.clock
        assert replayed.schema_version == 56
        price["price_summary"]["missed_checks"] = 2
        assert await _price(replayed, state.owner) == price
        assert await replayed.watches.get(user_id=owner, watch_id=watch["id"]) == queued
        run = await replayed.watches.claim()
        assert run["run_id"] == queued["active_run_id"] and run["url"] == watch["url"]
        assert "price_target" not in run["definition"]
        assert not replayed._conn.execute("PRAGMA foreign_key_check").fetchall()


async def test_price_terms_require_an_existing_watch_and_cannot_be_reassigned_or_extended(state):
    price = await _price(state.store, state.owner)
    other = await _create(state, user_id=state.other.user_id)
    db = state.store._conn
    insert = ("INSERT INTO app_watch_price_targets (watch_id,target_json,ends_at,summary_json) "
              "VALUES (?, '{}', CURRENT_TIMESTAMP, '{}')")
    for watch_id, error in ((None, "NOT NULL"), ("unknown", "FOREIGN KEY"), (price["id"], "UNIQUE")):
        with pytest.raises(sqlite3.IntegrityError, match=error), db:
            db.execute(insert, (watch_id,))
    for statement, value in (
        ("UPDATE app_watch_price_targets SET watch_id=?", other["id"]),
        ("UPDATE app_watch_price_targets SET target_json=?", "{}"),
        ("UPDATE app_watch_price_targets SET ends_at=?", "2099-01-01T00:00:00+00:00"),
    ):
        with pytest.raises(sqlite3.IntegrityError, match="fixed terms"), db:
            db.execute(statement, (value,))
    assert await _price(state.store, state.owner) == price


async def test_account_purge_removes_only_its_price_terms_and_queued_run(state):
    owned = await _price(state.store, state.owner)
    other = await _price(state.store, state.other)
    await state.store.watches.run_now(**_key(state, owned))
    retained = await state.store.watches.run_now(**_key(state, other, user_id=state.other.user_id))
    await state.store.purge_local_user_data(user_id=state.owner.user_id)
    db = state.store._conn
    assert [row[0] for row in db.execute("SELECT watch_id FROM app_watch_price_targets")] == [other["id"]]
    assert [row[0] for row in db.execute("SELECT run_id FROM app_watch_runs")] == [retained["active_run_id"]]
    assert await state.store.watches.get(user_id=state.other.user_id, watch_id=other["id"]) == retained
    assert not db.execute("PRAGMA foreign_key_check").fetchall()
