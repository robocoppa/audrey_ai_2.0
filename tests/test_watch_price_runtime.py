"""Exercise scheduled price checks from public fetch through SQLite and Updates."""

from __future__ import annotations

import datetime as dt

import pytest
from fastapi import HTTPException
from test_watch_executor import state as state
from test_watch_store import Clock, _key, _lease

from audrey.app_state import ApplicationStore
from audrey.app_state.watch_prices import due_count
from audrey.app_state.watches import WatchConflictError, WatchError, WatchesRepository
from audrey.net.public_fetch import PublicAsset
from audrey.watch_runtime import WatchRuntime

_URLS = ["https://alpha.example/drive", "https://bravo.example/ssd", "https://charlie.example/ssd"]
_TARGET = {"product": "2 TB SSD", "under_cents": 11000, "duration_days": 14}


def _page(price="101.50", shipping="USD 6.00"):
    return (f"Product: Raven 2TB SSD\nCondition: New\nStock: In stock\nPrice: USD {price}\nShipping: {shipping}").encode()


async def _monitor(state, *, pages=1, enabled=True, days=14):
    state.clock = Clock()
    state.store.watches = WatchesRepository(state.store._conn, state.store._lock)
    state.store.watches._clock = state.clock
    watch = await state.store.watches.create(
        user_id=state.owner.user_id, title="SSD delivered", enabled=enabled,
        request_id="price-test", price_target={**_TARGET, "duration_days": days},
        url=_URLS[0], additional_urls=_URLS[1:pages],
        schedule={"kind": "interval", "interval_minutes": 60, "timezone": "America/Denver"},
    )
    state.sources = dict.fromkeys(_URLS[:pages], _page())

    async def fetch(url, **kwargs):
        assert kwargs["no_query"] and kwargs["strict_length"]
        await kwargs["authorize"]()
        state.fetches.append(url)
        if state.sources[url] is None:
            raise HTTPException(503)
        return PublicAsset(state.sources[url], "text/plain", url)

    state.executor.fetcher = fetch
    state.watch = watch
    state.key = dict(user_id=state.owner.user_id, watch_id=watch["id"])
    return _runtime(state)


def _runtime(state):
    return WatchRuntime(state.store.watches, state.executor, public_authorizer=state.executor.authorize_public_run)


async def _check(state):
    await state.store.watches.run_now(**_key(state, state.watch))
    assert await _runtime(state).run_once()
    return await state.store.watches.get(**state.key)


async def _updates(state):
    return (await state.store.notifications.feed(user_id=state.owner.user_id))["items"]


async def test_three_stores_restart_catchup_and_expiry(state):
    await _monitor(state, pages=3)
    state.sources.update({_URLS[0]: _page("104.00"), _URLS[1]: _page("95.00", "at checkout"), _URLS[2]: None})
    # The threshold is exclusive, shipping is unknown, and the third page is unavailable.
    initial = await _check(state)
    assert initial["latest_run"]["status"] == "completed"
    assert not initial["latest_run"]["significant"] and not await _updates(state)
    assert initial["latest_run"]["outcome"] is None
    stores = initial["price_summary"]["stores"]
    assert stores[0]["last_price_cents"] == 11000
    assert "shipping" in stores[1]["reason"] and stores[2]["gaps"] == 1
    assert stores[1]["last_success_at"] is None and stores[2]["last_success_at"] is None
    state.clock.advance(3600)
    old = await state.store.watches.claim()
    assert old["kind"] == "scheduled"
    database = state.store.path
    state.store.close()
    state.store = state.app.state.application_store = ApplicationStore(database)
    try:
        repo = state.store.watches
        repo._clock = state.clock
        state.clock.advance(3 * 3600 + 30)
        state.sources.update({_URLS[0]: _page(), _URLS[1]: _page("109.99", "Free"), _URLS[2]: _page("120.00")})
        runtime = _runtime(state)
        assert await runtime.run_once()
        assert not await runtime.run_once()
        with pytest.raises(WatchConflictError):
            await repo.complete_prices(**_lease(old), results=[])
        watch = await repo.get(**state.key)
        assert watch["latest_run"]["id"] == old["id"] and watch["latest_run"]["attempts"] == 2
        assert watch["latest_run"]["missed_checks"] == 3
        assert watch["price_summary"]["missed_checks"] == 3
        assert watch["price_summary"]["checks"] == 2
        assert watch["price_summary"]["alerts"] == 1
        assert state.fetches == _URLS * 2 and not state.calls and not state.clients
        assert [r["significant"] for r in watch["latest_run"]["source_results"]] == [True, True, False]
        assert "Shipping $6.00" in watch["latest_run"]["source_results"][0]["report"]
        updates = await _updates(state)
        assert len(updates) == 1 and updates[0]["target"]["run_id"] == old["id"]
        assert "$107.50" in updates[0]["body"] and "$109.99" in updates[0]["body"]
        assert "charlie.example" not in updates[0]["body"]
        first, _ = await repo.get_snapshot_page(**state.key, run_id=old["id"], source_index=0, offset=0, limit=1000)
        assert "$107.50" in first["text"]
        state.clock.advance(14 * 86400)
        assert not await runtime.run_once()
        final = await repo.get(**state.key)
        assert final["price_summary"]["expired"] and not final["enabled"] and not final["next_run_at"]
        assert final["price_summary"]["missed_checks"] == 334  # 335 hourly slots before expiry, one ran.
        assert [s["best_offer_cents"] for s in final["price_summary"]["stores"]] == [10750, 10999, None]
        assert final["price_summary"]["stores"][0]["last_success_at"] == watch["latest_run"]["completed_at"]
        assert not await runtime.run_once() and final == await repo.get(**state.key)
        assert state.fetches == _URLS * 2
        with pytest.raises(WatchConflictError, match="ended"):
            await repo.run_now(**_key(state, final))
    finally:
        state.store.close()


async def test_only_confirmed_drops_alert_and_missing_source_does_not_reset_price(state):
    await _monitor(state, enabled=False)
    initial = await _check(state)
    assert initial["price_summary"]["stores"][0]["last_price_cents"] == 10750
    assert len(await _updates(state)) == 1
    first, _ = await state.store.watches.get_snapshot_page(
        **state.key, run_id=initial["latest_run"]["id"], offset=0, limit=1000,
    )
    assert "$107.50" in first["text"]
    for source in (None, _page("95", "unknown"), _page(), _page("102"), _page("104"), _page("103")):
        state.clock.advance(600)
        state.sources[_URLS[0]] = source
        watch = await _check(state)
        if source is None:
            assert watch["price_summary"]["stores"][0]["last_price_cents"] == 10750
            assert watch["price_summary"]["stores"][0]["last_success_at"] == initial["latest_run"]["completed_at"]
    assert not watch["enabled"] and watch["next_run_at"] is None
    assert watch["price_summary"]["checks"] == 7 and watch["price_summary"]["alerts"] == 2
    assert watch["price_summary"]["stores"][0]["gaps"] == 2
    assert watch["price_summary"]["stores"][0]["best_offer_cents"] == 10750
    assert len(await _updates(state)) == 2
    assert "Price dropped from $110.00" in watch["latest_run"]["report"]


@pytest.mark.parametrize("lost", ["before_commit", "after_commit"])
async def test_lost_notice_confirmation_recovers_one_receipt(state, monkeypatch, lost):
    runtime = await _monitor(state)
    repo = state.store.watches
    await repo.run_now(**_key(state, state.watch))
    with monkeypatch.context() as patch:
        if lost == "before_commit":
            # An insert which silently loses the receipt must roll the price back.
            patch.setattr(repo, "_notice", lambda *args, **kwargs: None)
        else:
            commit = repo.complete_prices

            async def lose_response(**options):
                await commit(**options)
                raise TimeoutError

            patch.setattr(repo, "complete_prices", lose_response)
        assert await runtime.run_once()
    saved = await repo.get(**state.key)
    count = int(lost == "after_commit")
    assert saved["price_summary"]["checks"] == saved["price_summary"]["alerts"] == count
    assert len(await _updates(state)) == count
    state.clock.advance(65)
    assert await runtime.run_once() is (lost == "before_commit")
    assert (await _check(state))["price_summary"]["alerts"] == 1
    assert len(await _updates(state)) == 1


async def test_expired_running_check_is_fenced_without_post_expiry_alerts(state):
    await _monitor(state, days=1)
    state.clock.advance(86400 - 10)
    run = await state.store.watches.claim()
    assert run["kind"] == "catchup" and run["missed_checks"] == 22
    result = await state.executor(run)
    state.clock.advance(10)
    with pytest.raises(WatchConflictError):
        await state.store.watches.complete_prices(**_lease(run), results=[{"url": run["url"], **result}])
    assert not await state.store.watches.claim()
    final = await state.store.watches.get(**state.key)
    assert final["latest_run"]["status"] == "cancelled"
    assert final["price_summary"]["missed_checks"] == 23 and not await _updates(state)


async def test_store_rejects_unapproved_urls_missing_receipts_or_invalid_amounts(state):
    await _monitor(state)
    repo = state.store.watches
    await repo.run_now(**_key(state, state.watch))
    run = await repo.claim()
    lease = _lease(run)
    with pytest.raises(WatchError, match="fetch"):
        await repo.reserve_operation(**lease, kind="model")
    with pytest.raises(WatchConflictError, match="fetch"):
        await repo.complete_prices(**lease, results=[{"url": run["url"], "offer": {}, "final_url": run["url"]}])
    page = {"url": run["url"], **await state.executor(run)}
    for data in ({"url": _URLS[2]}, {"final_url": _URLS[1]},
                 {"offer": {**page["offer"], "delivered_cents": 1}},
                 {"offer": {**page["offer"], "shipping_cents": None}}):
        with pytest.raises(WatchError):
            await repo.complete_prices(**lease, results=[{**page, **data}])
    assert not await _updates(state)
    await repo.update(**_key(state, state.watch), enabled=False)
    with pytest.raises(WatchConflictError):
        await repo.complete_prices(**lease, results=[page])


def test_dst_changes_count_local_days_not_blocks_of_24_hours():
    schedule = {"kind": "daily", "timezone": "America/Denver", "time": "08:00"}
    due = dt.datetime(2026, 3, 7, 15, tzinfo=dt.UTC)
    assert due_count(schedule, due, due + dt.timedelta(hours=47)) == 3


async def test_manual_queue_and_owner_pause_account_for_only_missed_occurrences(state):
    runtime = await _monitor(state)
    repo = state.store.watches
    state.clock.advance(3599)
    await repo.run_now(**_key(state, state.watch))
    # The manual request became due for scheduling while another job held the worker.
    state.clock.advance(2)
    assert await runtime.run_once()
    current = await repo.get(**state.key)
    assert current["price_summary"]["missed_checks"] == 0 and not await runtime.run_once()
    state.clock.advance(7200)
    active = await repo.claim()
    assert active["kind"] == "catchup" and active["missed_checks"] == 1
    paused = await repo.update(**_key(state, current), enabled=False)
    assert paused["price_summary"]["missed_checks"] == 2
    state.clock.advance(86400)
    assert not await runtime.run_once()
    assert (await repo.get(**state.key))["price_summary"]["missed_checks"] == 2


async def test_expiry_accounts_for_due_slot_on_an_interrupted_manual_check_even_before_poll(state):
    runtime = await _monitor(state, days=1)
    repo = state.store.watches
    state.clock.advance(3700)
    await repo.run_now(**_key(state, state.watch))
    state.clock.advance(86400)
    pending = await repo.get(**state.key)
    assert pending["price_summary"]["missed_checks"] == 23
    assert not await runtime.run_once()
    assert pending["price_summary"] == (await repo.get(**state.key))["price_summary"]
    assert not state.fetches


async def test_best_evidence_and_alert_stay_accessible_after_many_ordinary_observations(state):
    runtime = await _monitor(state)
    first = await _check(state)
    initial = first["latest_run"]
    state.sources[_URLS[0]] = _page("150")
    for _ in range(52):
        state.clock.advance(3600)
        assert await runtime.run_once()
    repo = state.store.watches
    assert len(await repo.list_runs(**state.key)) == 50
    [notice] = await _updates(state)
    assert notice["target"]["run_id"] == initial["id"]
    assert (await repo.get_run(**state.key, run_id=initial["id"]))["significant"] is True
    summary = (await repo.get(**state.key))["price_summary"]
    assert summary["checks"] == 53 and summary["alerts"] == 1
    [store] = summary["stores"]
    assert store["last_price_cents"] == 15600 and store["best_offer_cents"] == 10750
    assert store["best_offer_at"] == initial["completed_at"]
    assert "Raven 2TB SSD" in store["best_offer_report"] and "Shipping $6.00" in store["best_offer_report"]
    await repo.delete(**_key(state, first))
    assert not await _updates(state)
    assert not state.store._conn.execute("SELECT 1 FROM app_watch_price_slots").fetchone()
    assert not state.store._conn.execute("SELECT 1 FROM app_watch_snapshots").fetchone()
    assert not state.store._conn.execute("SELECT 1 FROM app_watch_price_targets").fetchone()


async def test_success_resets_failed_worker_notification_episode(state):
    await _monitor(state)
    repo = state.store.watches
    for attempt in range(2):
        await repo.run_now(**_key(state, state.watch))
        active = await repo.claim()
        await repo.fail(**_lease(active), error="Worker unavailable.")
        assert len([entry for entry in await _updates(state) if entry["kind"] == "failure"]) == attempt + 1
        await _check(state)
