"""Price watches use existing owner-bound public Watch routes and history."""

from __future__ import annotations

import datetime as dt

from test_watch_routes import _action, _create
from test_watch_routes import watches as watches

TARGET = {"product": "2 TB SSD", "under_cents": 11_000}
URLS = ["https://example.com/ssd", "https://example.org/ssd", "https://example.net/ssd"]


async def _price(watches, **changes):
    return await watches.client.post("/api/watches", json={
        "title": "SSD discount", "url": URLS[0], "price_target": TARGET, "request_id": "price-1",
        "schedule": {"kind": "interval", "timezone": "UTC", "interval_minutes": 60}, **changes,
    })


async def test_discount_creation_summary_and_retry_bind_all_stores_and_terms(watches):
    created = await _price(watches, additional_urls=URLS[1:], price_target={**TARGET, "product": "  2 TB SSD  "})
    assert created.status_code == 201, created.text
    watch = created.json()
    assert watch["price_target"] == {**TARGET, "duration_days": 14}
    assert watch["criterion"] and watch["enabled"] and watch["active_run_id"] is None
    summary = watch["price_summary"]
    started = dt.datetime.fromisoformat(watch["created_at"])
    assert dt.datetime.fromisoformat(summary["ends_at"]) == started + dt.timedelta(days=14)
    assert not summary["expired"] and summary["missed_checks"] == summary["checks"] == summary["alerts"] == 0
    assert [store["url"] for store in summary["stores"]] == URLS
    for store in summary["stores"]:
        assert store["gaps"] == 0 and store["last_success_at"] is None
        assert store["last_price_cents"] is None and store["best_offer_cents"] is None
    assert (await _price(watches, additional_urls=URLS[1:], price_target=watch["price_target"])).json() == watch
    changed = await _price(watches, additional_urls=URLS[1:], price_target={**TARGET, "duration_days": 15})
    assert changed.status_code == 409
    assert (await watches.client.get("/api/watches")).json() == {"items": [watch]}
    detail = await watches.client.get(f"/api/watches/{watch['id']}")
    assert detail.json() == watch and detail.headers["cache-control"] == "private, no-store"


async def test_price_inputs_and_public_url_scope_are_strict(watches):
    for invalid in (
        {"product": "   "}, {"product": "x" * 121}, {"product": 123}, {"currency": "CAD"},
        {"under_cents": 0}, {"under_cents": 100_000_001}, {"under_cents": "10"},
        {"under_cents": 10.0}, {"under_cents": True}, {"duration_days": 0}, {"duration_days": 366},
        {"duration_days": "5"}, {"duration_days": 2.5}, {"duration_days": True},
    ):
        assert (await _price(watches, price_target={**TARGET, **invalid})).status_code == 422, invalid
    for changes in (
        {"price_target": {}}, {"criterion": "Different scope"}, {"criterion": None}, {"private_required": True},
        {"source_kind": "project_files"}, {"source_filename": "sku.txt"}, {"url": None},
        {"additional_urls": URLS}, {"additional_urls": [URLS[0]]}, {"additional_urls": ["http://127.0.0.1/"]},
        {"url": "https://example.com/product?token=secret"},
    ):
        assert (await _price(watches, **changes)).status_code == 422, changes
    assert not watches.wakes and (await watches.client.get("/api/watches")).json() == {"items": []}


async def test_price_edits_preserve_scope_and_expiry(watches):
    watch = (await _price(watches, additional_urls=URLS[1:])).json()
    path = f"/api/watches/{watch['id']}"
    for changes in (
        {"price_target": None}, {"price_target": {**TARGET, "under_cents": 1}},
        {"price_target": {**TARGET, "duration_days": 365}}, {"price_target": {**TARGET, "product": "4 TB"}},
        {"url": "https://example.com/other"}, {"additional_urls": []}, {"criterion": "Other"},
    ):
        response = await watches.client.patch(path, json={"expected_revision": watch["revision"], **changes})
        assert response.status_code == 422, changes
    assert (await watches.client.get(path)).json() == watch
    updated = await watches.client.patch(path, json={
        "expected_revision": watch["revision"], "title": "Renamed", "price_target": TARGET,
        "url": URLS[0], "additional_urls": URLS[1:], "criterion": watch["criterion"],
    })
    assert updated.status_code == 200, updated.text
    assert updated.json()["title"] == "Renamed" and updated.json()["price_summary"] == watch["price_summary"]
    assert (await _action(watches, watch, "pause")).status_code == 409


async def test_price_history_is_owner_only_and_keeps_public_watch_authority(watches):
    owner, other = watches.owners
    private = await watches.store.projects.create(user_id=owner.user_id, name="Private", private_required=True)
    assert (await _price(watches, project_id=private.project_id)).status_code == 404
    target = {**TARGET, "duration_days": 7}
    watch = (await _price(watches, enabled=False, price_target=target)).json()
    assert (await _action(watches, watch, "rebaseline")).status_code == 422
    queued = (await _action(watches, watch, "run")).json()
    assert queued["enabled"] is False and queued["latest_run"]["definition"]["price_target"] == target
    path = f"/api/watches/{watch['id']}"
    history = (await watches.client.get(f"{path}/runs")).json()["items"]
    assert len(history) == 1 and history[0]["definition"]["price_target"] == target
    run_path = f"{path}/runs/{queued['active_run_id']}"
    assert (await watches.client.get(run_path)).json() == history[0]
    watches.current[0] = other
    assert (await watches.client.get("/api/watches")).json() == {"items": []}
    assert (await watches.client.get(path)).status_code == 404
    assert (await watches.client.get(run_path)).status_code == 404
    assert (await _action(watches, watch, "run")).status_code == 404
    watches.current[0] = owner
    watches.app.state.cfg.raw["watches"] = {"enabled": False}
    assert (await _price(watches, request_id="new")).status_code == 503
    assert (await _action(watches, watch, "run")).status_code == 503


async def test_late_worker_exposes_one_catchup_with_the_missed_check_count(watches):
    watch = (await _price(watches)).json()
    due = dt.datetime.fromisoformat(watch["next_run_at"])
    repository = watches.store.watches
    repository._clock = lambda: due + dt.timedelta(hours=3, minutes=15)
    claimed = await repository.claim()
    assert claimed and await repository.claim() is None
    path = f"/api/watches/{watch['id']}"
    detail = (await watches.client.get(path)).json()
    assert detail["price_summary"]["missed_checks"] == 3
    assert detail["price_summary"]["checks"] == 0
    assert dt.datetime.fromisoformat(detail["next_run_at"]) == due + dt.timedelta(hours=4)
    assert detail["latest_run"]["missed_checks"] == 3
    assert (await watches.client.get("/api/watches")).json() == {"items": [detail]}
    runs = (await watches.client.get(f"{path}/runs")).json()["items"]
    assert len(runs) == 1 and runs[0]["kind"] == "catchup" and runs[0]["missed_checks"] == 3
    assert runs[0]["definition"]["price_target"] == watch["price_target"]
    assert "missed_checks" not in runs[0]["definition"]
    assert (await watches.client.get(f"{path}/runs/{claimed['run_id']}")).json() == runs[0]


async def test_expired_price_watch_remains_readable_and_cannot_be_extended(watches):
    watch = (await _price(watches, price_target={**TARGET, "duration_days": 1})).json()
    expiry = dt.datetime.fromisoformat(watch["price_summary"]["ends_at"])
    watches.store.watches._clock = lambda: expiry
    path = f"/api/watches/{watch['id']}"
    expired = (await watches.client.get(path)).json()
    assert expired["price_summary"]["expired"] and expired["next_run_at"] is None and not expired["enabled"]
    assert (await watches.client.get("/api/watches")).json() == {"items": [expired]}
    assert (await _action(watches, expired, "resume")).status_code == 409
    assert (await _action(watches, expired, "run")).status_code == 409
    assert (await watches.client.get(f"{path}/runs")).json() == {"items": []}


async def test_ordinary_watches_keep_their_response_shape(watches):
    watch = (await _create(watches, price_target=None)).json()
    assert not {"price_target", "price_summary"} & watch.keys()
    patch = await watches.client.patch(f"/api/watches/{watch['id']}", json={
        "expected_revision": watch["revision"], "price_target": TARGET,
    })
    assert patch.status_code == 422
    run = (await _action(watches, watch, "run")).json()["latest_run"]
    assert "price_target" not in run["definition"] and "missed_checks" not in run
