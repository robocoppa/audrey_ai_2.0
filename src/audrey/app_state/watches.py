"""Owned watches, immutable check inputs and fenced execution."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import ipaddress
import json
import re
import secrets
import sqlite3
import threading
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager
from itertools import islice
from typing import Any

from audrey.app_state.projects import PROJECT_MAX_FILES
from audrey.app_state.transactions import write_transaction
from audrey.app_state.watch_prices import due_count, initial_summary, observe, record_gap, usd
from audrey.net.public_fetch import _public_ip, parse_public_url
from audrey.watch_price import matches_product
from audrey.watch_schedule import next_occurrence, normalize_schedule

DEFAULT_LIMITS = {"max_operations": 8, "max_active_seconds": 300}
WATCH_SOURCE_MAX_BYTES = 64_000
WATCH_PAGE_MAX_SOURCES = 3
WATCH_SNAPSHOT_PAGE_LIMIT = 8_000
WATCH_SNAPSHOT_QUERY_MAX_CHARS = 160
WATCH_SNAPSHOT_MATCH_LIMIT = 200
PROJECT_FILES_CRITERION = "Notify me when files are added to or removed from this Project."
PROJECT_FILE_TEXT_CRITERION = "Notify me when the saved text in this Project file changes."
_PROJECT_FILES_VERSION = "project-files-v1"
_PROJECT_FILE_TEXT_VERSION = "project-file-text-v1"
_UNSET = object()
_SNAPSHOT_UNAVAILABLE = "Saved Watch snapshot is unavailable."


class WatchError(ValueError):
    """Watch input or resource allowance is invalid."""


class WatchAccessError(WatchError):
    """The watch is unavailable for an active owner."""


class WatchConflictError(WatchError):
    """The definition, revision or execution authority changed."""


class WatchLimitError(WatchError):
    """A bounded storage or execution allowance has been reached."""


def _text(value: str, maximum: int, name: str, *, empty: bool = False, strip: bool = True) -> str:
    if not isinstance(value, str):
        raise WatchError(f"Invalid watch {name}.")
    value = value.strip() if strip else value
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise WatchError(f"Invalid watch {name}.") from None
    if (not value and not empty) or len(value) > maximum:
        raise WatchError(f"Invalid watch {name}.")
    return value


def _bytes_text(value: str, maximum: int, name: str, *, empty: bool = False) -> str:
    value = _text(value, maximum, name, empty=empty, strip=False)
    if len(value.encode("utf-8")) > maximum:
        raise WatchError(f"Watch {name} exceeds its storage allowance.")
    return value


def _integer(value: int, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise WatchError("Invalid watch limit or revision.")


def _limits(value: dict | None) -> dict:
    limits = DEFAULT_LIMITS.copy()
    if value is not None:
        if not isinstance(value, dict) or value.keys() - limits.keys():
            raise WatchError("Invalid watch execution limits.")
        limits.update(value)
    for key, item in limits.items():
        _integer(item, 1, DEFAULT_LIMITS[key])
    return limits


def normalize_watch_url(value: str) -> str:
    """Reject obvious local addresses without DNS or network access."""
    value = _text(value, 4096, "URL")
    try:
        url = parse_public_url(value)
    except ValueError:
        raise WatchError("Watches require a public HTTP(S) URL with a standard port.") from None
    if "?" in value or "#" in value:
        raise WatchError("Watch URLs cannot contain query parameters or fragments.")
    try:
        ipaddress.ip_address(url.host)
    except ValueError:
        if "." not in url.host.rstrip("."):
            raise WatchError("Watches require a public host.") from None
    else:
        if not _public_ip(url.host):
            raise WatchError("Watches require a public host.")
    normalized = str(url)
    if len(normalized.encode("utf-8")) > 4096:
        raise WatchError("Normalized Watch URLs must fit the 4096-byte limit.")
    return normalized


def _additional_urls(value: Any, primary: str | None, source_kind: str) -> list[str]:
    if not isinstance(value, list) or len(value) >= WATCH_PAGE_MAX_SOURCES:
        raise WatchError("A Watch supports up to three public pages.")
    if value and source_kind != "public_page":
        raise WatchError("Additional pages require a public page Watch.")
    result = [normalize_watch_url(url) for url in value]
    if len(set([primary, *result])) != len(result) + 1:
        raise WatchError("Watch page URLs must be unique.")
    return result


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _stamp(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).isoformat()


def _schedule(value: dict) -> dict:
    try:
        return normalize_schedule(value)
    except ValueError as exc:
        raise WatchError(str(exc)) from None


def _price_target(value: dict) -> dict:
    if not isinstance(value, dict) or value.keys() - {"product", "under_cents", "duration_days"}:
        raise WatchError("Invalid price target.")
    product = _text(value.get("product"), 120, "product")
    if not product.isprintable() or not any(c.isalnum() for c in product):
        raise WatchError("Enter the product name and size.")
    amount, days = value.get("under_cents"), value.get("duration_days", 14)
    _integer(amount, 1, 100_000_000)
    _integer(days, 1, 365)
    return {"product": product, "under_cents": amount, "duration_days": days}


def _price_offer(value: dict, product: str) -> dict:
    fields = {"product", "condition", "stock", "price_cents", "shipping_cents", "delivered_cents", "reason"}
    if not isinstance(value, dict) or value.keys() != fields:
        raise WatchError("Invalid price observation.")
    offer = {key: _text(value[key], 300, key, empty=True) for key in ("product", "condition", "stock", "reason")}
    for key in ("price_cents", "shipping_cents", "delivered_cents"):
        if value[key] is not None:
            _integer(value[key], 0, 20_000_000_000)
        offer[key] = value[key]
    if offer["reason"]:
        if offer["delivered_cents"] is not None:
            raise WatchError("Unconfirmed offers cannot have a delivered total.")
    elif (not matches_product(offer["product"], product) or offer["condition"] != "new" or offer["stock"] != "in_stock"
          or not offer["price_cents"] or offer["shipping_cents"] is None
          or offer["delivered_cents"] != offer["price_cents"] + offer["shipping_cents"]):
        raise WatchError("Incomplete price evidence.")
    return offer


def _definition(watch: dict, *, rebaseline: bool = False) -> dict:
    result = {key: watch[key] for key in ("title", "url", "criterion", "schedule", "project_id")}
    result["private_required"] = bool(watch["private_required"])
    if watch["additional_urls"]:
        result["additional_urls"] = list(watch["additional_urls"])
    if watch.get("price_target"):
        result["price_target"] = watch["price_target"]
    if watch["source_kind"] == "project_files":
        result["source_kind"] = "project_files"
    if watch["source_filename"] is not None:
        result["source_filename"] = watch["source_filename"]
    if rebaseline:
        result["rebaseline"] = True
    if len(_json(result).encode("utf-8")) > 20000:
        raise WatchError("The Watch definition exceeds its saved input allowance.")
    return result


def normalize_watch_source_filename(value: str) -> str:
    filename = _text(value, 255, "source filename", strip=False)
    if not filename.strip() or filename in {".", ".."} or any(char in filename for char in ("\x00", "/", "\\", ":")):
        raise WatchError("Invalid watch source filename.")
    return filename


class WatchesRepository:
    def __init__(self, connection: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn, self._lock = connection, lock
        self._clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC)

    def _transaction(self, work: Callable[[], Any]) -> Any:
        with self._lock, write_transaction(self._conn):
            return work()

    def _owner(self, user_id: str) -> None:
        if self._conn.execute(
            "SELECT 1 FROM app_users u WHERE u.user_id=? AND u.status='active' AND NOT EXISTS "
            "(SELECT 1 FROM account_deletion_requests d WHERE d.user_id=u.user_id)", (user_id,),
        ).fetchone() is None:
            raise WatchAccessError("Watch is unavailable.")

    def _load(self, watch_id: str, user_id: str | None = None) -> dict:
        row = self._conn.execute(
            "SELECT w.*,p.target_json,p.ends_at,p.summary_json FROM app_watches w "
            "LEFT JOIN app_watch_price_targets p USING(watch_id) WHERE w.watch_id=? AND (? IS NULL OR w.user_id=?)",
            (watch_id, user_id, user_id),
        ).fetchone()
        if row is None:
            raise WatchAccessError("Watch is unavailable.")
        record = dict(row)
        self._owner(record["user_id"])
        record["schedule"] = json.loads(record["schedule_json"])
        record["limits"] = json.loads(record["limits_json"])
        record["additional_urls"] = json.loads(record["additional_urls_json"])
        if record["target_json"]:
            record["price_target"] = json.loads(record["target_json"])
            record["price_summary"] = json.loads(record["summary_json"])
        return record

    def _project(self, user_id: str, project_id: str | None, *, private_required: bool = False) -> dict | None:
        if project_id is None:
            return None
        row = self._conn.execute(
            "SELECT name FROM app_projects WHERE user_id=? AND project_id=? AND private_required=?",
            (user_id, project_id, int(private_required)),
        ).fetchone()
        return {"id": project_id, "name": row["name"] if row else None, "available": row is not None,
                **({"private_required": True} if private_required else {})}

    def _require_project(self, user_id: str, project_id: str | None, *, private_required: bool | None = False) -> None:
        if private_required is None and project_id is not None:
            row = self._conn.execute(
                "SELECT private_required FROM app_projects WHERE user_id=? AND project_id=?", (user_id, project_id),
            ).fetchone()
            if row is None:
                raise WatchAccessError("Watch Project is unavailable.")
            private_required = bool(row["private_required"])
        project = self._project(user_id, project_id, private_required=bool(private_required))
        if project is not None and not project["available"]:
            raise WatchAccessError("Watch Project is unavailable.")

    def _public_run(self, record: dict, *, summary: bool = False) -> dict:
        definition = json.loads(record["definition_json"])
        missed = 0
        if definition.get("price_target"):
            missed = self._conn.execute(
                "SELECT missed_checks FROM app_watch_price_slots WHERE run_id=?", (record["run_id"],),
            ).fetchone()["missed_checks"]
        project_id = definition.pop("project_id", None)
        private_required = definition.get("private_required") is True
        if not private_required:
            definition.pop("private_required", None)
        rebaseline = definition.pop("rebaseline", False)
        definition["project"] = self._project(record["user_id"], project_id, private_required=private_required)
        result = {
            "id": record["run_id"],
            **({"missed_checks": missed} if missed else {}),
            "definition": definition,
            "rebaseline": rebaseline is True,
            **{key: record[key] for key in (
                "watch_id", "watch_revision", "status", "kind", "scheduled_at", "created_at",
                "updated_at", "completed_at", "attempts", "outcome", "error",
            )},
            "significant": None if record["significant"] is None else bool(record["significant"]),
            "report": "" if summary else record["report"],
            "diff": "" if summary else record["diff"],
        }
        if record["status"] == "completed" and definition.get("additional_urls"):
            result["source_results"] = [{"url": row["url"], "outcome": row["outcome"],
                "significant": None if row["significant"] is None else bool(row["significant"]),
                "report": "" if summary else row["report"], "diff": "" if summary else row["diff"]}
                for row in self._conn.execute(
                    "SELECT s.url,p.* FROM app_watch_page_results p JOIN app_watch_run_sources s "
                    "ON s.run_id=p.run_id AND s.source_index=p.source_index WHERE p.run_id=? ORDER BY p.source_index",
                    (record["run_id"],),
                ).fetchall()]
        return result

    def _public(self, record: dict, *, summary: bool = False) -> dict:
        latest = self._conn.execute(
            "SELECT * FROM app_watch_runs WHERE watch_id=? ORDER BY created_at DESC,rowid DESC LIMIT 1",
            (record["watch_id"],),
        ).fetchone()
        active = self._conn.execute(
            "SELECT run_id FROM app_watch_runs WHERE watch_id=? AND status IN ('queued','running')",
            (record["watch_id"],),
        ).fetchone()
        price = {}
        if target := record.get("price_target"):
            end = dt.datetime.fromisoformat(record["ends_at"])
            expired = self._clock() >= end
            price = {"price_target": target, "price_summary": {
                **record["price_summary"], "ends_at": record["ends_at"], "expired": expired,
            }}
            if expired:
                price["price_summary"]["missed_checks"] += self._interrupted_slots(
                    record, end - dt.timedelta(microseconds=1),
                )
            # Calls can arrive in the interval before the next scheduler poll.
            if expired or (record["next_run_at"] and dt.datetime.fromisoformat(record["next_run_at"]) >= end):
                record = {**record, "next_run_at": None, "enabled": record["enabled"] and not expired}
        return {
            "id": record["watch_id"],
            **price,
            **({"additional_urls": record["additional_urls"]} if record["additional_urls"] else {}),
            **({"private_required": True} if record["private_required"] else {}),
            **({"source_kind": "project_files"} if record["source_kind"] == "project_files" else {}),
            **({"source_filename": record["source_filename"]} if record["source_filename"] is not None else {}),
            **{key: record[key] for key in (
                "title", "url", "criterion", "revision", "created_at", "updated_at", "next_run_at",
            )},
            "schedule": record["schedule"], "enabled": bool(record["enabled"]),
            "project": self._project(record["user_id"], record["project_id"], private_required=bool(record["private_required"])),
            "active_run_id": active["run_id"] if active else None,
            "latest_run": self._public_run(dict(latest), summary=summary) if latest else None,
        }

    def _run(self, run_id: str) -> dict:
        row = self._conn.execute("SELECT * FROM app_watch_runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise WatchAccessError("Watch check is unavailable.")
        record = dict(row)
        self._owner(record["user_id"])
        return record

    def _internal(self, record: dict) -> dict:
        definition = json.loads(record["definition_json"])
        sources = self._source_baselines(record)
        return {
            **self._public_run(record), **definition,
            "id": record["run_id"], "run_id": record["run_id"],
            "baseline": (json.loads(record["baseline_json"]) if record["baseline_json"] else None)
                if definition.get("source_kind") == "project_files" else
                None if definition.get("additional_urls") else sources.get(definition.get("url")),
            **({"source_baselines": sources} if definition.get("source_kind", "public_page") == "public_page" else {}),
            "limits": json.loads(record["limits_json"]),
            **{key: record[key] for key in (
                "user_id", "lease_token", "lease_expires_at", "fence", "operations", "active_seconds",
            )},
        }

    def _lease(self, run_id: str, lease_token: str, fence: int, *, check_project: bool = True) -> dict:
        record = self._run(run_id)
        watch = self._load(record["watch_id"], record["user_id"])
        if (
            record["status"] != "running" or not lease_token or record["lease_token"] != lease_token
            or record["fence"] != fence or record["watch_revision"] != watch["revision"]
            or dt.datetime.fromisoformat(record["lease_expires_at"]) <= self._clock()
            or (watch["ends_at"] and dt.datetime.fromisoformat(watch["ends_at"]) <= self._clock())
        ):
            raise WatchConflictError("Watch check authority changed or expired.")
        if check_project:
            if self._conn.execute(
                "SELECT 1 FROM user_group_memberships WHERE user_id=? AND group_id='bots'", (record["user_id"],),
            ).fetchone():
                raise WatchAccessError("Watch account access is unavailable.")
            definition = json.loads(record["definition_json"])
            self._require_project(record["user_id"], definition.get("project_id"),
                                  private_required=definition.get("private_required") is True)
        return record

    def fence_execution(self, *, run_id: str, lease_token: str, fence: int) -> None:
        """Fence dispatch synchronously after the caller's final awaited read."""
        with self._lock:
            record = self._lease(run_id, lease_token, fence)
            self._account(record)
            self._budget(record)

    def _account(self, record: dict) -> None:
        if record["accounted_at"] is None:
            return
        start = dt.datetime.fromisoformat(record["accounted_at"])
        end = max(start, min(self._clock(), dt.datetime.fromisoformat(record["lease_expires_at"])))
        record["active_seconds"] += (end - start).total_seconds()
        record["accounted_at"] = _stamp(end)

    @staticmethod
    def _budget(record: dict) -> None:
        if record["active_seconds"] >= json.loads(record["limits_json"])["max_active_seconds"]:
            raise WatchLimitError("Watch active execution allowance exhausted.")

    @staticmethod
    def _clear_lease(record: dict) -> None:
        record.update(lease_token="", lease_expires_at=None, accounted_at=None)

    def _save_run(self, record: dict) -> None:
        keys = (
            "status", "attempts", "fence", "lease_token", "lease_expires_at", "accounted_at",
            "active_seconds", "operations", "available_at", "source_snapshot_id", "outcome",
            "significant", "report", "diff", "error", "completed_at", "limits_json",
        )
        record["updated_at"] = _stamp(self._clock())
        self._conn.execute(
            "UPDATE app_watch_runs SET status=?,attempts=?,fence=?,lease_token=?,lease_expires_at=?,"
            "accounted_at=?,active_seconds=?,operations=?,available_at=?,source_snapshot_id=?,outcome=?,"
            "significant=?,report=?,diff=?,error=?,completed_at=?,limits_json=?,updated_at=? WHERE run_id=?",
            (*[record[key] for key in (*keys, "updated_at")], record["run_id"]),
        )

    def _baseline(self, watch_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT s.record_json FROM app_watch_baselines b JOIN app_watch_snapshots s "
            "ON s.snapshot_id=b.snapshot_id WHERE b.watch_id=?", (watch_id,),
        ).fetchone()
        return json.loads(row["record_json"]) if row else None

    def _seed_page_baseline(self, watch: dict) -> None:
        if watch["source_kind"] != "public_page":
            return
        self._conn.execute(
            "INSERT OR IGNORE INTO app_watch_page_baselines (watch_id,url,snapshot_id) "
            "SELECT b.watch_id,?,b.snapshot_id FROM app_watch_baselines b JOIN app_watch_snapshots s "
            "ON s.snapshot_id=b.snapshot_id AND s.watch_id=b.watch_id WHERE b.watch_id=?",
            (watch["url"], watch["watch_id"]),
        )

    def _source_baselines(self, record: dict) -> dict:
        definition = json.loads(record["definition_json"])
        if definition.get("source_kind") == "project_files":
            return {}
        rows = self._conn.execute(
            "SELECT p.url,s.record_json FROM app_watch_run_sources p LEFT JOIN app_watch_snapshots s "
            "ON s.snapshot_id=p.baseline_snapshot_id AND s.watch_id=? WHERE p.run_id=? ORDER BY p.source_index",
            (record["watch_id"], record["run_id"]),
        ).fetchall()
        if rows:
            return {row["url"]: json.loads(row["record_json"]) for row in rows if row["record_json"] is not None}
        return {definition["url"]: json.loads(record["baseline_json"])} if record["baseline_json"] else {}

    def _sync_primary_baseline(self, watch: dict) -> None:
        baseline = self._conn.execute(
            "SELECT snapshot_id FROM app_watch_page_baselines WHERE watch_id=? AND url=?",
            (watch["watch_id"], watch["url"]),
        ).fetchone()
        if baseline:
            self._conn.execute(
                "INSERT INTO app_watch_baselines (watch_id,snapshot_id) VALUES (?,?) "
                "ON CONFLICT(watch_id) DO UPDATE SET snapshot_id=excluded.snapshot_id",
                (watch["watch_id"], baseline["snapshot_id"]),
            )
        else:
            self._conn.execute("DELETE FROM app_watch_baselines WHERE watch_id=?", (watch["watch_id"],))

    def _prune(self, watch_id: str) -> None:
        # Keep the open failure episode's exact run reachable until recovery.
        protected = self._conn.execute(
            "SELECT n.run_id FROM app_watch_notices n JOIN app_watches w ON w.failure_key=n.dedup_key "
            "WHERE w.watch_id=?", (watch_id,),
        ).fetchone()
        protected_id = protected["run_id"] if protected else ""
        active = bool(self._conn.execute(
            "SELECT 1 FROM app_watch_runs WHERE watch_id=? AND status IN ('queued','running')", (watch_id,),
        ).fetchone())
        # Routine hourly checks should not evict the only evidence behind
        # a price notification. Keep up to 50 alert receipts and their runs
        # independently of the visible 50-check history.
        self._conn.execute(
            "DELETE FROM app_watch_runs WHERE run_id IN (SELECT run_id FROM app_watch_runs "
            "WHERE watch_id=? AND run_id!=? AND status NOT IN ('queued','running') "
            "ORDER BY created_at DESC,rowid DESC LIMIT -1 OFFSET ?) "
            "AND run_id NOT IN (SELECT run_id FROM app_watch_notices WHERE watch_id=? AND dedup_key LIKE 'price:%' "
            "ORDER BY created_at DESC,rowid DESC LIMIT 50)",
            (watch_id, protected_id, 50 - int(active) - int(bool(protected_id)), watch_id),
        )
        self._conn.execute(
            "DELETE FROM app_watch_snapshots WHERE watch_id=? AND snapshot_id NOT IN "
            "(SELECT snapshot_id FROM app_watch_baselines) AND snapshot_id NOT IN "
            "(SELECT source_snapshot_id FROM app_watch_runs WHERE source_snapshot_id IS NOT NULL) AND snapshot_id NOT IN "
            "(SELECT snapshot_id FROM app_watch_page_baselines) AND snapshot_id NOT IN "
            "(SELECT snapshot_id FROM app_watch_page_results WHERE snapshot_id IS NOT NULL) AND snapshot_id NOT IN "
            "(SELECT baseline_snapshot_id FROM app_watch_run_sources WHERE baseline_snapshot_id IS NOT NULL)",
            (watch_id,),
        )

    def _enqueue(self, watch: dict, *, kind: str, scheduled_at: str, rebaseline: bool = False) -> str:
        run_id, now = str(uuid.uuid4()), _stamp(self._clock())
        definition = _definition(watch, rebaseline=rebaseline)
        source_filename = watch["source_filename"]
        # A reset skips comparison for this check. Completion replaces the
        # baseline atomically with the new snapshot, so failure keeps the old one.
        self._seed_page_baseline(watch)
        baseline = None if rebaseline or source_filename is not None or watch["additional_urls"] else self._baseline(watch["watch_id"])
        self._conn.execute(
            "INSERT INTO app_watch_runs (run_id,watch_id,user_id,watch_revision,definition_json,"
            "limits_json,baseline_json,kind,scheduled_at,status,available_at,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,'queued',?,?,?)",
            (run_id, watch["watch_id"], watch["user_id"], watch["revision"], _json(definition),
             _json(watch["limits"]), _json(baseline) if baseline else None, kind, scheduled_at, now, now, now),
        )
        if watch["source_kind"] == "public_page":
            if watch.get("price_target"):
                self._conn.execute(
                    "INSERT INTO app_watch_price_slots(run_id,covers_due,missed_checks) VALUES (?,?,?)",
                    (run_id, int(watch.get("covers_due", False)), watch.get("missed_checks", 0)),
                )
            for index, url in enumerate([watch["url"], *watch["additional_urls"]]):
                previous = None if rebaseline else self._conn.execute(
                    "SELECT snapshot_id FROM app_watch_page_baselines WHERE watch_id=? AND url=?", (watch["watch_id"], url),
                ).fetchone()
                self._conn.execute(
                    "INSERT INTO app_watch_run_sources (run_id,source_index,url,baseline_snapshot_id) VALUES (?,?,?,?)",
                    (run_id, index, url, previous["snapshot_id"] if previous else None),
                )
        self._prune(watch["watch_id"])
        return run_id

    async def create(
        self, *, user_id: str, title: str, schedule: dict, request_id: str,
        url: str | None = None, criterion: str | None = None, enabled: bool = True, limits: dict | None = None,
        max_per_user: int = 20, max_global: int = 200, project_id: str | None = None,
        source_kind: str = "public_page", source_filename: str | None = None,
        private_required: bool = False,
        additional_urls: Any = _UNSET,
        price_target: dict | None = None,
    ) -> dict:
        if type(private_required) is not bool:
            raise WatchError("Invalid watch privacy scope.")
        if private_required and (source_kind != "project_files" or source_filename is None or project_id is None):
            raise WatchError("Private watches require an explicit Project file name.")
        if price_target is not None:
            if source_kind != "public_page" or criterion is not None:
                raise WatchError("A price target requires public product pages and uses a fixed criterion.")
            price_target = _price_target(price_target)
            criterion = (f"Notify me of new, in-stock {price_target['product']} offers under "
                         f"{usd(price_target['under_cents'])} USD including shipping, then further price drops.")
        if source_kind == "project_files":
            if source_filename is not None:
                source_filename = normalize_watch_source_filename(source_filename)
                fixed_criterion = PROJECT_FILE_TEXT_CRITERION
            else:
                fixed_criterion = PROJECT_FILES_CRITERION
            if url is not None or criterion not in (None, fixed_criterion):
                raise WatchError("Project file watches use a fixed criterion and need no URL.")
            if project_id is None:
                raise WatchError("Project file watches require a Project.")
            criterion = fixed_criterion
        elif source_kind == "public_page":
            if source_filename is not None:
                raise WatchError("Select a Project file watch to choose a source filename.")
            url = normalize_watch_url(url)
            criterion = _text(criterion, 2000, "criterion")
        else:
            raise WatchError("Invalid watch source.")
        additional_urls = _additional_urls([] if additional_urls is _UNSET else additional_urls, url, source_kind)
        title, request_id = _text(title, 100, "title"), _text(request_id, 200, "request identity")
        schedule, limits = _schedule(schedule), _limits(limits)
        if type(enabled) is not bool:
            raise WatchError("Invalid watch enabled state.")
        _integer(max_per_user, 1, 20)
        _integer(max_global, 1, 200)
        if project_id is not None:
            project_id = _text(project_id, 300, "Project")
        _definition({"title": title, "url": url, "criterion": criterion, "schedule": schedule,
                     "project_id": project_id, "private_required": private_required, "additional_urls": additional_urls,
                     "source_kind": source_kind, "source_filename": source_filename,
                     "price_target": price_target}, rebaseline=True)
        # Keep pre-Project request identities replayable after migration.
        identity = [title, url, criterion, schedule, enabled]
        if project_id is not None:
            identity.append(project_id)
        if source_kind == "project_files":
            identity.append(source_kind)
        if source_filename is not None:
            identity.append(source_filename)
        if private_required:
            identity.append(True)
        if additional_urls:
            identity.append(additional_urls)
        if price_target:
            identity.append(price_target)
        digest = hashlib.sha256(_json(identity).encode()).hexdigest()

        def work() -> dict:
            self._owner(user_id)
            existing = self._conn.execute(
                "SELECT watch_id,request_digest FROM app_watches WHERE user_id=? AND request_id=?",
                (user_id, request_id),
            ).fetchone()
            if existing:
                if existing["request_digest"] != digest:
                    raise WatchConflictError("Request identity already used for another watch.")
                return self._public(self._load(existing["watch_id"], user_id))
            self._require_project(user_id, project_id, private_required=private_required)
            counts = self._conn.execute(
                "SELECT COUNT(*) AS total,COALESCE(SUM(user_id=?),0) AS owned FROM app_watches", (user_id,),
            ).fetchone()
            if counts["owned"] >= max_per_user or counts["total"] >= max_global:
                raise WatchLimitError("Watch capacity reached.")
            watch_id, now = str(uuid.uuid4()), self._clock()
            self._conn.execute(
                "INSERT INTO app_watches (watch_id,user_id,request_id,request_digest,title,url,criterion,"
                "schedule_json,limits_json,enabled,next_run_at,created_at,updated_at,project_id,source_kind,source_filename,private_required,additional_urls_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (watch_id, user_id, request_id, digest, title, url, criterion, _json(schedule), _json(limits),
                 int(enabled), _stamp(next_occurrence(schedule, now)) if enabled else None,
                 _stamp(now), _stamp(now), project_id, source_kind, source_filename, int(private_required), _json(additional_urls)),
            )
            if price_target:
                end = now + dt.timedelta(days=price_target["duration_days"])
                self._conn.execute(
                    "INSERT INTO app_watch_price_targets(watch_id,target_json,ends_at,summary_json) VALUES (?,?,?,?)",
                    (watch_id, _json(price_target), _stamp(end), _json(initial_summary([url, *additional_urls]))),
                )
            return self._public(self._load(watch_id, user_id))

        return await asyncio.to_thread(self._transaction, work)

    async def list(self, *, user_id: str, limit: int = 20, project_id: str | None = None) -> list[dict]:
        _integer(limit, 1, 20)
        if project_id is not None:
            project_id = _text(project_id, 300, "Project")

        def work() -> list[dict]:
            with self._lock:
                self._owner(user_id)
                self._require_project(user_id, project_id, private_required=None)
                return [self._public(self._load(row["watch_id"], user_id), summary=True) for row in
                        self._conn.execute(
                            "SELECT watch_id FROM app_watches WHERE user_id=? AND (? IS NULL OR project_id=?) "
                            "ORDER BY created_at DESC,watch_id LIMIT ?", (user_id, project_id, project_id, limit),
                        ).fetchall()]
        return await asyncio.to_thread(work)

    async def get(self, *, user_id: str, watch_id: str) -> dict:
        def work() -> dict:
            with self._lock:
                return self._public(self._load(watch_id, user_id))
        return await asyncio.to_thread(work)

    def rebaseline_response(self, *, user_id: str, watch: dict) -> dict:
        """Return the committed reset and current check state under the same fence."""
        with self._lock:
            # A worker can claim or finish the check between enqueue and the
            # route resuming. Refresh its state, but fence changes to the watch.
            self.fence_response(user_id=user_id, watches=[{**watch, "latest_run": None}])
            return self._public(self._load(watch["id"], user_id))

    async def update(
        self, *, user_id: str, watch_id: str, expected_revision: int,
        title: Any = _UNSET, url: Any = _UNSET, criterion: Any = _UNSET,
        schedule: Any = _UNSET, enabled: Any = _UNSET, limits: dict | None = None,
        project_id: Any = _UNSET, additional_urls: Any = _UNSET,
        price_target: Any = _UNSET,
    ) -> dict:
        _integer(expected_revision, 1, 2**63 - 1)
        changes = {}
        for key, value, maximum in (("title", title, 100), ("criterion", criterion, 2000)):
            if value is not _UNSET:
                changes[key] = _text(value, maximum, key)
        if url is not _UNSET:
            changes["url"] = normalize_watch_url(url)
        if schedule is not _UNSET:
            changes["schedule"] = _schedule(schedule)
        if enabled is not _UNSET:
            if type(enabled) is not bool:
                raise WatchError("Invalid watch enabled state.")
            changes["enabled"] = enabled
        if limits is not None:
            changes["limits"] = _limits(limits)
        if project_id is not _UNSET:
            changes["project_id"] = None if project_id is None else _text(project_id, 300, "Project")

        def work() -> dict:
            record = self._load(watch_id, user_id)
            if record["revision"] != expected_revision:
                raise WatchConflictError("Watch changed. Refresh before trying again.")
            self._seed_page_baseline(record)
            selected_urls = _additional_urls(
                record["additional_urls"] if additional_urls is _UNSET else additional_urls,
                changes.get("url", record["url"]), record["source_kind"],
            )
            old_urls = [record["url"], *record["additional_urls"]]
            if price_target is not _UNSET:
                requested = None if price_target is None else _price_target(price_target)
                if requested != record.get("price_target"):
                    raise WatchError("Create a new watch to change the price target.")
            if record.get("price_target"):
                if self._clock() >= dt.datetime.fromisoformat(record["ends_at"]):
                    raise WatchConflictError("This price watch has ended.")
                if ([changes.get("url", record["url"]), *selected_urls] != old_urls
                        or changes.get("criterion", record["criterion"]) != record["criterion"]):
                    raise WatchError("Create a new price watch to change the product pages or target.")
            if record["source_kind"] == "project_files":
                if "url" in changes or changes.get("criterion", record["criterion"]) != record["criterion"]:
                    raise WatchError("Project file watches use a fixed criterion and need no URL.")
                if changes.get("project_id", record["project_id"]) != record["project_id"]:
                    raise WatchError("A Project file watch stays with its original Project.")
            old_schedule, old_enabled = record["schedule"], record["enabled"]
            if record.get("price_target"):
                rescheduling = changes.get("schedule", old_schedule) != old_schedule or not changes.get("enabled", old_enabled)
                skipped = self._interrupted_slots(record, self._clock() if rescheduling else None)
                if skipped:
                    record["price_summary"]["missed_checks"] += skipped
                    self._save_price_summary(record)
            record.update(changes)
            record["additional_urls"] = selected_urls
            _definition(record, rebaseline=True)
            if record["enabled"] or "project_id" in changes:
                self._require_project(user_id, record["project_id"], private_required=bool(record["private_required"]))
            if record["source_kind"] == "public_page" and [record["url"], *selected_urls] != old_urls:
                self._conn.execute(
                    "DELETE FROM app_watch_page_baselines WHERE watch_id=? AND url NOT IN (SELECT value FROM json_each(?))",
                    (watch_id, _json([record["url"], *selected_urls])),
                )
                self._sync_primary_baseline(record)
                record["failure_key"] = ""
            if not record["enabled"]:
                record["next_run_at"] = None
            elif not old_enabled or old_schedule != record["schedule"]:
                record["next_run_at"] = _stamp(next_occurrence(record["schedule"], self._clock()))
            self._conn.execute(
                "UPDATE app_watch_runs SET status='cancelled',fence=fence+1,lease_token='',"
                "lease_expires_at=NULL,accounted_at=NULL,completed_at=?,updated_at=? "
                "WHERE watch_id=? AND status IN ('queued','running')",
                (_stamp(self._clock()), _stamp(self._clock()), watch_id),
            )
            self._conn.execute(
                "UPDATE app_watches SET title=?,url=?,criterion=?,schedule_json=?,limits_json=?,enabled=?,"
                "revision=revision+1,next_run_at=?,failure_key=?,updated_at=?,project_id=?,additional_urls_json=? WHERE watch_id=?",
                (record["title"], record["url"], record["criterion"], _json(record["schedule"]),
                 _json(record["limits"]), int(record["enabled"]), record["next_run_at"], record["failure_key"],
                 _stamp(self._clock()), record["project_id"], _json(selected_urls), watch_id),
            )
            return self._public(self._load(watch_id, user_id))
        return await asyncio.to_thread(self._transaction, work)

    async def delete(self, *, user_id: str, watch_id: str, expected_revision: int) -> bool:
        _integer(expected_revision, 1, 2**63 - 1)

        def work() -> bool:
            record = self._load(watch_id, user_id)
            if record["revision"] != expected_revision:
                raise WatchConflictError("Watch changed. Refresh before trying again.")
            self._conn.execute("DELETE FROM app_watches WHERE watch_id=?", (watch_id,))
            return True
        return await asyncio.to_thread(self._transaction, work)

    async def run_now(
        self, *, user_id: str, watch_id: str, expected_revision: int, rebaseline: bool = False,
    ) -> dict:
        _integer(expected_revision, 1, 2**63 - 1)
        if type(rebaseline) is not bool:
            raise WatchError("Invalid watch baseline action.")

        def work() -> dict:
            watch = self._load(watch_id, user_id)
            if watch["revision"] != expected_revision:
                raise WatchConflictError("Watch changed. Refresh before trying again.")
            if watch.get("price_target"):
                if self._clock() >= dt.datetime.fromisoformat(watch["ends_at"]):
                    raise WatchConflictError("This price watch has ended.")
                if rebaseline:
                    raise WatchError("Price watches retain the last confirmed price.")
            self._require_project(user_id, watch["project_id"], private_required=bool(watch["private_required"]))
            active = self._conn.execute(
                "SELECT 1 FROM app_watch_runs WHERE watch_id=? AND status IN ('queued','running')", (watch_id,),
            ).fetchone()
            if active:
                if rebaseline:
                    raise WatchConflictError("Wait for the current watch check to finish before resetting its baseline.")
                return self._public(watch)

            stamp = _stamp(self._clock())
            if rebaseline:
                # A retry with the same expected revision cannot queue a second
                # reset, even after the first check has finished.
                watch.update(revision=watch["revision"] + 1, updated_at=stamp)
                self._conn.execute(
                    "UPDATE app_watches SET revision=?,updated_at=? WHERE watch_id=?",
                    (watch["revision"], stamp, watch_id),
                )
            # Microsecond identity also permits deliberate repeated runs with a frozen clock.
            while self._conn.execute(
                "SELECT 1 FROM app_watch_runs WHERE watch_id=? AND watch_revision=? "
                "AND scheduled_at=? AND kind='manual'", (watch_id, watch["revision"], stamp),
            ).fetchone():
                stamp = _stamp(dt.datetime.fromisoformat(stamp) + dt.timedelta(microseconds=1))
            if watch.get("price_target"):
                # A manual observation also covers the latest due slot.
                self._advance_price_schedule(watch, self._clock())
            self._enqueue(watch, kind="manual", scheduled_at=stamp, rebaseline=rebaseline)
            return self._public(self._load(watch_id, user_id))
        return await asyncio.to_thread(self._transaction, work)

    def _save_price_summary(self, watch: dict) -> None:
        self._conn.execute(
            "UPDATE app_watch_price_targets SET summary_json=? WHERE watch_id=?",
            (_json(watch["price_summary"]), watch["watch_id"]),
        )

    def _interrupted_slots(self, watch: dict, through: dt.datetime | None) -> int:
        """Count a revoked check once, including any unqueued slots being retired."""
        row = self._conn.execute(
            "SELECT covers_due FROM app_watch_price_slots JOIN app_watch_runs USING(run_id) "
            "WHERE watch_id=? AND status IN ('queued','running')", (watch["watch_id"],),
        ).fetchone()
        missed = row["covers_due"] if row else 0
        if through and watch["enabled"] and watch["next_run_at"]:
            missed += due_count(watch["schedule"], dt.datetime.fromisoformat(watch["next_run_at"]), through)
        return missed

    def _advance_price_schedule(self, watch: dict, now: dt.datetime, *, run_id: str | None = None) -> None:
        if not watch["enabled"] or not watch["next_run_at"]:
            return
        due = dt.datetime.fromisoformat(watch["next_run_at"])
        if due > now:
            return
        # Take one current observation. Never claim evidence for missed prices.
        slots = due_count(watch["schedule"], due, now)
        if run_id:
            # A manual check queued before a due time may cover that slot.
            # A retry of a scheduled check already occupies one slot.
            row = self._conn.execute(
                "SELECT covers_due FROM app_watch_price_slots WHERE run_id=?", (run_id,),
            ).fetchone()
            missed = slots - (1 - row["covers_due"])
            self._conn.execute(
                "UPDATE app_watch_price_slots SET covers_due=1,missed_checks=missed_checks+? WHERE run_id=?",
                (missed, run_id),
            )
        else:
            watch["covers_due"] = True
            missed = slots - 1
        if missed:
            watch["missed_checks"] = missed
            watch["price_summary"]["missed_checks"] += missed
            self._save_price_summary(watch)
        self._conn.execute(
            "UPDATE app_watches SET next_run_at=? WHERE watch_id=?",
            (_stamp(next_occurrence(watch["schedule"], now, anchor=due)), watch["watch_id"]),
        )

    def _expire_price_watches(self, now: dt.datetime) -> None:
        stamp = _stamp(now)
        expired = self._conn.execute(
            "SELECT p.watch_id FROM app_watch_price_targets p JOIN app_watches w USING(watch_id) "
            "JOIN app_users u ON u.user_id=w.user_id WHERE p.ends_at<=? AND u.status='active' "
            "AND NOT EXISTS (SELECT 1 FROM account_deletion_requests d WHERE d.user_id=w.user_id) "
            "AND (w.enabled=1 OR EXISTS (SELECT 1 FROM app_watch_runs r WHERE r.watch_id=p.watch_id "
            "AND r.status IN ('queued','running')))", (stamp,),
        ).fetchall()
        for row in expired:
            watch_id = row["watch_id"]
            watch = self._load(watch_id)
            watch["price_summary"]["missed_checks"] += self._interrupted_slots(
                watch, dt.datetime.fromisoformat(watch["ends_at"]) - dt.timedelta(microseconds=1),
            )
            self._conn.execute(
                "UPDATE app_watch_runs SET status='cancelled',fence=fence+1,lease_token='',lease_expires_at=NULL,"
                "accounted_at=NULL,error='The price watch ended before this check finished.',completed_at=?,updated_at=? "
                "WHERE watch_id=? AND status IN ('queued','running')", (stamp, stamp, watch_id),
            )
            self._save_price_summary(watch)
            self._conn.execute(
                "UPDATE app_watches SET enabled=0,next_run_at=NULL,revision=revision+1,updated_at=? WHERE watch_id=?",
                (stamp, watch_id),
            )

    def _schedule_due(self) -> None:
        now = self._clock()
        self._expire_price_watches(now)
        for row in self._conn.execute(
            "SELECT w.watch_id FROM app_watches w JOIN app_users u ON u.user_id=w.user_id "
            "WHERE w.enabled=1 AND w.next_run_at<=? AND u.status='active' AND NOT EXISTS "
            "(SELECT 1 FROM account_deletion_requests d WHERE d.user_id=w.user_id) AND NOT EXISTS "
            "(SELECT 1 FROM app_watch_runs r WHERE r.watch_id=w.watch_id AND r.status IN ('queued','running')) "
            "ORDER BY w.next_run_at,w.watch_id LIMIT 200", (_stamp(now),),
        ).fetchall():
            watch = self._load(row["watch_id"])
            due = dt.datetime.fromisoformat(watch["next_run_at"])
            if watch.get("price_target"):
                self._advance_price_schedule(watch, now)
                self._enqueue(watch, kind="catchup" if watch.get("missed_checks") else "scheduled", scheduled_at=_stamp(due))
                continue
            # Normal polling jitter is scheduled; a missed following occurrence is catch-up.
            following = next_occurrence(watch["schedule"], due, anchor=due)
            self._enqueue(watch, kind="catchup" if following <= now else "scheduled", scheduled_at=_stamp(due))
            self._conn.execute(
                "UPDATE app_watches SET next_run_at=? WHERE watch_id=?",
                (_stamp(next_occurrence(watch["schedule"], now, anchor=due)), watch["watch_id"]),
            )

    def _pause_unavailable_projects(self) -> None:
        """Retain saved history while revoking every queued or running check."""
        now = _stamp(self._clock())
        self._conn.execute(
            "UPDATE app_watch_runs SET status='cancelled',fence=fence+1,lease_token='',lease_expires_at=NULL,"
            "accounted_at=NULL,error='Watch Project is unavailable.',completed_at=?,updated_at=? "
            "WHERE status IN ('queued','running') AND watch_id IN (SELECT watch_id FROM app_watches "
            "WHERE project_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM app_projects p "
            "WHERE p.project_id=app_watches.project_id AND p.user_id=app_watches.user_id "
            "AND p.private_required=app_watches.private_required))",
            (now, now),
        )
        self._conn.execute(
            "UPDATE app_watches SET enabled=0,next_run_at=NULL,revision=revision+1,updated_at=? "
            "WHERE project_id IS NOT NULL AND NOT EXISTS (SELECT 1 FROM app_projects p "
            "WHERE p.project_id=app_watches.project_id AND p.user_id=app_watches.user_id "
            "AND p.private_required=app_watches.private_required) "
            "AND (enabled=1 OR next_run_at IS NOT NULL)", (now,),
        )

    def _notice(self, record: dict, *, kind: str, body: str, dedup_key: str) -> None:
        definition = json.loads(record["definition_json"])
        private_required = definition.get("private_required") is True
        title = "Private file watch" if private_required else definition["title"]
        if private_required:
            body = "The saved Private file text changed." if kind == "change" else "The Private file watch could not finish this check."
        self._conn.execute(
            "INSERT OR IGNORE INTO app_watch_notices (notice_id,user_id,watch_id,run_id,dedup_key,kind,"
            "title,body,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), record["user_id"], record["watch_id"], record["run_id"], dedup_key,
             kind, title, body, _stamp(self._clock())),
        )

    def _final_failure(self, record: dict, error: str) -> None:
        record.update(status="failed", error=error, completed_at=_stamp(self._clock()))
        self._clear_lease(record)
        self._save_run(record)
        watch = self._load(record["watch_id"])
        if watch.get("price_target"):
            watch["price_summary"]["checks"] += 1
            for store in watch["price_summary"]["stores"]:
                record_gap(store, error[:300])
            self._save_price_summary(watch)
        if not watch["failure_key"]:
            key = "failure:" + record["run_id"]
            self._notice(record, kind="failure", body=error, dedup_key=key)
            self._conn.execute("UPDATE app_watches SET failure_key=? WHERE watch_id=?", (key, watch["watch_id"]))

    async def claim(
        self, *, lease_seconds: int = 60, max_attempts: int = 3, limits: dict | None = None,
    ) -> dict | None:
        _integer(lease_seconds, 1, 3600)
        _integer(max_attempts, 1, 3)
        current_limits = _limits(limits) if limits is not None else None

        def work() -> dict | None:
            self._pause_unavailable_projects()
            self._schedule_due()
            now = self._clock()
            rows = self._conn.execute(
                "SELECT r.* FROM app_watch_runs r JOIN app_users u ON u.user_id=r.user_id "
                "WHERE u.status='active' AND NOT EXISTS (SELECT 1 FROM account_deletion_requests d "
                "WHERE d.user_id=r.user_id) AND ((r.status='queued' AND r.available_at<=?) OR "
                "(r.status='running' AND r.lease_expires_at<=?)) AND NOT EXISTS "
                "(SELECT 1 FROM app_watch_runs other WHERE other.user_id=r.user_id "
                "AND other.status='running' AND other.run_id!=r.run_id) AND NOT EXISTS "
                "(SELECT 1 FROM app_agent_tasks a WHERE a.user_id=r.user_id AND a.status='running') "
                "ORDER BY r.created_at,r.run_id LIMIT 200", (_stamp(now), _stamp(now)),
            ).fetchall()
            for row in rows:
                record = dict(row)
                if "price_target" in json.loads(record["definition_json"]):
                    # A worker can be busy with a different assignment for longer
                    # than the interval. Coalesce that wait before starting I/O.
                    self._advance_price_schedule(self._load(record["watch_id"]), now, run_id=record["run_id"])
                self._account(record)
                if current_limits:
                    saved = json.loads(record["limits_json"])
                    record["limits_json"] = _json({key: min(saved[key], current_limits[key]) for key in saved})
                effective = json.loads(record["limits_json"])
                if (record["attempts"] >= max_attempts or record["operations"] >= effective["max_operations"]
                        or record["active_seconds"] >= effective["max_active_seconds"]):
                    self._final_failure(record, "Watch execution allowance exhausted.")
                    continue
                record.update(
                    status="running", attempts=record["attempts"] + 1, fence=record["fence"] + 1,
                    lease_token=secrets.token_urlsafe(32),
                    lease_expires_at=_stamp(now + dt.timedelta(seconds=lease_seconds)),
                    accounted_at=_stamp(now), error="",
                )
                self._save_run(record)
                return self._internal(record)
            return None
        return await asyncio.to_thread(self._transaction, work)

    claim_next = claim

    async def validate_lease(self, *, run_id: str, lease_token: str, fence: int) -> bool:
        def work() -> bool:
            with self._lock:
                record = self._lease(run_id, lease_token, fence)
                self._account(record)
                self._budget(record)
                return True
        return await asyncio.to_thread(work)

    authorize = validate_lease

    async def heartbeat(
        self, *, run_id: str, lease_token: str, fence: int, lease_seconds: int = 60,
    ) -> dict:
        _integer(lease_seconds, 1, 3600)

        def work() -> dict:
            record = self._lease(run_id, lease_token, fence)
            self._account(record)
            self._budget(record)
            record["lease_expires_at"] = _stamp(max(
                dt.datetime.fromisoformat(record["lease_expires_at"]),
                self._clock() + dt.timedelta(seconds=lease_seconds),
            ))
            self._save_run(record)
            return self._internal(record)
        return await asyncio.to_thread(self._transaction, work)

    async def reserve_operation(
        self, *, run_id: str, lease_token: str, fence: int, kind: str, source_index: int = 0,
    ) -> str:
        if kind not in {"fetch", "model"}:
            raise WatchError("Invalid watch operation.")
        _integer(source_index, 0, WATCH_PAGE_MAX_SOURCES - 1)

        def work() -> str:
            record = self._lease(run_id, lease_token, fence)
            definition = json.loads(record["definition_json"])
            if definition.get("source_kind") == "project_files":
                raise WatchError("Project file checks use local reads.")
            if definition.get("price_target") and kind != "fetch":
                raise WatchError("Price watches use only public page fetches.")
            if source_index >= 1 + len(definition.get("additional_urls", [])):
                raise WatchError("Watch source index is unavailable.")
            self._account(record)
            self._budget(record)
            if record["operations"] >= json.loads(record["limits_json"])["max_operations"]:
                raise WatchLimitError("Watch operation allowance exhausted.")
            operation_id = str(uuid.uuid4())
            self._conn.execute(
                "INSERT INTO app_watch_operations (operation_id,run_id,fence,kind,status,created_at,source_index) "
                "VALUES (?,?,?,?,'reserved',?,?)", (operation_id, run_id, fence, kind, _stamp(self._clock()), source_index),
            )
            record["operations"] += 1
            self._save_run(record)
            return operation_id
        return await asyncio.to_thread(self._transaction, work)

    def _commit_snapshot(
        self, record: dict, snapshot: dict, *, outcome: str, significant: bool | None, report: str, diff: str,
    ) -> dict:
        run_id, watch_id, now = record["run_id"], record["watch_id"], _stamp(self._clock())
        self._conn.execute(
            "INSERT INTO app_watch_snapshots (snapshot_id,watch_id,record_json,created_at) VALUES (?,?,?,?)",
            (run_id, watch_id, _json({**snapshot, "run_id": run_id}), now),
        )
        self._conn.execute(
            "INSERT INTO app_watch_baselines (watch_id,snapshot_id) VALUES (?,?) "
            "ON CONFLICT(watch_id) DO UPDATE SET snapshot_id=excluded.snapshot_id", (watch_id, run_id),
        )
        definition = json.loads(record["definition_json"])
        if definition.get("source_kind", "public_page") == "public_page":
            self._conn.execute(
                "INSERT INTO app_watch_page_baselines (watch_id,url,snapshot_id) VALUES (?,?,?) "
                "ON CONFLICT(watch_id,url) DO UPDATE SET snapshot_id=excluded.snapshot_id",
                (watch_id, definition["url"], run_id),
            )
        record.update(status="completed", outcome=outcome,
                      significant=None if significant is None else int(significant),
                      report=report, diff=diff, error="", completed_at=now, source_snapshot_id=run_id)
        self._clear_lease(record)
        self._save_run(record)
        self._conn.execute(
            "UPDATE app_watch_operations SET status='committed',committed_at=? WHERE run_id=? AND fence=?",
            (now, run_id, record["fence"]),
        )
        self._conn.execute("UPDATE app_watches SET failure_key='' WHERE watch_id=?", (watch_id,))
        if significant:
            self._notice(record, kind="change", body=report, dedup_key="change:" + run_id)
        self._prune(watch_id)
        return self._public_run(record)

    async def complete(
        self, *, run_id: str, lease_token: str, fence: int, outcome: str, significant: bool | None,
        report: str, diff: str, text: str, sha256: str, extraction_version: str, final_url: str,
    ) -> dict:
        text = _bytes_text(text, WATCH_SOURCE_MAX_BYTES, "source text")
        report, diff = _bytes_text(report, 16000, "report", empty=True), _bytes_text(diff, 16000, "diff", empty=True)
        extraction_version = _text(extraction_version, 100, "extraction version")
        final_url = normalize_watch_url(final_url)
        if sha256 != hashlib.sha256(text.encode()).hexdigest():
            raise WatchError("Watch source digest does not match its text.")
        if outcome not in {"baseline", "unchanged", "changed"} or type(significant) not in {bool, type(None)}:
            raise WatchError("Invalid watch comparison result.")
        if outcome == "changed":
            if type(significant) is not bool or not report.strip() or not diff.strip():
                raise WatchError("Changed checks need a judgment and a comparison report.")
        elif significant is not None or diff:
            raise WatchError("Baseline and unchanged checks have no significance judgment or diff.")

        def work() -> dict:
            record = self._lease(run_id, lease_token, fence)
            definition = json.loads(record["definition_json"])
            if definition.get("source_kind") == "project_files":
                raise WatchError("Project file checks cannot publish public page text.")
            if definition.get("price_target"):
                raise WatchError("Complete the price observations for this watch.")
            if definition.get("additional_urls"):
                raise WatchError("Complete every declared Watch page together.")
            self._account(record)
            self._budget(record)
            baseline = json.loads(record["baseline_json"]) if record["baseline_json"] else None
            compatible = baseline is not None and baseline["final_url"] == final_url and baseline[
                "extraction_version"
            ] == extraction_version
            expected = "baseline" if not compatible else "unchanged" if baseline["sha256"] == sha256 else "changed"
            if expected != outcome:
                raise WatchConflictError("Watch comparison does not match its saved baseline.")
            reserved = {row["kind"] for row in self._conn.execute(
                "SELECT kind FROM app_watch_operations WHERE run_id=? AND fence=? AND status='reserved'",
                (run_id, fence),
            ).fetchall()}
            if "fetch" not in reserved or (outcome == "changed" and "model" not in reserved):
                raise WatchConflictError("Reserve watch operations before committing their result.")
            snapshot = {"text": text, "sha256": sha256, "final_url": final_url,
                        "extraction_version": extraction_version}
            return self._commit_snapshot(
                record, snapshot, outcome=outcome, significant=significant, report=report, diff=diff,
            )
        return await asyncio.to_thread(self._transaction, work)

    async def complete_pages(self, *, run_id: str, lease_token: str, fence: int, results: list[dict]) -> dict:
        """Commit each usable page and its baseline together, preserving failed sources."""
        if not isinstance(results, list) or not 2 <= len(results) <= WATCH_PAGE_MAX_SOURCES:
            raise WatchError("Complete the declared Watch pages together.")
        pages = []
        success_keys = {"url", "outcome", "significant", "report", "diff", "text", "sha256", "extraction_version", "final_url"}
        for result in results:
            if not isinstance(result, dict):
                raise WatchError("Invalid Watch page result.")
            if set(result) == {"url", "error"}:
                pages.append({"url": normalize_watch_url(result["url"]), "outcome": "failed", "significant": None,
                              "report": _text(result["error"], 2000, "page error"), "diff": ""})
                continue
            if set(result) != success_keys:
                raise WatchError("Invalid Watch page result.")
            page = dict(result)
            page["url"], page["final_url"] = normalize_watch_url(page["url"]), normalize_watch_url(page["final_url"])
            page["text"] = _bytes_text(page["text"], WATCH_SOURCE_MAX_BYTES, "source text")
            page["report"] = _bytes_text(page["report"], 16000, "report", empty=True)
            page["diff"] = _bytes_text(page["diff"], 16000, "diff", empty=True)
            page["extraction_version"] = _text(page["extraction_version"], 100, "extraction version")
            if page["sha256"] != hashlib.sha256(page["text"].encode("utf-8")).hexdigest():
                raise WatchError("Watch source digest does not match its text.")
            if page["outcome"] not in {"baseline", "unchanged", "changed"} or type(page["significant"]) not in {bool, type(None)}:
                raise WatchError("Invalid Watch page comparison.")
            if page["outcome"] == "changed":
                if type(page["significant"]) is not bool or not page["report"].strip() or not page["diff"].strip():
                    raise WatchError("Changed pages need a judgment and complete comparison.")
            elif page["significant"] is not None or page["diff"]:
                raise WatchError("Baseline and unchanged pages have no judgment or diff.")
            pages.append(page)
        if all(page["outcome"] == "failed" for page in pages):
            raise WatchError("No watched page could be checked successfully.")

        def work() -> dict:
            record = self._lease(run_id, lease_token, fence)
            self._account(record)
            self._budget(record)
            definition = json.loads(record["definition_json"])
            urls = [definition.get("url"), *definition.get("additional_urls", [])]
            if definition.get("price_target"):
                raise WatchError("Complete the price observations for this watch.")
            if definition.get("source_kind", "public_page") != "public_page" or len(urls) < 2 or urls != [page["url"] for page in pages]:
                raise WatchConflictError("Watch page results do not match its frozen sources.")
            baselines = self._source_baselines(record)
            receipts = {(row["source_index"], row["kind"]) for row in self._conn.execute(
                "SELECT source_index,kind FROM app_watch_operations WHERE run_id=? AND fence=? AND status='reserved'",
                (run_id, fence),
            ).fetchall()}
            now, first_snapshot = _stamp(self._clock()), None
            for index, page in enumerate(pages):
                snapshot_id = None
                if page["outcome"] != "failed":
                    baseline = baselines.get(page["url"])
                    compatible = baseline is not None and baseline["final_url"] == page["final_url"] and baseline["extraction_version"] == page["extraction_version"]
                    expected = "baseline" if not compatible else "unchanged" if baseline["sha256"] == page["sha256"] else "changed"
                    if expected != page["outcome"]:
                        raise WatchConflictError("A Watch page comparison does not match its frozen baseline.")
                    if (index, "fetch") not in receipts or (page["outcome"] == "changed" and (index, "model") not in receipts):
                        raise WatchConflictError("Reserve operations for each Watch page before committing it.")
                    snapshot_id = run_id if index == 0 else f"{run_id}:{index}"
                    snapshot = {key: page[key] for key in ("text", "sha256", "final_url", "extraction_version")}
                    self._conn.execute(
                        "INSERT INTO app_watch_snapshots (snapshot_id,watch_id,record_json,created_at) VALUES (?,?,?,?)",
                        (snapshot_id, record["watch_id"], _json({**snapshot, "run_id": run_id, "source_index": index}), now),
                    )
                    self._conn.execute(
                        "INSERT INTO app_watch_page_baselines (watch_id,url,snapshot_id) VALUES (?,?,?) "
                        "ON CONFLICT(watch_id,url) DO UPDATE SET snapshot_id=excluded.snapshot_id",
                        (record["watch_id"], page["url"], snapshot_id),
                    )
                    first_snapshot = first_snapshot or snapshot_id
                self._conn.execute(
                    "INSERT INTO app_watch_page_results (run_id,source_index,snapshot_id,outcome,significant,report,diff) "
                    "VALUES (?,?,?,?,?,?,?)", (run_id, index, snapshot_id, page["outcome"],
                        None if page["significant"] is None else int(page["significant"]), page["report"], page["diff"]),
                )
            watch = self._load(record["watch_id"], record["user_id"])
            self._sync_primary_baseline(watch)
            counts = {kind: sum(page["outcome"] == kind for page in pages) for kind in ("baseline", "unchanged", "changed", "failed")}
            outcome = None if counts["failed"] else "changed" if counts["changed"] else "baseline" if counts["baseline"] else "unchanged"
            significant = any(page["significant"] is True for page in pages) if counts["changed"] else None
            report = (f"Checked {len(pages) - counts['failed']} of {len(pages)} pages. "
                      f"Baselines: {counts['baseline']}. Unchanged: {counts['unchanged']}. "
                      f"Changed: {counts['changed']}. Failed: {counts['failed']}.")
            record.update(status="completed", outcome=outcome, significant=None if significant is None else int(significant),
                          report=report, diff="", error="Some watched pages could not be checked." if counts["failed"] else "",
                          completed_at=now, source_snapshot_id=first_snapshot)
            self._clear_lease(record)
            self._save_run(record)
            self._conn.execute("UPDATE app_watch_operations SET status='committed',committed_at=? WHERE run_id=? AND fence=?", (now, run_id, fence))
            if significant:
                self._notice(record, kind="change", body=report, dedup_key="change:" + run_id)
            if counts["failed"]:
                if not watch["failure_key"]:
                    key = "failure:" + run_id
                    self._notice(record, kind="failure", body="Some watched pages could not be checked.", dedup_key=key)
                    self._conn.execute("UPDATE app_watches SET failure_key=? WHERE watch_id=?", (key, record["watch_id"]))
            else:
                self._conn.execute("UPDATE app_watches SET failure_key='' WHERE watch_id=?", (record["watch_id"],))
            self._prune(record["watch_id"])
            return self._public_run(record)

        return await asyncio.to_thread(self._transaction, work)

    async def complete_prices(self, *, run_id: str, lease_token: str, fence: int, results: list[dict]) -> dict:
        """Commit all store observations, coverage and any in-app alert together."""
        def work() -> dict:
            record = self._lease(run_id, lease_token, fence)
            self._account(record)
            self._budget(record)
            watch = self._load(record["watch_id"], record["user_id"])
            definition = json.loads(record["definition_json"])
            target = watch.get("price_target")
            urls = [watch["url"], *watch["additional_urls"]]
            if (not target or definition.get("price_target") != target or not isinstance(results, list)
                    or len(results) != len(urls) or any(not isinstance(page, dict) for page in results)
                    or urls != [page.get("url") for page in results]):
                raise WatchConflictError("Price observations do not match the approved stores.")
            receipts = {row["source_index"] for row in self._conn.execute(
                "SELECT source_index FROM app_watch_operations WHERE run_id=? AND fence=? "
                "AND kind='fetch' AND status='reserved'", (run_id, fence),
            )}
            now, summary = _stamp(self._clock()), watch["price_summary"]
            alerts, reports = [], []
            gaps = 0
            for index, (store, page) in enumerate(zip(summary["stores"], results, strict=True)):
                snapshot_id, alert = None, False
                if page.keys() == {"url", "error"}:
                    report = _text(page["error"], 300, "price check failure")
                    record_gap(store, report)
                else:
                    if page.keys() != {"url", "offer", "final_url"} or index not in receipts:
                        raise WatchConflictError("Each price observation requires a completed store fetch.")
                    final_url = normalize_watch_url(page["final_url"])
                    if parse_public_url(final_url).host != parse_public_url(store["url"]).host:
                        raise WatchConflictError("The product page redirected to a different store.")
                    offer = _price_offer(page["offer"], target["product"])
                    report, alert = observe(store, offer, target["under_cents"], now)
                    if not store["reason"]:
                        snapshot_id = f"{run_id}:{index}" if index else run_id
                        snapshot = {
                            "run_id": run_id, "final_url": final_url, "extraction_version": "price-offer-v1",
                            "offer": offer, "text": report, "sha256": hashlib.sha256(report.encode()).hexdigest(),
                        }
                        if len(urls) > 1:
                            snapshot["source_index"] = index
                        self._conn.execute(
                            "INSERT INTO app_watch_snapshots(snapshot_id,watch_id,record_json,created_at) VALUES (?,?,?,?)",
                            (snapshot_id, watch["watch_id"], _json(snapshot), now),
                        )
                        record["source_snapshot_id"] = record["source_snapshot_id"] or snapshot_id
                if alert:
                    alerts.append(f"{parse_public_url(store['url']).host} · {report}")
                if store["reason"]:
                    gaps += 1
                reports.append(report)
                self._conn.execute(
                    "INSERT INTO app_watch_page_results(run_id,source_index,snapshot_id,outcome,significant,report,diff) "
                    "VALUES (?,?,?,?,?,?,'')",
                    (run_id, index, snapshot_id, "failed" if store["reason"] else "changed" if alert else "unchanged",
                     None if store["reason"] else int(alert), report),
                )

            summary["checks"] += 1
            summary["alerts"] += int(bool(alerts))
            self._save_price_summary(watch)
            if not gaps:
                self._conn.execute("UPDATE app_watches SET failure_key='' WHERE watch_id=?", (watch["watch_id"],))
            report = reports[0] if len(urls) == 1 else (
                f"Confirmed {len(urls) - gaps} of {len(urls)} delivered prices. "
                f"{len(alerts)} new qualifying offers."
            )
            record.update(
                status="completed", completed_at=now, report=report, significant=int(bool(alerts)),
                outcome=None if gaps else "changed" if alerts else "unchanged",
                error="Some prices could not be confirmed." if gaps else "",
            )
            self._clear_lease(record)
            self._save_run(record)
            self._conn.execute(
                "UPDATE app_watch_operations SET status='committed',committed_at=? WHERE run_id=? AND fence=?",
                (now, run_id, fence),
            )
            if alerts:
                key = "price:" + run_id
                self._notice(record, kind="change", body="\n".join(alerts), dedup_key=key)
                # The persisted Updates row is the delivery receipt. If it is
                # missing, the observation and price comparison must roll back.
                if not self._conn.execute(
                    "SELECT 1 FROM app_watch_notices WHERE run_id=? AND dedup_key=? AND user_id=?",
                    (run_id, key, record["user_id"]),
                ).fetchone():
                    raise WatchConflictError("Could not confirm the price alert.")
            self._prune(watch["watch_id"])
            return self._public_run(record)

        return await asyncio.to_thread(self._transaction, work)

    def _project_file_check(
        self, run_id: str, lease_token: str, fence: int, *, file_text: bool,
    ) -> tuple[dict, dict]:
        record = self._lease(run_id, lease_token, fence)
        definition = json.loads(record["definition_json"])
        if (definition.get("source_kind") != "project_files" or not definition.get("project_id")
                or (definition.get("source_filename") is not None) != file_text):
            raise WatchError("This watch does not check the requested Project file source.")
        if self._conn.execute(
            "SELECT 1 FROM user_group_memberships WHERE user_id=? AND group_id='bots'", (record["user_id"],),
        ).fetchone():
            raise WatchAccessError("Watch account access is unavailable.")
        self._account(record)
        self._budget(record)
        if record["operations"] >= json.loads(record["limits_json"])["max_operations"]:
            raise WatchLimitError("Watch operation allowance exhausted.")
        record["operations"] += 1
        return record, definition

    async def complete_project_files(self, *, run_id: str, lease_token: str, fence: int) -> dict:
        """Capture and compare attached file identities within one Project transaction."""

        def work() -> dict:
            record, definition = self._project_file_check(run_id, lease_token, fence, file_text=False)
            project_id = definition["project_id"]
            rows = self._conn.execute(
                "SELECT file_id FROM app_project_files WHERE project_id=? ORDER BY file_id LIMIT ?",
                (project_id, PROJECT_MAX_FILES + 1),
            ).fetchall()
            if len(rows) > PROJECT_MAX_FILES:
                raise WatchLimitError("Project file inventory exceeds the watch allowance.")
            # Persist identities as hashes only. The Project membership is the
            # source, so file bytes, names and extracted artifacts stay unread.
            attachments = sorted(hashlib.sha256(row["file_id"].encode("utf-8")).hexdigest() for row in rows)
            snapshot = {
                "source_kind": "project_files", "project_id": project_id, "extraction_version": _PROJECT_FILES_VERSION,
                "attachments": attachments, "sha256": hashlib.sha256(_json(attachments).encode("utf-8")).hexdigest(),
            }
            baseline = json.loads(record["baseline_json"]) if record["baseline_json"] else None
            count = f"Attached files: {len(attachments)}."
            if baseline is None or baseline.get("extraction_version") != _PROJECT_FILES_VERSION:
                outcome, significant = "baseline", None
                report = f"A Project file inventory baseline was saved. {count}"
            else:
                previous = baseline.get("attachments")
                if (
                    baseline.get("source_kind") != "project_files" or baseline.get("project_id") != project_id
                    or not isinstance(previous, list) or len(previous) > PROJECT_MAX_FILES
                    or not all(isinstance(item, str) and re.fullmatch(r"[a-f0-9]{64}", item) for item in previous)
                    or hashlib.sha256(_json(previous).encode("utf-8")).hexdigest() != baseline.get("sha256")
                ):
                    raise WatchError("The previous Project file inventory could not be verified.")
                added, removed = set(attachments).difference(previous), set(previous).difference(attachments)
                if added or removed:
                    outcome, significant = "changed", True
                    report = f"Project file inventory changed. Added: {len(added)}. Removed: {len(removed)}. {count}"
                else:
                    outcome, significant = "unchanged", None
                    report = f"The Project file inventory is unchanged. {count}"
            return self._commit_snapshot(
                record, snapshot, outcome=outcome, significant=significant, report=report, diff="",
            )
        return await asyncio.to_thread(self._transaction, work)

    async def complete_project_file_text(
        self, *, run_id: str, lease_token: str, fence: int, file_id: str, digest: str,
        source_guard: Callable[[], AbstractContextManager[Callable[[str | None], bool]]],
    ) -> dict:
        """Commit a digest guarded by live attachment, catalog and path proofs."""
        file_id = _text(file_id, 300, "file identity", strip=False)
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise WatchError("Invalid watch file text digest.")

        def work() -> dict:
            with self._lock, source_guard() as check_source, write_transaction(self._conn):
                record, definition = self._project_file_check(run_id, lease_token, fence, file_text=True)
                project_id, watch_id = definition["project_id"], record["watch_id"]
                if self._conn.execute(
                    "SELECT 1 FROM app_project_files WHERE project_id=? AND file_id=?", (project_id, file_id),
                ).fetchone() is None:
                    raise WatchAccessError("Watched Project file is unavailable.")
                previous = None if definition.get("rebaseline") is True else self._conn.execute(
                    "SELECT file_id,digest FROM app_watch_file_text_baselines "
                    "WHERE watch_id=? AND project_id=? AND extraction_version=?",
                    (watch_id, project_id, _PROJECT_FILE_TEXT_VERSION),
                ).fetchone()
                previous_live = check_source(previous["file_id"] if previous else None)
                if previous is None or not previous_live:
                    outcome, significant, report = "baseline", None, "A saved text baseline was recorded."
                elif previous["digest"] == digest:
                    outcome, significant, report = "unchanged", None, "The saved file text is unchanged."
                else:
                    outcome, significant, report = "changed", True, "The saved file text changed."
                self._conn.execute(
                    "INSERT INTO app_watch_file_text_baselines (watch_id,project_id,file_id,digest,extraction_version) "
                    "VALUES (?,?,?,?,?) ON CONFLICT(watch_id) DO UPDATE SET project_id=excluded.project_id,"
                    "file_id=excluded.file_id,digest=excluded.digest,extraction_version=excluded.extraction_version",
                    (watch_id, project_id, file_id, digest, _PROJECT_FILE_TEXT_VERSION),
                )
                snapshot = {"source_kind": "project_files", "extraction_version": _PROJECT_FILE_TEXT_VERSION}
                return self._commit_snapshot(
                    record, snapshot, outcome=outcome, significant=significant, report=report, diff="",
                )

        return await asyncio.to_thread(work)

    async def fail(
        self, *, run_id: str, lease_token: str, fence: int, error: str, retry: bool = False,
    ) -> dict:
        error = _text(error, 2000, "error")
        if type(retry) is not bool:
            raise WatchError("Invalid watch retry.")

        def work() -> dict:
            record = self._lease(run_id, lease_token, fence, check_project=False)
            self._account(record)
            limits = json.loads(record["limits_json"])
            definition = json.loads(record["definition_json"])
            project = self._project(record["user_id"], definition.get("project_id"),
                                    private_required=definition.get("private_required") is True)
            project_available = project is None or project["available"]
            if (retry and project_available and record["attempts"] < 3
                    and record["operations"] < limits["max_operations"]
                    and record["active_seconds"] < limits["max_active_seconds"]):
                record.update(status="queued", error=error, available_at=_stamp(
                    self._clock() + dt.timedelta(seconds=min(60 * 2 ** (record["attempts"] - 1), 900)),
                ))
                self._clear_lease(record)
                self._save_run(record)
            else:
                self._final_failure(record, error)
            return self._public_run(record)
        return await asyncio.to_thread(self._transaction, work)

    async def list_runs(self, *, user_id: str, watch_id: str, limit: int = 50) -> list[dict]:
        _integer(limit, 1, 50)

        def work() -> list[dict]:
            with self._lock:
                self._load(watch_id, user_id)
                return [self._public_run(dict(row)) for row in self._conn.execute(
                    "SELECT * FROM app_watch_runs WHERE watch_id=? ORDER BY created_at DESC,rowid DESC LIMIT ?",
                    (watch_id, limit),
                ).fetchall()]
        return await asyncio.to_thread(work)

    async def get_run(self, *, user_id: str, watch_id: str, run_id: str) -> dict:
        def work() -> dict:
            with self._lock:
                self._load(watch_id, user_id)
                record = self._run(run_id)
                if record["watch_id"] != watch_id or record["user_id"] != user_id:
                    raise WatchAccessError("Watch check is unavailable.")
                return self._public_run(record)
        return await asyncio.to_thread(work)

    def _snapshot_row(
        self, user_id: str, watch_id: str, run_id: str, *, source_index: int = 0, include_body: bool = False,
    ) -> sqlite3.Row:
        # The same query guards the asynchronous read and its final response fence.
        row = self._conn.execute(
            "SELECT r.updated_at,p.source_index,CASE WHEN ? THEN s.record_json END AS record_json "
            "FROM app_watch_runs r JOIN app_watches w ON w.watch_id=r.watch_id "
            "JOIN app_users u ON u.user_id=w.user_id AND u.user_id=r.user_id "
            "LEFT JOIN app_watch_page_results p ON p.run_id=r.run_id AND p.source_index=? "
            "AND json_array_length(r.definition_json,'$.additional_urls')>0 "
            "JOIN app_watch_snapshots s ON s.watch_id=r.watch_id AND (s.snapshot_id=p.snapshot_id OR "
            "(?=0 AND COALESCE(json_array_length(r.definition_json,'$.additional_urls'),0)=0 "
            "AND s.snapshot_id=r.source_snapshot_id AND s.snapshot_id=r.run_id AND r.outcome IS NOT NULL)) "
            "WHERE u.user_id=? AND u.status='active' AND r.watch_id=? AND r.run_id=? "
            "AND w.source_kind='public_page' AND r.status='completed' "
            "AND r.completed_at IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM account_deletion_requests d WHERE d.user_id=u.user_id)",
            (include_body, source_index, source_index, user_id, watch_id, run_id),
        ).fetchone()
        if row is None:
            raise WatchAccessError(_SNAPSHOT_UNAVAILABLE)
        return row

    def _read_snapshot(
        self, user_id: str, watch_id: str, run_id: str, source_index: int,
    ) -> tuple[str, str, str, int | None]:
        with self._lock:
            row = self._snapshot_row(user_id, watch_id, run_id, source_index=source_index, include_body=True)
        try:
            snapshot = json.loads(row["record_json"])
            if (not isinstance(snapshot, dict) or snapshot.get("run_id") != run_id
                    or snapshot.get("source_index") != row["source_index"]):
                raise ValueError
            text = _bytes_text(snapshot.get("text"), WATCH_SOURCE_MAX_BYTES, "source text")
            source_url = snapshot.get("final_url")
            if (
                normalize_watch_url(source_url) != source_url
                or _text(snapshot.get("extraction_version"), 100, "extraction version")
                != snapshot.get("extraction_version")
                or hashlib.sha256(text.encode("utf-8")).hexdigest() != snapshot.get("sha256")
            ):
                raise ValueError
        except (TypeError, ValueError, RecursionError):
            raise WatchAccessError(_SNAPSHOT_UNAVAILABLE) from None
        return text, source_url, row["updated_at"], row["source_index"]

    async def get_snapshot_page(
        self, *, user_id: str, watch_id: str, run_id: str, offset: int, limit: int, source_index: int = 0,
    ) -> tuple[dict, str]:
        # The UTF-8 storage limit also bounds the maximum Unicode character offset.
        _integer(offset, 0, WATCH_SOURCE_MAX_BYTES)
        _integer(limit, 1, WATCH_SNAPSHOT_PAGE_LIMIT)
        _integer(source_index, 0, WATCH_PAGE_MAX_SOURCES - 1)

        def work() -> tuple[dict, str]:
            text, source_url, updated_at, index = self._read_snapshot(user_id, watch_id, run_id, source_index)
            total_chars = len(text)
            if offset > total_chars:
                raise WatchError("Watch snapshot offset is past the end.")
            end = min(offset + limit, total_chars)
            return {
                "watch_id": watch_id, "run_id": run_id, "source_url": source_url, "start": offset,
                "end": end, "total_chars": total_chars, "next_offset": end if end < total_chars else None,
                "text": text[offset:end],
                **({"source_index": index} if index is not None else {}),
            }, updated_at

        return await asyncio.to_thread(work)

    async def search_snapshot(
        self, *, user_id: str, watch_id: str, run_id: str, query: str, source_index: int = 0,
    ) -> tuple[dict, str]:
        query = _text(query, WATCH_SNAPSHOT_QUERY_MAX_CHARS, "snapshot search query", strip=False).strip()
        if not query or "\x00" in query:
            raise WatchError("Invalid watch snapshot search query.")
        _integer(source_index, 0, WATCH_PAGE_MAX_SOURCES - 1)

        def work() -> tuple[dict, str]:
            text, _, updated_at, index = self._read_snapshot(user_id, watch_id, run_id, source_index)
            found = re.finditer(re.escape(query), text, re.IGNORECASE)
            matches = [
                {"start": match.start(), "end": match.end()}
                for match in islice(found, WATCH_SNAPSHOT_MATCH_LIMIT + 1)
            ]
            return {
                "watch_id": watch_id, "run_id": run_id, "total_chars": len(text),
                "matches": matches[:WATCH_SNAPSHOT_MATCH_LIMIT],
                "truncated": len(matches) > WATCH_SNAPSHOT_MATCH_LIMIT,
                **({"source_index": index} if index is not None else {}),
            }, updated_at

        return await asyncio.to_thread(work)

    async def list_notices(self, *, user_id: str, limit: int = 50) -> list[dict]:
        _integer(limit, 1, 50)

        def work() -> list[dict]:
            with self._lock:
                self._owner(user_id)
                return [{"id": row["notice_id"], **{key: row[key] for key in (
                    "watch_id", "run_id", "kind", "title", "body", "created_at", "read_at",
                )}} for row in self._conn.execute(
                    "SELECT * FROM app_watch_notices WHERE user_id=? ORDER BY created_at DESC,notice_id DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()]
        return await asyncio.to_thread(work)

    async def notification_feed(self, *, user_id: str, limit: int = 50) -> dict:
        """Read bodies and their count together, without a later hydration await."""
        _integer(limit, 1, 50)

        def work() -> dict:
            with self._lock:
                self._owner(user_id)
                # One SQL statement also supplies a consistent snapshot when a
                # second ApplicationStore connection commits a deletion.
                rows = self._conn.execute(
                    "SELECT n.*, (SELECT COUNT(*) FROM app_watch_notices c WHERE c.user_id=? "
                    "AND c.read_at IS NULL) AS unread_count FROM (SELECT 1) "
                    "LEFT JOIN (SELECT * FROM app_watch_notices WHERE user_id=? "
                    "ORDER BY created_at DESC,notice_id DESC LIMIT ?) n ON 1=1 "
                    "ORDER BY n.created_at DESC,n.notice_id DESC", (user_id, user_id, limit),
                ).fetchall()
                return {
                    "items": [{"id": row["notice_id"], **{key: row[key] for key in (
                        "watch_id", "run_id", "kind", "title", "body", "created_at", "read_at",
                    )}} for row in rows if row["notice_id"] is not None],
                    "unread_count": int(rows[0]["unread_count"]),
                }
        return await asyncio.to_thread(work)

    def fence_response(
        self, *, user_id: str, watches: list[dict] | tuple = (), runs: list[dict] | tuple = (),
        notices: list[dict] | tuple = (), project_id: str | None = None,
        snapshot: tuple[str, str, str] | tuple[str, str, str, int] | None = None,
    ) -> None:
        """Recheck canonical response proofs synchronously after the last await.

        Worker-thread reads can finish before their awaiting route resumes. This
        final short check rejects a body erased or revised during that window.
        It performs no hydration, network work, or asynchronous handoff.
        """
        if len(watches) > 20 or len(runs) > 50 or len(notices) > 50:
            raise WatchError("Watch response exceeds its allowance.")

        def check_run(payload: dict, watch_id: str | None = None) -> None:
            row = self._conn.execute(
                "SELECT r.watch_id,r.updated_at,r.definition_json FROM app_watch_runs r JOIN app_watches w "
                "ON w.watch_id=r.watch_id WHERE r.run_id=? AND r.user_id=? AND w.user_id=?",
                (payload["id"], user_id, user_id),
            ).fetchone()
            if row is None or (watch_id is not None and row["watch_id"] != watch_id) or (
                "watch_id" in payload and row["watch_id"] != payload["watch_id"]
            ):
                raise WatchAccessError("Watch check is unavailable.")
            if "updated_at" in payload and row["updated_at"] != payload["updated_at"]:
                raise WatchConflictError("Watch check changed. Refresh before trying again.")
            definition = payload.get("definition")
            saved_definition = json.loads(row["definition_json"])
            if definition is not None and definition.get("project") != self._project(
                user_id, saved_definition.get("project_id"),
                private_required=saved_definition.get("private_required") is True,
            ):
                raise WatchConflictError("Watch check Project changed. Refresh before trying again.")
            if definition is not None and (definition.get("private_required") is True) != (saved_definition.get("private_required") is True):
                raise WatchConflictError("Watch check privacy changed. Refresh before trying again.")

        with self._lock:
            if snapshot is None:
                self._owner(user_id)
            else:
                watch_id, run_id, updated_at = snapshot[:3]
                source_index = snapshot[3] if len(snapshot) == 4 else 0
                if self._snapshot_row(user_id, watch_id, run_id, source_index=source_index)["updated_at"] != updated_at:
                    raise WatchAccessError(_SNAPSHOT_UNAVAILABLE)
            self._require_project(user_id, project_id, private_required=None)
            for payload in watches:
                row = self._conn.execute(
                    "SELECT revision,project_id,private_required FROM app_watches WHERE watch_id=? AND user_id=?",
                    (payload["id"], user_id),
                ).fetchone()
                if row is None:
                    raise WatchAccessError("Watch is unavailable.")
                if row["revision"] != payload["revision"]:
                    raise WatchConflictError("Watch changed. Refresh before trying again.")
                if project_id is not None and row["project_id"] != project_id:
                    raise WatchAccessError("Watch is unavailable.")
                if payload.get("project") != self._project(user_id, row["project_id"], private_required=bool(row["private_required"])):
                    raise WatchConflictError("Watch Project changed. Refresh before trying again.")
                if (payload.get("private_required") is True) != bool(row["private_required"]):
                    raise WatchConflictError("Watch privacy changed. Refresh before trying again.")
                if payload.get("latest_run") is not None:
                    check_run(payload["latest_run"], payload["id"])
            for payload in runs:
                check_run(payload)
            for payload in notices:
                row = self._conn.execute(
                    "SELECT n.watch_id,n.run_id,n.title,n.body FROM app_watch_notices n "
                    "JOIN app_watches w ON w.watch_id=n.watch_id JOIN app_watch_runs r ON r.run_id=n.run_id "
                    "WHERE n.notice_id=? AND n.user_id=? AND w.user_id=? AND r.user_id=?",
                    (payload["id"], user_id, user_id, user_id),
                ).fetchone()
                if row is None:
                    raise WatchAccessError("Watch notice is unavailable.")
                if any(row[key] != payload[key] for key in ("watch_id", "run_id", "title", "body")):
                    raise WatchConflictError("Watch notice changed. Refresh before trying again.")

    async def unread_count(self, *, user_id: str) -> int:
        def work() -> int:
            with self._lock:
                self._owner(user_id)
                return self._conn.execute(
                    "SELECT COUNT(*) FROM app_watch_notices WHERE user_id=? AND read_at IS NULL", (user_id,),
                ).fetchone()[0]
        return await asyncio.to_thread(work)

    async def mark_notice_read(self, *, user_id: str, notice_id: str) -> dict:
        def work() -> dict:
            self._owner(user_id)
            row = self._conn.execute(
                "SELECT notice_id FROM app_watch_notices WHERE notice_id=? AND user_id=?", (notice_id, user_id),
            ).fetchone()
            if row is None:
                raise WatchAccessError("Watch notice is unavailable.")
            self._conn.execute(
                "UPDATE app_watch_notices SET read_at=COALESCE(read_at,?) WHERE notice_id=? AND user_id=?",
                (_stamp(self._clock()), notice_id, user_id),
            )
            saved = self._conn.execute(
                "SELECT * FROM app_watch_notices WHERE notice_id=? AND user_id=?", (notice_id, user_id),
            ).fetchone()
            return {"id": saved["notice_id"], **{key: saved[key] for key in (
                "watch_id", "run_id", "kind", "title", "body", "created_at", "read_at",
            )}}
        return await asyncio.to_thread(self._transaction, work)
