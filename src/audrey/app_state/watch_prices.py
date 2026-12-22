"""Fixed price-watch terms, per-store observations and cumulative coverage."""

from __future__ import annotations

import datetime as dt

from audrey.watch_schedule import next_occurrence


def usd(cents: int | None) -> str:
    return "unknown" if cents is None else f"${cents // 100:,}.{cents % 100:02d}"


def initial_summary(urls: list[str]) -> dict:
    return {
        "checks": 0, "alerts": 0, "missed_checks": 0,
        "stores": [
            {"url": url, "last_success_at": None, "last_price_cents": None,
             "best_offer_cents": None, "best_offer_at": None, "best_offer_report": "",
             "gaps": 0, "reason": "", "product": ""}
            for url in urls
        ],
    }


def due_count(schedule: dict, due: dt.datetime, through: dt.datetime) -> int:
    """Count due slots through a fixed cutoff, respecting local DST and weekly dates."""
    if through < due:
        return 0
    if schedule["kind"] == "interval":
        return 1 + (through - due) // dt.timedelta(minutes=schedule["interval_minutes"])
    # A target lasts at most one year. Count actual wall-clock occurrences.
    count = 0
    while due <= through:
        count += 1
        due = next_occurrence(schedule, due)
    return count


def record_gap(store: dict, reason: str) -> None:
    store["gaps"] += 1
    store["reason"] = reason


def observe(store: dict, offer: dict, under_cents: int, now: str) -> tuple[str, bool]:
    """Compare a validated observation against the last confirmed delivered total."""
    product = offer["product"] or "Unknown product"
    report = (
        f"{product} · {offer['condition'].replace('_', ' ')} · {offer['stock'].replace('_', ' ')}. "
        f"Item {usd(offer['price_cents'])} · Shipping {usd(offer['shipping_cents'])}."
    )
    if offer["reason"]:
        record_gap(store, offer["reason"])
        return f"Unconfirmed. {offer['reason']} {report}", False
    previous = store["last_price_cents"]
    delivered = offer["delivered_cents"]
    qualifies = delivered < under_cents
    alert = qualifies and (previous is None or delivered < previous)
    if qualifies and (store["best_offer_cents"] is None or delivered < store["best_offer_cents"]):
        store.update(best_offer_cents=delivered, best_offer_at=now, best_offer_report=report)
    store.update(last_success_at=now, last_price_cents=delivered, product=product, reason="")
    if alert:
        label = "First qualifying offer" if previous is None else f"Price dropped from {usd(previous)}"
    elif qualifies:
        label = "Below target. No new drop"
    else:
        label = f"At or above {usd(under_cents)}"
    return f"{usd(delivered)} delivered. {label}. {report}", alert
