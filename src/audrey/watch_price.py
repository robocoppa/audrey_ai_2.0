"""Read a single explicit USD offer from an already fetched public product page."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import Counter
from typing import Any

from lxml import etree, html

from audrey.net.public_fetch import PublicAsset

_LABEL = re.compile(r"(product|condition|stock|availability|price|shipping)\s*:\s*(.*)", re.I | re.ASCII)
_AMOUNT = re.compile(r"([0-9]{1,8})(?:\.([0-9]{1,2}))?")
_SIZE = re.compile(r"\b([0-9]+(?:\.[0-9]+)?)\s*(tb|gb|mb)\b")


def matches_product(title: str, requested: str) -> bool:
    """Require every requested term and reject conflicting storage capacities."""
    # Treat a capacity as one token. Neither 12 TB nor 2 GB + 4 TB is a 2 TB match.
    def terms(value: str) -> Counter:
        value = _SIZE.sub(r"\1\2", value.casefold())
        return Counter(re.findall(r"[^\W_]+(?:\.[^\W_]+)*", value))

    wanted = terms(requested)
    actual = terms(title)
    capacities = {word for word in wanted if _SIZE.fullmatch(word)}
    return bool(wanted) and wanted <= actual and (
        not capacities or capacities == {word for word in actual if _SIZE.fullmatch(word)}
    )


def _cents(value: str, *, shipping: bool = False, usd_known: bool = False) -> int | None:
    value = value.strip().upper()
    if shipping and value == "FREE":
        return 0
    if value.startswith("USD "):
        value = value[3:].strip()
    elif value.startswith("US$"):
        value = value[2:]
    elif value.endswith(" USD"):
        value = value[:-4].strip()
    elif not (usd_known and value.startswith("$")):
        return None
    match = _AMOUNT.fullmatch(value.removeprefix("$").strip())
    return int(match[1]) * 100 + int((match[2] or "").ljust(2, "0")) if match else None


def _schema_key(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"^https?://schema\.org/", "", value.strip(), flags=re.I).casefold()


def _reading(fields: dict, *, usd_known: bool = False) -> dict:
    name = fields.get("product")
    name = " ".join(name.split()) if isinstance(name, str) else ""
    condition = _schema_key(fields.get("condition")).removesuffix("condition")
    stock = _schema_key(fields.get("stock"))
    price = _cents(fields.get("price", ""), usd_known=usd_known)
    return {
        "product": name if name.isprintable() and len(name) <= 300 else "",
        "condition": condition if condition in {"new", "used", "refurbished", "damaged"} else "unknown",
        "stock": {
            "instock": "in_stock", "in stock": "in_stock",
            "outofstock": "out_of_stock", "out of stock": "out_of_stock",
            "soldout": "out_of_stock", "sold out": "out_of_stock",
        }.get(stock, "unknown"),
        "price_cents": price,
        "shipping_cents": _cents(fields.get("shipping", ""), shipping=True, usd_known=usd_known or price is not None),
        "delivered_cents": None,
        "reason": "",
    }


def _unique(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _objects(value: Any, depth: int = 0):
    if depth > 32:
        raise ValueError
    if isinstance(value, dict):
        yield value
        value = value.values()
    elif not isinstance(value, list):
        return
    for child in value:
        yield from _objects(child, depth + 1)


def _single(value: Any) -> dict:
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value if isinstance(value, dict) else {}


def _current(offer: dict, now: dt.datetime) -> bool:
    # Date-only bounds include the full UTC day. A timestamp needs its own zone.
    for key in ("validFrom", "availabilityStarts", "priceValidUntil", "validThrough", "availabilityEnds"):
        if key not in offer:
            continue
        start = key in {"validFrom", "availabilityStarts"}
        value = offer[key]
        if not isinstance(value, str) or len(value) > 40:
            return False
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            day = dt.date.fromisoformat(value)
            bound = dt.datetime.combine(day, dt.time.min if start else dt.time.max, dt.UTC)
        elif re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?"
            r"(?:Z|[+-][0-9]{2}:[0-5][0-9])", value,
        ):
            bound = dt.datetime.fromisoformat(value)
        else:
            return False
        if now.tzinfo is None or (now < bound if start else now > bound):
            return False
    return True


def _schema(blocks: list[str]) -> dict | None:
    products, offers = [], []
    for block in blocks:
        data = json.loads(block, object_pairs_hook=_unique, parse_int=str, parse_float=str)
        for obj in _objects(data):
            kinds = obj.get("@type")
            kinds = {_schema_key(k) for k in (kinds if isinstance(kinds, list) else [kinds])}
            if "product" in kinds:
                products.append(obj)
            if "offer" in kinds:
                offers.append(obj)
            if "aggregateoffer" in kinds or "productgroup" in kinds:
                raise ValueError
    if not products and not offers:
        return None
    if len(products) != 1 or len(offers) != 1 or _single(products[0].get("offers")) is not offers[0]:
        raise ValueError
    product, offer = products[0], offers[0]
    if offer.keys() & {
        "priceSpecification", "eligibleQuantity", "eligibleRegion", "eligibleCustomerType",
        "eligibleTransactionVolume", "validForMemberTier", "ineligibleRegion",
    }:
        raise ValueError
    for key in ("itemCondition", "availability"):
        if key in product and key in offer and _schema_key(product[key]) != _schema_key(offer[key]):
            raise ValueError
    delivery = _single(offer.get("shippingDetails"))
    rate = _single(delivery.get("shippingRate"))
    # Without a destination or quantity we cannot apply conditional rates.
    if (
        delivery.keys() - {"@type", "@id", "shippingRate", "deliveryTime"}
        or rate.keys() - {"@type", "@id", "value", "currency"}
        or _schema_key(delivery.get("@type", "OfferShippingDetails")) != "offershippingdetails"
        or _schema_key(rate.get("@type", "MonetaryAmount")) != "monetaryamount"
    ):
        rate = {}
    return {
        "terms": offer,
        "product": product.get("name"),
        "condition": offer.get("itemCondition", product.get("itemCondition")),
        "stock": offer.get("availability", product.get("availability")),
        "price": f"USD {offer.get('price')}" if offer.get("priceCurrency") == "USD" else "",
        "shipping": f"USD {rate.get('value')}" if rate.get("currency") == "USD" else "",
    }


def _page(asset: PublicAsset) -> tuple[dict | None, dict]:
    if not asset.data or len(asset.data) > 256 * 1024 or b"\0" in asset.data:
        raise ValueError
    text = asset.data.decode("utf-8-sig")
    schema = None
    if asset.media_type in {"text/html", "application/xhtml+xml"}:
        tree = html.document_fromstring(text, parser=html.HTMLParser(no_network=True, recover=False))
        for node in tree.xpath('//*[@hidden or @aria-hidden="true"] | //template | //noscript'):
            if node.getparent() is None:
                raise ValueError
            node.drop_tree()
        for node in tree.xpath('//*[@style]'):
            if not re.search(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", node.get("style"), re.I):
                continue
            if node.getparent() is None:
                raise ValueError
            node.drop_tree()
        schema = _schema([
            node.text or "" for node in tree.iter("script")
            if node.get("type", "").partition(";")[0].strip().lower() == "application/ld+json"
        ])
        etree.strip_elements(tree, "script", "style", "head", with_tail=False)
        for node in tree.iter("br", "p", "div", "li", "tr"):
            node.text = "\n" + (node.text or "")
            node.tail = "\n" + (node.tail or "")
        text = tree.text_content()
    elif asset.media_type != "text/plain":
        raise ValueError
    labels = {}
    for line in text.splitlines():
        if match := _LABEL.fullmatch(line.strip()):
            key = match[1].lower()
            key = "stock" if key == "availability" else key
            if key in labels:
                raise ValueError
            labels[key] = match[2]
    return schema, labels


def extract_offer(asset: PublicAsset, product: str, *, now: dt.datetime | None = None) -> dict:
    """Only a complete, unambiguous offer has a delivered price and empty reason."""
    try:
        schema, labels = _page(asset)
        offer = _reading(schema or labels)
        if schema and not _current(schema["terms"], now or dt.datetime.now(dt.UTC)):
            return {**offer, "reason": "The offer dates do not confirm a current price."}
        if schema and labels:
            visible = _reading(labels, usd_known=offer["price_cents"] is not None)
            for field in labels:
                key = field + "_cents" if field in {"price", "shipping"} else field
                if visible[key] != offer[key]:
                    raise ValueError
    except (ValueError, RecursionError, etree.LxmlError):
        return {**_reading({}), "reason": "Could not identify one unambiguous offer on this page."}
    if not matches_product(offer["product"], product):
        offer["reason"] = "The product name or model could not be matched."
    elif offer["condition"] != "new" or re.search(
        r"\b(?:used|renewed|refurbished|open[ -]box|pre[ -]owned)\b", offer["product"], re.I,
    ):
        offer["reason"] = "New condition could not be confirmed."
    elif offer["stock"] != "in_stock":
        offer["reason"] = "In-stock availability could not be confirmed."
    elif not offer["price_cents"]:
        offer["reason"] = "A single positive USD price could not be confirmed."
    elif offer["shipping_cents"] is None:
        offer["reason"] = "An unconditional shipping cost could not be confirmed."
    else:
        offer["delivered_cents"] = offer["price_cents"] + offer["shipping_cents"]
    return offer
