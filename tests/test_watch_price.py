"""Price watches read only supplied bytes. No fetching, scripts, or inference."""

import datetime as dt
import json

import pytest

from audrey.net.public_fetch import PublicAsset
from audrey.watch_price import extract_offer, matches_product

_TEXT = """Product: Aurora 2 TB SSD
Condition: New
Stock: In stock
Price: USD 99.99
Shipping: USD 5.00"""
_EXPECTED = {
    "product": "Aurora 2 TB SSD", "condition": "new", "stock": "in_stock",
    "price_cents": 9999, "shipping_cents": 500, "delivered_cents": 10499, "reason": "",
}


def _read(text, *, html=False, product="Aurora 2TB SSD", now=None):
    asset = PublicAsset(text.encode(), "text/html" if html else "text/plain", "https://store.example/item")
    return extract_offer(asset, product, now=now)


def _product(**changes):
    return {
        "@type": "Product", "name": "Aurora 2 TB SSD",
        "offers": {
            "@type": "Offer", "itemCondition": "https://schema.org/NewCondition",
            "availability": "https://schema.org/InStock", "price": 99.99, "priceCurrency": "USD",
            "shippingDetails": {
                "@type": "OfferShippingDetails",
                "shippingRate": {"@type": "MonetaryAmount", "value": "5.00", "currency": "USD"},
            },
            **changes,
        },
    }


def _script(data):
    return f'<script type="application/ld+json">{json.dumps(data)}</script>'


def _unconfirmed(reading):
    assert reading.keys() == _EXPECTED.keys()
    assert reading["delivered_cents"] is None
    assert 0 < len(reading["reason"]) <= 300
    assert all(len(v) <= 300 for v in reading.values() if isinstance(v, str))


def test_labels_read_exact_cents_and_size_across_plain_text_and_html():
    assert _read(_TEXT) == _EXPECTED
    paragraphs = "".join(f"<p>{line}</p>" for line in _TEXT.splitlines())
    assert _read("<h1>Offer</h1>" + paragraphs, html=True) == _EXPECTED
    assert _read(_TEXT.replace("USD 5.00", "$5.00")) == _EXPECTED
    assert _read(_TEXT.replace("USD 5.00", "Free")) == {**_EXPECTED, "shipping_cents": 0, "delivered_cents": 9999}
    assert _read(_TEXT.replace("2 TB", "2TB"), product="SSD 2 tb")["delivered_cents"] == 10499


def test_json_ld_graph_with_single_offer_and_explicit_free_delivery():
    item = _product()
    item["offers"] = [item["offers"]]
    assert _read(_script({"@context": "https://schema.org", "@graph": [item]}), html=True) == _EXPECTED
    item["offers"][0]["shippingDetails"]["shippingRate"]["value"] = 0
    result = _read(_script(item), html=True)
    assert result == {**_EXPECTED, "shipping_cents": 0, "delivered_cents": 9999}


@pytest.mark.parametrize("terms", [
    {"priceValidUntil": "2026-12-21"},
    {"validThrough": "2026-12-22T19:00:00+03:00"},
    {"validFrom": "2026-12-22T10:00:01-07:00"},
    {"validFrom": "2026-12-23"},
    {"availabilityStarts": "2026-12-22T17:01Z"},
    {"availabilityEnds": "2026-12-22T16:59Z"},
    {"priceValidUntil": "2026-12-22T18:00:00"},
    {"validThrough": "2026-12-32"},
    {"validFrom": None},
])
def test_expired_future_or_ambiguous_offer_cannot_fall_back_to_labels(terms):
    now = dt.datetime(2026, 12, 22, 17, tzinfo=dt.UTC)
    page = _script(_product(**terms)) + _TEXT.replace("\n", "<br>")
    _unconfirmed(_read(page, html=True, now=now))


def test_offer_date_and_time_boundaries_are_inclusive():
    now = dt.datetime(2026, 12, 22, 17, tzinfo=dt.UTC)
    offer = _product(
        priceValidUntil="2026-12-22", validFrom="2026-12-22T10:00:00-07:00",
        validThrough="2026-12-22T17:00:00Z", availabilityStarts="2026-12-22",
    )
    assert _read(_script(offer), html=True, now=now) == _EXPECTED


def test_product_match_requires_all_words_and_exact_capacity():
    assert matches_product("Aurora 2 TB Portable SSD", "2tb SSD")
    assert not matches_product("Aurora 12 TB Portable SSD", "2tb SSD")
    assert not matches_product("Aurora 2 TB Portable SSD", "Orbit 2tb SSD")


def test_structured_currency_also_applies_to_consistent_visible_dollar_amounts():
    html = _script(_product()) + "<p>Price: $99.99</p><p>Shipping: $5.00</p>"
    assert _read(html, html=True) == _EXPECTED
    _unconfirmed(_read(html.replace("$5.00", "$50.00"), html=True))


def test_unconfirmed_offer_retains_the_known_evidence_without_a_delivered_total():
    result = _read(_script(_product(itemCondition="UsedCondition", availability="OutOfStock")), html=True)
    _unconfirmed(result)
    assert result["condition"] == "used"
    assert result["stock"] == "out_of_stock"
    assert result["price_cents"] == 9999
    assert result["shipping_cents"] == 500


@pytest.mark.parametrize("title", [
    "Aurora 12TB SSD", "Aurora 1.2 TB SSD", "Aurora 2GB 4TB SSD", "Aurora 2TB / 4TB SSD",
    "Aurora 2TB HDD", "Other 2TB SSD", "Aurora 2TB SSD (refurbished)", "Aurora 2 TB SSD" + "x" * 300,
])
def test_unconfirmed_product(title):
    _unconfirmed(_read(_TEXT.replace("Aurora 2 TB SSD", title)))


@pytest.mark.parametrize(("before", "after"), [
    ("USD 99.99", "$99.99"), ("USD 99.99", "CAD 99.99"), ("USD 99.99", "USD 1e2"),
    ("USD 99.99", "USD 9.999"), ("USD 99.99", "USD 10 or USD 90"),
    ("USD 99.99", "USD 0"), ("USD 99.99", "USD " + "1" * 5000), ("USD 5.00", "Free over $150"),
    ("USD 5.00", "USD -5.00"), ("USD 5.00", "CAD 5.00"), ("Shipping: USD 5.00", ""),
    ("USD 5.00", "USD 5.00\nPrice: USD 200"), ("Condition: New", ""), ("New", "Used"),
    ("In stock", "Out of stock"), ("In stock", "Available for pre-order"),
])
def test_labels_require_one_complete_consistent_offer(before, after):
    _unconfirmed(_read(_TEXT.replace(before, after)))


@pytest.mark.parametrize("changes", [
    {"itemCondition": "UsedCondition"}, {"availability": "OutOfStock"},
    {"priceCurrency": "AUD"}, {"price": None}, {"price": True}, {"price": -1},
    {"priceSpecification": {"price": 400}}, {"@type": "AggregateOffer"},
    {"validForMemberTier": "discount club"},
    {"shippingDetails": None}, {"shippingDetails": {"shippingRate": {"value": "0"}}},
    {"shippingDetails": {"shippingRate": {"value": "5", "currency": "CAD"}}},
    {"shippingDetails": {"shippingDestination": {"addressCountry": "US"},
                         "shippingRate": {"value": 0, "currency": "USD"}}},
])
def test_structured_offer_rejects_ambiguous_or_ineligible_values(changes):
    _unconfirmed(_read(_script(_product(**changes)), html=True))


def test_ambiguous_structured_data_cannot_fall_back_or_merge_unrelated_offers():
    product = _product()
    one = _script(product)
    two = {**product, "offers": [product["offers"], _product(price=1)["offers"]]}
    for content in (
        one + one, _script(two), _script({**product, "itemCondition": "UsedCondition"}),
        one + "<p>Price: USD 120</p>", one + "<p>Stock: Out of stock</p>",
        one.replace('"price": 99.99', '"price": 10, "price": 99.99'),
        _script(_product(shippingDetails=None)) + _TEXT.replace("\n", "<br>"),
    ):
        _unconfirmed(_read(content, html=True))


def test_hidden_labels_scripts_malformed_and_oversize_pages_are_not_offers():
    labels = _TEXT.replace("\n", "<br>")
    for markup in (
        f"<div hidden>{labels}</div>", f"<html hidden><body>{labels}</body></html>",
        f'<div style="display: none">{labels}</div>',
        f"<script>{labels}</script>", f"<style>{labels}</style>",
        '<script type="application/ld+json">' + "[" * 5000 + "</script>" + labels,
        _script(_product()) + " " * (256 * 1024),
    ):
        _unconfirmed(_read(markup, html=True))
    for raw in (b"", b"\xff", b"\0", b"junk"):
        _unconfirmed(extract_offer(PublicAsset(raw, "text/plain", "https://example.org"), "2 TB SSD"))
