from decimal import Decimal as D

import pytest

from invoicer import (
    AmountOff,
    Cart,
    Catalog,
    CouponError,
    PercentOff,
    Product,
    UnknownProduct,
    compute_tax,
    coupon_from_config,
    region,
)
from invoicer.money import allocate, format_money, round_cents, to_money


@pytest.fixture
def catalog():
    return Catalog.from_rows(
        [
            {"sku": "JKT-01", "name": "Trail Jacket", "price": "89.99", "category": "general"},
            {"sku": "MIX-03", "name": "Trail Mix 250g", "price": "4.50", "category": "food"},
            {"sku": "BK-114", "name": "Field Guide to Ferns", "price": "12.45", "category": "books"},
            {"sku": "EBK-7", "name": "Knots (ebook)", "price": "7.99", "category": "digital"},
        ]
    )


# money


def test_round_cents_rounds_halves_up():
    assert round_cents(D("2.345")) == D("2.35")
    assert round_cents(D("2.344")) == D("2.34")
    assert round_cents(D("-2.345")) == D("-2.35")


def test_to_money_rejects_floats_and_strips_separators():
    assert to_money(" 1,299.50 ") == D("1299.50")
    with pytest.raises(TypeError):
        to_money(19.99)


def test_format_money():
    assert format_money(D("1234.5")) == "$1,234.50"
    assert format_money(D("-3.2"), "€") == "-€3.20"


def test_allocate_parts_add_up_to_total():
    parts = allocate(D("10.00"), [D("1"), D("1"), D("1")])
    assert parts == [D("3.34"), D("3.33"), D("3.33")]
    assert sum(parts) == D("10.00")


def test_allocate_gives_leftover_cents_to_largest_remainders():
    assert allocate(D("1.00"), [D("10"), D("20"), D("70")]) == [D("0.10"), D("0.20"), D("0.70")]
    assert allocate(D("0.05"), [D("33"), D("67")]) == [D("0.02"), D("0.03")]


def test_allocate_rejects_zero_weights():
    with pytest.raises(ValueError):
        allocate(D("5.00"), [D("0"), D("0")])


# catalog and cart


def test_cart_merges_repeated_skus(catalog):
    cart = Cart(catalog)
    cart.add("MIX-03", 2)
    cart.add("MIX-03")
    (line,) = list(cart)
    assert line.quantity == 3
    assert line.amount == D("13.50")


def test_cart_remove_partial_and_whole(catalog):
    cart = Cart(catalog)
    cart.add("JKT-01", 2)
    cart.remove("JKT-01", 1)
    assert next(iter(cart)).quantity == 1
    cart.remove("JKT-01")
    assert cart.is_empty


def test_unknown_sku(catalog):
    with pytest.raises(UnknownProduct):
        Cart(catalog).add("NOPE")


def test_product_validation():
    with pytest.raises(ValueError):
        Product("X", "X", D("1.00"), "furniture")
    with pytest.raises(ValueError):
        Product("X", "X", D("-1.00"))


# tax


def test_line_rounding_rounds_each_line():
    lines = compute_tax(region("US-CA"), [("general", D("0.10")), ("general", D("0.10"))])
    assert [(t.rate, t.taxable, t.tax) for t in lines] == [(D("0.0725"), D("0.20"), D("0.02"))]


def test_invoice_rounding_rounds_once_per_rate():
    lines = compute_tax(region("UK"), [("general", D("0.10")), ("general", D("0.10")), ("general", D("0.05"))])
    assert [(t.taxable, t.tax) for t in lines] == [(D("0.25"), D("0.05"))]


def test_tax_lines_are_grouped_by_rate_highest_first():
    lines = compute_tax(
        region("DE"),
        [("books", D("20.00")), ("general", D("10.00")), ("food", D("5.00")), ("books", D("1.00"))],
    )
    assert [(t.rate, t.taxable, t.tax) for t in lines] == [
        (D("0.19"), D("10.00"), D("1.90")),
        (D("0.07"), D("26.00"), D("1.82")),
    ]


def test_zero_rated_categories_are_reported():
    lines = compute_tax(region("US-CA"), [("food", D("4.50")), ("digital", D("7.99"))])
    assert [(t.rate, t.taxable, t.tax) for t in lines] == [(D("0"), D("12.49"), D("0.00"))]
    assert lines[0].percent == "0%"


def test_unknown_region():
    with pytest.raises(ValueError):
        region("FR")


# coupons


def test_percent_off_rounds_to_cents():
    coupon = PercentOff("SAVE15", percent=D("15"))
    assert coupon.amount_off(D("19.99")) == D("3.00")


def test_amount_off_never_exceeds_covered_total():
    coupon = AmountOff("TENOFF", amount=D("10"))
    assert coupon.amount_off(D("7.99")) == D("7.99")
    assert coupon.amount_off(D("25.00")) == D("10.00")


def test_min_spend():
    coupon = AmountOff("BIG5", amount=D("5"), min_spend=D("50"))
    assert coupon.amount_off(D("49.99")) == D("0")
    assert coupon.amount_off(D("50.00")) == D("5.00")


def test_coupon_categories():
    coupon = PercentOff("READ", categories=frozenset({"books"}), percent=D("20"))
    assert coupon.applies_to("books")
    assert not coupon.applies_to("general")
    assert PercentOff("ALL", percent=D("5")).applies_to("food")


def test_coupon_from_config():
    coupon = coupon_from_config("fresh5", {"percent": 5, "categories": ["food"]})
    assert coupon == PercentOff("FRESH5", categories=frozenset({"food"}), percent=D("5"))
    assert coupon_from_config("w10", {"amount": "10", "min_spend": "40"}).min_spend == D("40")
    with pytest.raises(CouponError):
        coupon_from_config("bad", {"percent": 5, "amount": 5})
    with pytest.raises(CouponError):
        coupon_from_config("bad", {"percent": 150})
