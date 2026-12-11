from decimal import Decimal as D

import pytest

from invoicer import (
    AmountOff,
    Cart,
    Catalog,
    PercentOff,
    Product,
    build_invoice,
    refund_all,
    refund_for,
    region,
    render,
)

SAVE10 = PercentOff("SAVE10", percent=D("10"))
FRESH5 = PercentOff("FRESH5", categories=frozenset({"food"}), percent=D("5"))
WELCOME10 = AmountOff("WELCOME10", amount=D("10"), min_spend=D("40"))


@pytest.fixture
def catalog():
    return Catalog(
        [
            Product("JKT-01", "Trail Jacket", D("89.99"), "general"),
            Product("MIX-03", "Trail Mix 250g", D("4.50"), "food"),
            Product("LMP-02", "Desk Lamp", D("34.90"), "general"),
            Product("BK-114", "Field Guide to Ferns", D("12.45"), "books"),
            Product("EBK-7", "Knots (ebook)", D("7.99"), "digital"),
            Product("MUG-5", "Enamel Mug", D("14.00"), "general"),
        ]
    )


def cart_with(catalog, *items):
    cart = Cart(catalog)
    for sku, quantity in items:
        cart.add(sku, quantity)
    return cart


def tax_summary(invoice):
    return [(t.rate, t.taxable, t.tax) for t in invoice.taxes]


def test_invoice_without_coupon(catalog):
    invoice = build_invoice(cart_with(catalog, ("JKT-01", 1), ("MIX-03", 2), ("EBK-7", 1)), region("US-CA"))
    assert invoice.subtotal == D("106.98")
    assert invoice.discount == D("0")
    assert tax_summary(invoice) == [(D("0.0725"), D("89.99"), D("6.52")), (D("0"), D("16.99"), D("0.00"))]
    assert invoice.total == D("113.50")


def test_empty_cart_cannot_be_invoiced(catalog):
    with pytest.raises(ValueError):
        build_invoice(Cart(catalog), region("US-CA"))


def test_uk_rounds_vat_once_per_rate(catalog):
    invoice = build_invoice(cart_with(catalog, ("MUG-5", 3), ("BK-114", 1)), region("UK"))
    assert tax_summary(invoice) == [(D("0.20"), D("42.00"), D("8.40")), (D("0"), D("12.45"), D("0.00"))]
    assert invoice.total == D("62.85")


def test_coupon_below_min_spend_is_ignored(catalog):
    invoice = build_invoice(cart_with(catalog, ("MUG-5", 2)), region("US-NY"), WELCOME10)
    assert invoice.discount == D("0")
    assert invoice.coupon is None
    assert invoice.total == D("30.49")


def test_food_coupon_on_zero_rated_cart(catalog):
    invoice = build_invoice(cart_with(catalog, ("MIX-03", 4)), region("US-CA"), FRESH5)
    assert invoice.discount == D("0.90")
    assert invoice.tax == D("0.00")
    assert invoice.total == D("17.10")


def test_category_coupon_leaves_other_lines_taxed_in_full(catalog):
    invoice = build_invoice(cart_with(catalog, ("JKT-01", 1), ("MIX-03", 3)), region("US-CA"), FRESH5)
    assert invoice.discount == D("0.68")
    assert tax_summary(invoice)[0] == (D("0.0725"), D("89.99"), D("6.52"))
    assert invoice.total == D("109.33")


def test_percent_coupon_on_taxed_items(catalog):
    invoice = build_invoice(cart_with(catalog, ("JKT-01", 2)), region("US-CA"), SAVE10)
    assert invoice.subtotal == D("179.98")
    assert invoice.discount == D("18.00")
    assert invoice.tax == D("11.74")
    assert invoice.total == D("173.72")


def test_amount_coupon_across_two_vat_rates(catalog):
    invoice = build_invoice(cart_with(catalog, ("LMP-02", 1), ("BK-114", 2)), region("DE"), WELCOME10)
    assert invoice.discount == D("10.00")
    assert tax_summary(invoice) == [(D("0.19"), D("29.06"), D("5.52")), (D("0.07"), D("20.74"), D("1.45"))]
    assert invoice.total == D("56.77")


def test_refund_without_coupon(catalog):
    invoice = build_invoice(cart_with(catalog, ("MUG-5", 3)), region("US-CA"))
    refund = refund_for(invoice, "MUG-5", 1)
    assert (refund.net, refund.tax, refund.total) == (D("14.00"), D("1.02"), D("15.02"))


def test_refund_quantity_is_checked(catalog):
    invoice = build_invoice(cart_with(catalog, ("MUG-5", 3)), region("US-CA"))
    with pytest.raises(ValueError):
        refund_for(invoice, "MUG-5", 4)
    with pytest.raises(KeyError):
        refund_for(invoice, "JKT-01")


def test_refund_of_discounted_line(catalog):
    invoice = build_invoice(cart_with(catalog, ("JKT-01", 2)), region("US-CA"), SAVE10)
    refund = refund_for(invoice, "JKT-01", 1)
    assert (refund.net, refund.tax, refund.total) == (D("80.99"), D("5.87"), D("86.86"))


def test_full_refund_returns_what_the_customer_paid(catalog):
    invoice = build_invoice(cart_with(catalog, ("JKT-01", 2), ("MIX-03", 3)), region("US-CA"), SAVE10)
    refunds = refund_all(invoice)
    assert sum(r.total for r in refunds) == invoice.total == D("185.87")


def test_render(catalog):
    invoice = build_invoice(
        cart_with(catalog, ("JKT-01", 1), ("MIX-03", 3)), region("US-CA"), FRESH5, number="INV-1042"
    )
    assert render(invoice) == "\n".join(
        [
            "Invoice INV-1042 (US-CA)",
            "",
            "  1 x Trail Jacket             @    $89.99        $89.99",
            "  3 x Trail Mix 250g           @     $4.50        $13.50",
            "--------------------------------------------------------",
            "Subtotal                                         $103.49",
            "Coupon FRESH5                                     -$0.68",
            "Sales tax 7.25% on $89.99                          $6.52",
            "Total                                            $109.33",
        ]
    )
