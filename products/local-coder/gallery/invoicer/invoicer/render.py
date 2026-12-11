"""Plain-text rendering of invoices, for email receipts and the terminal."""

from __future__ import annotations

from decimal import Decimal

from .invoice import Invoice
from .money import format_money

WIDTH = 56


def _row(label: str, amount: Decimal, symbol: str) -> str:
    value = format_money(amount, symbol)
    return f"{label:<{WIDTH - 12}}{value:>12}"


def render(invoice: Invoice, symbol: str = "$") -> str:
    out = [f"Invoice {invoice.number} ({invoice.region.code})", ""]
    for line in invoice.lines:
        unit = format_money(line.unit_price, symbol)
        label = f"{line.quantity:>3} x {line.description[:24]:<24} @ {unit:>9}"
        out.append(_row(label, line.amount, symbol))
    out.append("-" * WIDTH)
    out.append(_row("Subtotal", invoice.subtotal, symbol))
    if invoice.discount and invoice.coupon is not None:
        out.append(_row(f"Coupon {invoice.coupon.code}", -invoice.discount, symbol))
    for tax in invoice.taxes:
        if tax.tax:
            taxable = format_money(tax.taxable, symbol)
            out.append(_row(f"{invoice.region.label} {tax.percent} on {taxable}", tax.tax, symbol))
    out.append(_row("Total", invoice.total, symbol))
    return "\n".join(out)
