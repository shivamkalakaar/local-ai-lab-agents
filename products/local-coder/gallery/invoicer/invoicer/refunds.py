"""Refunds for returned items on an issued invoice."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .invoice import Invoice
from .money import ZERO, allocate, round_cents


@dataclass(frozen=True)
class Refund:
    sku: str
    quantity: int
    net: Decimal
    tax: Decimal

    @property
    def total(self) -> Decimal:
        return self.net + self.tax


def discount_shares(invoice: Invoice) -> dict[str, Decimal]:
    """How much of the invoice's coupon discount each line carries, keyed by sku."""
    shares = {line.sku: ZERO for line in invoice.lines}
    if invoice.coupon is None or invoice.discount == 0:
        return shares
    covered = [line for line in invoice.lines if invoice.coupon.applies_to(line.category)]
    parts = allocate(invoice.discount, [line.amount for line in covered])
    for line, part in zip(covered, parts):
        shares[line.sku] = part
    return shares


def refund_for(invoice: Invoice, sku: str, quantity: int | None = None) -> Refund:
    """Refund ``quantity`` units of one line (the whole line when ``quantity`` is None)."""
    line = invoice.line(sku)
    if quantity is None:
        quantity = line.quantity
    if not 0 < quantity <= line.quantity:
        raise ValueError(f"can refund between 1 and {line.quantity} of {sku}, not {quantity}")
    paid_net = line.amount - discount_shares(invoice)[sku]
    net = round_cents(paid_net * quantity / line.quantity)
    tax = round_cents(net * invoice.region.rate_for(line.category))
    return Refund(sku=sku, quantity=quantity, net=net, tax=tax)


def refund_all(invoice: Invoice) -> list[Refund]:
    return [refund_for(invoice, line.sku) for line in invoice.lines]
