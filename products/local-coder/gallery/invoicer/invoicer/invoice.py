"""Turn a cart into an invoice: line amounts, coupon, tax and total."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from .catalog import Cart
from .discounts import Coupon
from .money import ZERO
from .tax import Region, TaxLine, compute_tax


@dataclass(frozen=True)
class InvoiceLine:
    sku: str
    description: str
    category: str
    quantity: int
    unit_price: Decimal
    amount: Decimal


@dataclass(frozen=True)
class Invoice:
    number: str
    region: Region
    lines: tuple[InvoiceLine, ...]
    coupon: Coupon | None
    discount: Decimal
    taxes: tuple[TaxLine, ...]

    @property
    def subtotal(self) -> Decimal:
        return sum((line.amount for line in self.lines), ZERO)

    @property
    def tax(self) -> Decimal:
        return sum((t.tax for t in self.taxes), ZERO)

    @property
    def total(self) -> Decimal:
        return self.subtotal - self.discount + self.tax

    def line(self, sku: str) -> InvoiceLine:
        for line in self.lines:
            if line.sku == sku:
                return line
        raise KeyError(f"invoice {self.number} has no line for {sku}")


def build_invoice(
    cart: Cart, region: Region, coupon: Coupon | None = None, number: str = "DRAFT"
) -> Invoice:
    if cart.is_empty:
        raise ValueError("cannot invoice an empty cart")
    lines = tuple(
        InvoiceLine(
            sku=item.product.sku,
            description=item.product.name,
            category=item.product.category,
            quantity=item.quantity,
            unit_price=item.product.unit_price,
            amount=item.amount,
        )
        for item in cart
    )

    discount = ZERO
    if coupon is not None:
        eligible = sum((line.amount for line in lines if coupon.applies_to(line.category)), ZERO)
        discount = coupon.amount_off(eligible)

    taxes = compute_tax(region, [(line.category, line.amount) for line in lines])
    return Invoice(
        number=number,
        region=region,
        lines=lines,
        coupon=coupon if discount else None,
        discount=discount,
        taxes=tuple(taxes),
    )
