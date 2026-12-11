"""Money helpers. Every amount is a Decimal in the invoice currency."""

from __future__ import annotations

from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Sequence

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


def to_money(value: str | int | Decimal) -> Decimal:
    """Convert a price from configuration or user input to a Decimal."""
    if isinstance(value, float):
        raise TypeError("money values must be str, int or Decimal, not float")
    if isinstance(value, str):
        value = value.strip().replace(",", "")
    return Decimal(value)


def round_cents(amount: Decimal) -> Decimal:
    """Round to whole cents, with halves rounded away from zero."""
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def format_money(amount: Decimal, symbol: str = "$") -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}{symbol}{abs(round_cents(amount)):,.2f}"


def allocate(total: Decimal, weights: Sequence[Decimal]) -> list[Decimal]:
    """Split ``total`` into cent amounts in proportion to ``weights``.

    The parts always add up to ``total``. Leftover cents go to the parts with the
    largest fractional remainders; ties go to the earlier part.
    """
    if not weights:
        return []
    weight_sum = sum(weights, ZERO)
    if weight_sum == 0:
        raise ValueError("cannot allocate against weights that sum to zero")
    total_cents = int(round_cents(total) / CENT)
    raw = [Decimal(total_cents) * w / weight_sum for w in weights]
    floors = [int(r.to_integral_value(rounding=ROUND_FLOOR)) for r in raw]
    leftover = total_cents - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: (floors[i] - raw[i], i))
    for i in order[:leftover]:
        floors[i] += 1
    return [Decimal(c) * CENT for c in floors]
