"""Sales tax and VAT rules by region."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Mapping, Sequence

from .money import ZERO, round_cents


@dataclass(frozen=True)
class Region:
    code: str
    label: str
    default_rate: Decimal
    rates: Mapping[str, Decimal] = field(default_factory=dict)
    rounding: str = "line"
    """``"line"`` rounds the tax on every invoice line; ``"invoice"`` rounds once per rate."""

    def rate_for(self, category: str) -> Decimal:
        return self.rates.get(category, self.default_rate)


@dataclass(frozen=True)
class TaxLine:
    rate: Decimal
    taxable: Decimal
    tax: Decimal

    @property
    def percent(self) -> str:
        return f"{(self.rate * 100).normalize():f}%"


REGIONS: dict[str, Region] = {
    "US-CA": Region(
        "US-CA", "Sales tax", Decimal("0.0725"),
        {"food": Decimal("0"), "digital": Decimal("0")},
    ),
    "US-NY": Region(
        "US-NY", "Sales tax", Decimal("0.08875"),
        {"food": Decimal("0"), "books": Decimal("0.08875")},
    ),
    "UK": Region(
        "UK", "VAT", Decimal("0.20"),
        {"food": Decimal("0"), "books": Decimal("0")},
        rounding="invoice",
    ),
    "DE": Region(
        "DE", "MwSt", Decimal("0.19"),
        {"food": Decimal("0.07"), "books": Decimal("0.07")},
        rounding="invoice",
    ),
}


def region(code: str) -> Region:
    try:
        return REGIONS[code]
    except KeyError:
        raise ValueError(f"no tax rules for region {code!r}") from None


def compute_tax(region: Region, amounts: Sequence[tuple[str, Decimal]]) -> list[TaxLine]:
    """Return one TaxLine per distinct rate, highest rate first.

    ``amounts`` holds a (category, taxable amount) pair for every invoice line.
    Zero-rated lines are reported too, so the invoice can show them.
    """
    if region.rounding not in ("line", "invoice"):
        raise ValueError(f"unknown rounding mode {region.rounding!r}")
    taxable: dict[Decimal, Decimal] = {}
    line_tax: dict[Decimal, Decimal] = {}
    for category, amount in amounts:
        rate = region.rate_for(category)
        taxable[rate] = taxable.get(rate, ZERO) + amount
        line_tax[rate] = line_tax.get(rate, ZERO) + round_cents(amount * rate)
    lines = []
    for rate in sorted(taxable, reverse=True):
        if region.rounding == "line":
            tax = line_tax[rate]
        else:
            tax = round_cents(taxable[rate] * rate)
        lines.append(TaxLine(rate, taxable[rate], tax))
    return lines
