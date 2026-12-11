"""Coupons. A coupon works out how much to take off the lines it applies to."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping

from .money import ZERO, round_cents, to_money


class CouponError(ValueError):
    pass


@dataclass(frozen=True)
class Coupon:
    code: str
    categories: frozenset[str] | None = None
    """Categories the coupon covers. ``None`` means every category."""
    min_spend: Decimal = ZERO
    """The coupon only applies when the covered lines add up to at least this much."""

    def applies_to(self, category: str) -> bool:
        return self.categories is None or category in self.categories

    def amount_off(self, eligible_total: Decimal) -> Decimal:
        """The discount on lines whose amounts add up to ``eligible_total``."""
        if eligible_total <= 0 or eligible_total < self.min_spend:
            return ZERO
        return min(self._raw_amount(eligible_total), eligible_total)

    def _raw_amount(self, eligible_total: Decimal) -> Decimal:
        raise NotImplementedError


@dataclass(frozen=True)
class PercentOff(Coupon):
    percent: Decimal = ZERO

    def __post_init__(self) -> None:
        if not 0 < self.percent <= 100:
            raise CouponError(f"{self.code}: percent must be between 0 and 100")

    def _raw_amount(self, eligible_total: Decimal) -> Decimal:
        return round_cents(eligible_total * self.percent / 100)


@dataclass(frozen=True)
class AmountOff(Coupon):
    amount: Decimal = ZERO

    def __post_init__(self) -> None:
        if self.amount <= 0:
            raise CouponError(f"{self.code}: amount must be positive")

    def _raw_amount(self, eligible_total: Decimal) -> Decimal:
        return round_cents(self.amount)


def coupon_from_config(code: str, spec: Mapping[str, object]) -> Coupon:
    """Build a coupon from a config entry such as ``{"percent": "10", "categories": ["food"]}``."""
    categories = spec.get("categories")
    common = {
        "code": code.upper(),
        "categories": frozenset(categories) if categories else None,
        "min_spend": to_money(str(spec.get("min_spend", "0"))),
    }
    if "percent" in spec and "amount" in spec:
        raise CouponError(f"{code}: give either percent or amount, not both")
    if "percent" in spec:
        return PercentOff(percent=to_money(str(spec["percent"])), **common)
    if "amount" in spec:
        return AmountOff(amount=to_money(str(spec["amount"])), **common)
    raise CouponError(f"{code}: coupon needs a percent or an amount")
