"""Products and shopping carts."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable, Iterator, Mapping

from .money import round_cents, to_money

CATEGORIES = frozenset({"general", "food", "books", "digital"})


class UnknownProduct(KeyError):
    pass


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    unit_price: Decimal
    category: str = "general"

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.sku}: unknown category {self.category!r}")
        if self.unit_price < 0:
            raise ValueError(f"{self.sku}: price cannot be negative")


class Catalog:
    def __init__(self, products: Iterable[Product] = ()) -> None:
        self._products: dict[str, Product] = {}
        for product in products:
            self.add(product)

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, str]]) -> "Catalog":
        """Build a catalog from rows such as those read by ``csv.DictReader``."""
        return cls(
            Product(
                sku=row["sku"].strip(),
                name=row["name"].strip(),
                unit_price=to_money(row["price"]),
                category=row.get("category", "general").strip() or "general",
            )
            for row in rows
        )

    def add(self, product: Product) -> None:
        if product.sku in self._products:
            raise ValueError(f"duplicate sku {product.sku}")
        self._products[product.sku] = product

    def get(self, sku: str) -> Product:
        try:
            return self._products[sku]
        except KeyError:
            raise UnknownProduct(sku) from None

    def __contains__(self, sku: object) -> bool:
        return sku in self._products

    def __len__(self) -> int:
        return len(self._products)


@dataclass
class CartLine:
    product: Product
    quantity: int

    @property
    def amount(self) -> Decimal:
        return round_cents(self.product.unit_price * self.quantity)


@dataclass
class Cart:
    catalog: Catalog
    _lines: dict[str, CartLine] = field(default_factory=dict)

    def add(self, sku: str, quantity: int = 1) -> CartLine:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        product = self.catalog.get(sku)
        line = self._lines.get(sku)
        if line is None:
            line = self._lines[sku] = CartLine(product, 0)
        line.quantity += quantity
        return line

    def remove(self, sku: str, quantity: int | None = None) -> None:
        line = self._lines.get(sku)
        if line is None:
            raise UnknownProduct(sku)
        if quantity is None or quantity >= line.quantity:
            del self._lines[sku]
        else:
            line.quantity -= quantity

    def __iter__(self) -> Iterator[CartLine]:
        return iter(self._lines.values())

    def __len__(self) -> int:
        return len(self._lines)

    @property
    def is_empty(self) -> bool:
        return not self._lines
