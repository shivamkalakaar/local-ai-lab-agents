# Invoicer

Carts, coupons, sales tax / VAT and refunds for a small online shop.

- `invoicer/catalog.py`: products and carts
- `invoicer/discounts.py`: percentage and fixed-amount coupons
- `invoicer/tax.py`: tax rates and rounding rules per region
- `invoicer/invoice.py`: builds an invoice from a cart
- `invoicer/refunds.py`: refunds for returned items
- `invoicer/render.py`: plain-text receipts

All money is `decimal.Decimal`, rounded half-up to the cent.

```bash
pip install -r requirements.txt
python -m pytest -q
```
