"""Invite codes for the hosted Legal RAG demonstration, adapted from products/local-coder/hosted/codes.py.
A code is printed once; only its SHA-256 is stored, in this demonstration's own Dict, tagged "lr-demo". Local Coder
codes do not admit Legal RAG sessions, and the reverse.

    python hosted/codes.py add --label "Partner A" --limit 3
    python hosted/codes.py list
    python hosted/codes.py revoke --label "Partner A"
"""
import argparse
import secrets
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger  # noqa: E402

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I
PRODUCT = "lr-demo"  # same value as modal_app.PRODUCT
state = modal.Dict.from_name("legal-rag-demo-state", create_if_missing=True)  # modal_app.STATE_DICT
shared = modal.Dict.from_name(ledger.SHARED_DICT, create_if_missing=True)


def codes():
    return [(k, v) for k, v in state.items() if str(k).startswith("code:") and v.get("product") == PRODUCT]


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("--label", required=True)
    add.add_argument("--limit", type=int, default=3)
    sub.add_parser("list")
    revoke = sub.add_parser("revoke")
    revoke.add_argument("--label", required=True)
    args = parser.parse_args()
    if args.cmd == "add":
        if any(v["label"] == args.label for _, v in codes()):
            raise SystemExit("A code with this label exists. Choose another label.")
        raw = "".join(secrets.choice(ALPHABET) for _ in range(12))
        code = "-".join(raw[i:i + 4] for i in range(0, 12, 4))
        state.put(f"code:{ledger.code_hash(code)}", {"label": args.label, "limit": args.limit, "used": 0,
                                                      "product": PRODUCT, "created": time.strftime("%Y-%m-%d"),
                                                      "revoked": False})
        print(f"{code}   ({args.label}, {args.limit} sessions). Shown once; store it now.")
    elif args.cmd == "list":
        for _, v in sorted(codes(), key=lambda kv: kv[1]["created"]):
            flag = " revoked" if v.get("revoked") else ""
            print(f"{v['label']:<28} {v['used']}/{v['limit']} sessions  created {v['created']}{flag}")
        book = ledger.book(shared, ledger.ledger_key())
        print(f"This month (both demonstrations): {book['sessions']} sessions, ${book['dollars']:.2f} booked of "
              f"${ledger.DOLLAR_CAP:.0f}. Legal RAG: {book.get('lr_sessions', 0)} sessions, "
              f"${book.get('lr_dollars', 0.0):.2f}.")
    else:
        hits = [(k, v) for k, v in codes() if v["label"] == args.label]
        if not hits:
            raise SystemExit("No code with that label.")
        for k, v in hits:
            v["revoked"] = True
            state.put(k, v)
        print(f"Revoked {len(hits)} code(s).")


if __name__ == "__main__":
    main()
