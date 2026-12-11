"""Invite codes for the hosted Local Coder demonstration. A code is printed once; only its SHA-256 is stored.

    python hosted/codes.py add --label "YC partner A" --limit 3
    python hosted/codes.py list
    python hosted/codes.py revoke --label "YC partner A"
"""
import argparse
import hashlib
import secrets
import time

import modal

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I
state = modal.Dict.from_name("local-coder-demo-state", create_if_missing=True)


def code_hash(code: str) -> str:  # same as modal_app.code_hash
    return hashlib.sha256("".join(code.split()).replace("-", "").upper().encode()).hexdigest()


def codes():
    return [(k, v) for k, v in state.items() if str(k).startswith("code:")]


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
        state.put(f"code:{code_hash(code)}", {"label": args.label, "limit": args.limit, "used": 0,
                                               "created": time.strftime("%Y-%m-%d"), "revoked": False})
        print(f"{code}   ({args.label}, {args.limit} sessions). Shown once; store it now.")
    elif args.cmd == "list":
        for _, v in sorted(codes(), key=lambda kv: kv[1]["created"]):
            flag = " revoked" if v.get("revoked") else ""
            print(f"{v['label']:<28} {v['used']}/{v['limit']} sessions  created {v['created']}{flag}")
        book = state.get(f"ledger:{time.strftime('%Y-%m', time.gmtime())}") or {"dollars": 0.0, "sessions": 0}
        print(f"This month: {book['sessions']} sessions, ${book['dollars']:.2f} booked (cap in modal_app.DOLLAR_CAP)")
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
