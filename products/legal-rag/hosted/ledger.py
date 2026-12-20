"""Spending ledger shared with the hosted Local Coder demonstration, and session accounting.

Both demonstrations book their GPU sessions under the same key, ledger:YYYY-MM, in Local Coder's Modal Dict
(SHARED_DICT), so that together they stay within one monthly cap of DOLLAR_CAP. The book keeps Local Coder's format,
{"dollars": float, "sessions": int}. Legal RAG adds "lr_dollars" and "lr_sessions" for attribution; Local Coder's
broker loads the whole book, changes its own fields and writes the whole book back, so it keeps these fields.

A session reserves the cost of RESERVED_SECONDS when it starts. When it ends, the reservation is replaced by the
cost of the time it ran (settle). A session whose Sandbox could not be created is refunded in full (refund).

This module has no Modal dependency: a store is anything with get(key) and put(key, value), such as a modal.Dict,
so the arithmetic is tested offline (tests/test_hosted.py).
"""
import hashlib
import time

SHARED_DICT = "local-coder-demo-state"  # Local Coder's Dict; Legal RAG uses only its ledger:YYYY-MM keys
DOLLAR_CAP = 25.0                       # the same cap as products/local-coder/hosted/modal_app.py
SESSION_SECONDS = 20 * 60
RESERVED_SECONDS = SESSION_SECONDS + 60
# Estimate per Sandbox-second, from Modal's pricing page on 2026-12-11: L40S $0.000553 + 4 cores x $0.00003942
# + 16 GiB x $0.00000667 = $0.000817, rounded up. Replace it with the measured rate after the smoke run.
DOLLARS_PER_SECOND = 0.00085


class CapReached(Exception):
    pass


def ledger_key(when=None):
    return "ledger:" + time.strftime("%Y-%m", time.gmtime(time.time() if when is None else when))


def book(store, key):
    return store.get(key) or {"dollars": 0.0, "sessions": 0}


def micro(value):
    # Micro-dollar rounding keeps a reservation followed by its refund exact.
    return round(value, 6)


def would_exceed(store, key, rate=DOLLARS_PER_SECOND, cap=DOLLAR_CAP):
    return book(store, key)["dollars"] + RESERVED_SECONDS * rate > cap


def adjust(store, key, dollars, sessions):
    entry = book(store, key)
    entry["dollars"] = micro(entry["dollars"] + dollars)
    entry["sessions"] = entry.get("sessions", 0) + sessions
    entry["lr_dollars"] = micro(entry.get("lr_dollars", 0.0) + dollars)
    entry["lr_sessions"] = entry.get("lr_sessions", 0) + sessions
    store.put(key, entry)
    return entry


def reserve(store, key, rate=DOLLARS_PER_SECOND, cap=DOLLAR_CAP):
    """Book a full session, or raise CapReached and leave the ledger unchanged. Returns the amount booked."""
    if would_exceed(store, key, rate, cap):
        raise CapReached(key)
    amount = micro(RESERVED_SECONDS * rate)
    adjust(store, key, amount, 1)
    return amount


def refund(store, key, amount):
    """Return a reservation in full, for a session that never started."""
    adjust(store, key, -amount, -1)


def settle(store, record, ended_at):
    """Replace a session's reservation with the cost of the time it ran (at most the reservation).

    The record carries the ledger key, the rate and the amount reserved at the start, so a later change of the rate
    does not distort the settlement. Settling twice has no effect. Returns the cost of the session."""
    if record.get("settled"):
        return record["dollars"]
    used = min(max(ended_at - record["created"], 0.0), RESERVED_SECONDS)
    cost = micro(used * record["rate"])
    adjust(store, record["ledger"], cost - record["reserved"], 0)
    record.update(settled=True, seconds=round(used), dollars=cost)
    return cost


def close_session(ledger, state, key, record, ended_at, return_use=False):
    """Settle a session, free its invite code for a new session, and optionally give the code's use back
    (for a session that failed before search was available). Idempotent."""
    if not record.get("settled"):
        settle(ledger, record, ended_at)
        if return_use:
            entry = state.get(f"code:{record['code']}")
            if entry and entry["used"] > 0:
                entry["used"] -= 1
                state.put(f"code:{record['code']}", entry)
            record["use_returned"] = True
        state.put(f"sess:{key}", record)
    if state.get(f"live:{record['code']}") == key:
        state.pop(f"live:{record['code']}")
    return record


def code_hash(code):
    """Invite codes look like ABCD-EFGH-JKLM; case, spaces and dashes are ignored. Only this hash is stored.
    Same normalization as products/local-coder/hosted/codes.py."""
    return hashlib.sha256("".join(code.split()).replace("-", "").upper().encode()).hexdigest()
