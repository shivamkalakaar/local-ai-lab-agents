"""Offline checks of the hosted demonstration: ledger arithmetic, session accounting and the stage protocol.
No Modal call is made; stores, processes, probes and the clock are fakes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "hosted"))
import ledger  # noqa: E402
import supervisor  # noqa: E402

RATE = ledger.DOLLARS_PER_SECOND
RESERVED = ledger.RESERVED_SECONDS


class Store(dict):
    """The subset of modal.Dict used by the broker."""
    def put(self, key, value):
        self[key] = value

    def pop(self, key, default=None):
        return super().pop(key, default)


def test_shared_key_and_local_coder_format():
    assert ledger.SHARED_DICT == "local-coder-demo-state" and ledger.DOLLAR_CAP == 25.0
    assert ledger.ledger_key(1796947200) == "ledger:2026-12"  # 2026-12-11 00:00 UTC
    store = Store({"ledger:2026-12": {"dollars": 9.18, "sessions": 12, "note": "kept"}})
    amount = ledger.reserve(store, "ledger:2026-12")
    assert amount == ledger.micro(RESERVED * RATE)
    assert store["ledger:2026-12"] == {"dollars": ledger.micro(9.18 + amount), "sessions": 13, "note": "kept",
                                       "lr_dollars": amount, "lr_sessions": 1}


def test_reserve_settle_and_refund_arithmetic():
    store, key = Store(), "ledger:2026-12"
    amount = ledger.reserve(store, key)
    record = {"created": 1000.0, "ledger": key, "rate": RATE, "reserved": amount}
    assert ledger.settle(store, record, 1000.0 + 300) == ledger.micro(300 * RATE)
    assert store[key]["dollars"] == ledger.micro(300 * RATE) and store[key]["sessions"] == 1
    assert record["settled"] and record["seconds"] == 300
    assert ledger.settle(store, record, 9999.0) == ledger.micro(300 * RATE)  # settling twice changes nothing
    assert store[key]["dollars"] == ledger.micro(300 * RATE)
    # Time is clipped to the reservation, and a clock that runs backwards books nothing.
    for ended, seconds in ((1000.0 + 10 * RESERVED, RESERVED), (900.0, 0)):
        book = Store()
        amount = ledger.reserve(book, key)
        record = {"created": 1000.0, "ledger": key, "rate": RATE, "reserved": amount}
        ledger.settle(book, record, ended)
        assert book[key]["dollars"] == ledger.micro(seconds * RATE) and book[key]["lr_dollars"] == book[key]["dollars"]
    # A refund returns the reservation exactly, including the session count.
    store = Store({key: {"dollars": 9.18, "sessions": 12}})
    ledger.refund(store, key, ledger.reserve(store, key))
    assert store[key] == {"dollars": 9.18, "sessions": 12, "lr_dollars": 0.0, "lr_sessions": 0}


def test_cap_refuses_without_booking():
    key = "ledger:2026-12"
    room = ledger.DOLLAR_CAP - RESERVED * RATE
    store = Store({key: {"dollars": room, "sessions": 20}})
    assert not ledger.would_exceed(store, key)
    ledger.reserve(store, key)  # exactly at the cap is allowed
    store = Store({key: {"dollars": room + .01, "sessions": 20}})
    assert ledger.would_exceed(store, key)
    with pytest.raises(ledger.CapReached):
        ledger.reserve(store, key)
    assert store[key] == {"dollars": room + .01, "sessions": 20}


def test_close_session_returns_code_use_and_frees_live_slot():
    key = "ledger:2026-12"
    shared, state = Store(), Store()
    digest = ledger.code_hash("abcd-efgh-jkmn")
    assert digest == ledger.code_hash(" ABCDEFGHJKMN ")
    state[f"code:{digest}"] = {"used": 2, "limit": 3, "product": "lr-demo"}
    amount = ledger.reserve(shared, key)
    record = {"code": digest, "created": 0.0, "ledger": key, "rate": RATE, "reserved": amount, "settled": False}
    state[f"live:{digest}"] = "s1"
    ledger.close_session(shared, state, "s1", record, 120.0, return_use=True)
    assert state[f"code:{digest}"]["used"] == 1 and f"live:{digest}" not in state
    assert state["sess:s1"]["settled"] and shared[key]["dollars"] == ledger.micro(120 * RATE)
    ledger.close_session(shared, state, "s1", state["sess:s1"], 999.0, return_use=True)  # idempotent
    assert state[f"code:{digest}"]["used"] == 1 and shared[key]["dollars"] == ledger.micro(120 * RATE)


class Process:
    def __init__(self, exits_at=None, clock=None):
        self.exits_at, self.clock = exits_at, clock

    def poll(self):
        return 1 if self.exits_at is not None and self.clock() >= self.exits_at else None


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def run_supervisor(tmp_path, search_at=5, model_at=40, answer_at=42, llama_exit=None, host="lr.example.modal.host"):
    clock = Clock()
    stages = supervisor.StageFile(tmp_path / "run")
    started = {}

    def start_server(public_host):
        started["host"] = public_host
        return Process(clock=clock)

    result = supervisor.supervise(
        stages, start_llama=lambda: Process(llama_exit, clock), wait_host=lambda seconds: host,
        start_server=start_server, search_ready=lambda: clock() >= search_at,
        model_ready=lambda: clock() >= model_at, answer_ready=lambda: clock() >= answer_at,
        now=clock, sleep=clock.sleep)
    log = [line.split(" ", 1)[1] for line in (tmp_path / "run" / "stages").read_text().splitlines()]
    return result, stages, log, started


def test_stage_protocol_order_and_atomic_file(tmp_path):
    result, stages, log, started = run_supervisor(tmp_path)
    assert result is not None and started["host"] == "lr.example.modal.host"
    assert log == list(supervisor.STAGES) and stages.read() == "ready"
    assert not (tmp_path / "run" / "state.tmp").exists()
    assert [supervisor.link_ready(s) for s in supervisor.STAGES] == [False, True, True, True]
    assert not supervisor.link_ready("scheduling") and not supervisor.link_ready("failed: model not ready")
    with pytest.raises(ValueError):
        stages.write("loading")


def test_stage_failures(tmp_path):
    # The generator exits while loading: search keeps its stage, then the session is marked failed.
    result, stages, log, _ = run_supervisor(tmp_path / "a", llama_exit=20)
    assert result is None and log[:2] == ["loading-index", "search-ready"]
    assert stages.read() == "failed: a server exited before model readiness"
    # The broker never writes the tunnel host.
    result, stages, log, started = run_supervisor(tmp_path / "b", host=None)
    assert result is None and log == ["loading-index", "failed: no public host"] and not started
    # The index never becomes searchable within the limit.
    result, stages, log, _ = run_supervisor(tmp_path / "c", search_at=10 ** 6)
    assert result is None and stages.read().startswith("failed: search readiness not reached within")
