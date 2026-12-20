import json

from eval.sft_build import select

CASE = dict(id="cuad/1", snippets=[dict(file_path="d.txt", span=[0, 20])])
PRESENTED = {"d.1": ["d.txt", 0, 10], "d.2": ["d.txt", 10, 20], "d.3": ["d.txt", 20, 30]}


def row(sids, hinted=False, retries=0, presented=PRESENTED):
    reply = "```json\n" + json.dumps({"claims": [{"text": "t", "sids": ["S1"]}] if sids else []}) + "\n```"
    return dict(id="cuad/1", errors=[], claims=[dict(text="t", sids=sids, supported=True, score=.9)] if sids else [],
                trace=dict(messages=[dict(role="system", content="s"), dict(role="user", content="q")], reply=reply,
                           retries=retries, presented=presented, hinted=hinted))


def test_plain_kept_when_close_to_gold():
    ex, reason = select(CASE, row(["d.1"]), None)
    assert reason == "plain" and ex["messages"][-1]["content"].startswith('{"claims"')


def test_hinted_used_when_plain_misses():
    ex, reason = select(CASE, row(["d.3"]), row(["d.1", "d.2"], hinted=True))
    assert reason == "hinted" and ex["source"] == "hinted"
    assert select(CASE, row(["d.3"]), row(["d.1"], hinted=True))[1] == "dropped"


def test_retry_and_unretrieved_gold():
    assert select(CASE, row(["d.1"], retries=1), None)[1] == "dropped"
    none_shown = {"d.3": ["d.txt", 20, 30]}
    assert select(CASE, row([], presented=none_shown), None)[1] == "plain-empty"
    assert select(CASE, row(["d.3"], presented=none_shown), None)[1] == "dropped"
