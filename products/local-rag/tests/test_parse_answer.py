import pytest

from local_rag.cite import parse_answer


def test_bare_object():
    assert parse_answer('{"claims": []}') == {"claims": []}


def test_fenced_object():
    text = 'Here is the answer.\n```json\n{"claims": [{"text": "A claim", "sids": ["S1"]}]}\n```'
    assert parse_answer(text)["claims"][0]["sids"] == ["S1"]


@pytest.mark.parametrize("text", ["", "   ", "no json here", "{not json}"])
def test_rejects_non_json(text):
    with pytest.raises(ValueError):
        parse_answer(text)
