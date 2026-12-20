from legal_rag import models


class Response:
    def raise_for_status(self):
        return self

    def json(self):
        return dict(choices=[dict(message=dict(content="{}"))], usage={})


def sent(monkeypatch, generator, **kw):
    calls = []
    monkeypatch.setattr(models.httpx, "post", lambda url, json, timeout: calls.append((json, timeout)) or Response())
    generator.complete([dict(role="user", content="q")], **kw)
    return calls[0]


def test_default_request_is_unchanged(monkeypatch):
    body, timeout = sent(monkeypatch, models.Generator("http://x/v1"))
    assert body["max_tokens"] == 1600 and body["chat_template_kwargs"] == {"enable_thinking": False} and timeout == 240


def test_thinking_arm(monkeypatch):
    body, timeout = sent(monkeypatch, models.Generator("http://x/v1", thinking=True, max_tokens=8192))
    assert body["max_tokens"] == 8192 and body["chat_template_kwargs"] == {"enable_thinking": True} and timeout == 900
    body, _ = sent(monkeypatch, models.Generator("http://x/v1", thinking=True, max_tokens=8192), max_tokens=160)
    assert body["max_tokens"] == 160
