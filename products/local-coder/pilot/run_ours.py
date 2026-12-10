"""Run Local Coder on one task. Usage: python run_ours.py <spec.json>"""

import json
import sys
from pathlib import Path

spec = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, spec["local_coder"])

import httpx  # noqa: E402

from coder.llm import Client  # noqa: E402
from coder.loop import Session  # noqa: E402


class Redirect(httpx.AsyncHTTPTransport):
    """Keep the client in its normal OpenRouter mode, but deliver requests to the local proxy."""

    def __init__(self, base):
        super().__init__()
        self.base = httpx.URL(base)

    async def handle_async_request(self, request):
        request.url = request.url.copy_with(
            scheme=self.base.scheme, host=self.base.host, port=self.base.port,
            path=self.base.path.rstrip("/") + request.url.path,
        )
        request.headers["host"] = f"{self.base.host}:{self.base.port}"
        return await super().handle_async_request(request)


rundir = Path(spec["rundir"])
client = Client(
    "https://openrouter.ai/api/v1",
    provider="primeintellect/fp4",
    api_key="proxy-holds-the-real-key",
    dollar_cap=1.0,
    transport=Redirect(spec["proxy_root"]),
)
with (rundir / "events.jsonl").open("w") as log:
    session = Session(
        client,
        spec["work"],
        rundir / "state",
        test_cmd=spec["test_cmd"],
        auto=True,  # no human in the loop; deny rules still apply
        max_calls=60,
        max_tokens=8192,
        timeout=spec["cmd_timeout"],
        emit=lambda e: (log.write(json.dumps(e, default=str) + "\n"), log.flush()),
    )
    outcome = session.send(spec["task"])

(rundir / "result.json").write_text(json.dumps({
    "status": outcome.status,
    "calls": outcome.calls,
    "malformed": outcome.malformed,
    "final_text": outcome.text[:3000],
}))
