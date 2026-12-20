"""HTTP interface. Host, token and cookie policy adapted from Local Coder coder/server.py."""
import json
import re
import secrets
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
DNS = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+")
COOKIE = "legal_rag_session"


class SearchInput(BaseModel):
    query: QueryText
    k: int = Field(10, ge=1, le=100)
    doc: str | None = None


class AnswerInput(BaseModel):
    query: QueryText
    mode: Literal["pipeline", "agent"]


def create_app(search, rag, token, public_host=None, static=None):
    if len(token) < 32:
        raise ValueError("LEGAL_RAG_TOKEN requires at least 32 characters")
    if public_host:
        public_host = public_host.lower()
        if public_host != "localhost" and not DNS.fullmatch(public_host):
            raise ValueError("Invalid public DNS host")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def valid(value):
        return secrets.compare_digest(value.encode("utf-8"), token.encode("utf-8"))

    @app.middleware("http")
    async def access(request: Request, call_next):
        hosts = request.headers.getlist("host")
        match = re.fullmatch(r"(\[::1\]|[A-Za-z0-9.-]+)(?::(\d{1,5}))?", hosts[0]) if len(hosts) == 1 else None
        if not match or (match[2] and not 0 < int(match[2]) < 65536):
            return JSONResponse({"error": "Invalid Host"}, status_code=403)
        host = match[1].strip("[]").lower()
        if host not in LOOPBACK and host != public_host:
            return JSONResponse({"error": "Host refused"}, status_code=403)
        if "token" in request.query_params:
            if request.method != "GET" or not valid(request.query_params["token"]):
                return JSONResponse({"error": "Invalid login"}, status_code=401)
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(COOKIE, token, path="/api/", httponly=True, samesite="strict", secure=host not in LOOPBACK)
            response.headers["Referrer-Policy"] = "no-referrer"
        elif request.url.path.startswith("/api/") and not (
            valid(request.headers.get("x-legal-rag-token", "")) or valid(request.cookies.get(COOKIE, ""))
        ):
            return JSONResponse({"error": "Authentication required"}, status_code=401)
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/api/health")
    def health():
        m = search.index.manifest
        return dict(search_ready=search.index.embedder is not None, model_ready=bool(rag and rag.model.ready()),
                    corpus=m["corpus"], documents=m["documents"], sentences=m["sentences"])

    @app.get("/api/docs")
    def docs(q: str = "", limit: int = Query(50, ge=1, le=1000)):
        rows = sorted(search.index.meta.values(), key=lambda d: (d["title"].casefold(), d["doc_id"]))
        return {"documents": [{k: v for k, v in d.items() if k != "summary"} for d in rows
                              if q.casefold() in (d["title"] + " " + d["doc_id"]).casefold()][:limit]}

    @app.get("/api/doc")
    def document(doc_id: str, start: int = Query(0, ge=0), end: int | None = Query(None, ge=0)):
        if doc_id not in search.index.meta:
            raise HTTPException(404, "Document not found")
        if end is not None and end < start:
            raise HTTPException(422, "End precedes start")
        return search.index.window(doc_id, start, end)

    @app.post("/api/search")
    def retrieve(body: SearchInput):
        if body.doc is not None and body.doc not in search.index.meta:
            raise HTTPException(404, "Document not found")
        return search.search(body.query, body.k, body.doc)

    @app.post("/api/answer")
    def answer(body: AnswerInput):
        if not rag:
            raise HTTPException(503, "Answer model is unavailable")
        def records():
            for event in rag.events(body.query, body.mode):
                yield "data: " + json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n\n"
        return StreamingResponse(records(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    path = Path(static) if static else Path(__file__).parent / "static"
    if not path.exists() and static is None:
        path = Path(__file__).parents[1] / "web/out"
    if path.is_dir():
        app.mount("/", StaticFiles(directory=path, html=True))
    return app
