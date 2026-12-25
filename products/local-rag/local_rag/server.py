"""HTTP interface. Host, token and cookie policy adapted from Local Coder coder/server.py.

A server holds either a fixed index (the Legal and Finance versions) or one private upload session (the General
version). Search and answer requests may name the documents to use (`docs`); then no router runs."""
import json
import re
import secrets
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from .index import public
from .ingest import IngestError
from .search import MAX_CHOSEN

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
DocList = Annotated[list[Annotated[str, StringConstraints(min_length=1, max_length=300)]],
                    Field(max_length=MAX_CHOSEN)]
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
DNS = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+")
COOKIE = "local_rag_session"
HEADER = "x-local-rag-token"
FILE_NAME = re.compile(r"[^/\\\x00-\x1f]{1,200}")


class SearchInput(BaseModel):
    query: QueryText
    k: int = Field(10, ge=1, le=100)
    doc: str | None = None
    docs: DocList | None = None


class AnswerInput(BaseModel):
    query: QueryText
    mode: Literal["pipeline", "agent"]
    docs: DocList | None = None


def create_app(search, rag, token, public_host=None, static=None, preset=None, session=None):
    if len(token) < 32:
        raise ValueError("LOCAL_RAG_TOKEN requires at least 32 characters")
    if public_host:
        public_host = public_host.lower()
        if public_host != "localhost" and not DNS.fullmatch(public_host):
            raise ValueError("Invalid public DNS host")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def valid(value):
        return secrets.compare_digest(value.encode("utf-8"), token.encode("utf-8"))

    def services(need=True):
        """The search and answer services in use. A session has none until its first upload."""
        if session is None:
            return search, rag
        if need and session.search is None:
            raise HTTPException(409, "Upload a document first")
        return session.search, session.rag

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
            valid(request.headers.get(HEADER, "")) or valid(request.cookies.get(COOKIE, ""))
        ):
            return JSONResponse({"error": "Authentication required"}, status_code=401)
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/api/health")
    def health():
        found, answers = services(need=False)
        model_ready = bool(answers and answers.model.ready()) if session is None else bool(
            session.model and session.model.ready())
        if found is None:
            return dict(search_ready=session.embedder is not None, model_ready=model_ready, corpus="session",
                        documents=0, sentences=0)
        m = found.index.manifest
        return dict(search_ready=found.index.embedder is not None, model_ready=model_ready, corpus=m["corpus"],
                    documents=m["documents"], sentences=m["sentences"])

    @app.get("/api/config")
    def config():
        return dict(preset=preset.config() if preset else None, uploads=session is not None,
                    limits=session.usage()["limits"] if session else None)

    @app.get("/api/docs")
    def docs(q: str = "", limit: int = Query(50, ge=1, le=1000)):
        found, _ = services(need=False)
        if found is None:
            return {"documents": []}
        rows = sorted(found.index.meta.values(), key=lambda d: (d["title"].casefold(), d["doc_id"]))
        return {"documents": [public(d) for d in rows
                              if q.casefold() in (d["title"] + " " + d["doc_id"]).casefold()][:limit]}

    @app.get("/api/doc")
    def document(doc_id: str, start: int = Query(0, ge=0), end: int | None = Query(None, ge=0)):
        found, _ = services()
        if doc_id not in found.index.meta:
            raise HTTPException(404, "Document not found")
        if end is not None and end < start:
            raise HTTPException(422, "End precedes start")
        return found.index.window(doc_id, start, end)

    @app.post("/api/search")
    def retrieve(body: SearchInput):
        found, _ = services()
        if body.doc is not None and body.doc not in found.index.meta:
            raise HTTPException(404, "Document not found")
        try:
            return found.search(body.query, body.k, body.doc, body.docs)
        except KeyError as error:
            raise HTTPException(404, f"Document not found: {error.args[0]}") from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

    @app.post("/api/answer")
    def answer(body: AnswerInput):
        found, answers = services()
        if not answers:
            raise HTTPException(503, "Answer model is unavailable")
        try:
            chosen = found.chosen(body.docs)
        except KeyError as error:
            raise HTTPException(404, f"Document not found: {error.args[0]}") from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

        def records():
            for event in answers.events(body.query, body.mode, docs=chosen or None):
                yield "data: " + json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n\n"
        return StreamingResponse(records(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    if session is not None:
        @app.get("/api/files")
        def files():
            return session.listing()

        @app.put("/api/files")
        async def upload(request: Request, name: str = Query(..., max_length=200)):
            """The request body is the file. Its signature, size and the session limits are checked."""
            if not FILE_NAME.fullmatch(name):
                raise HTTPException(422, "Invalid file name")
            declared = request.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > session.limits.file_bytes:
                raise HTTPException(413, f"Files are limited to {session.limits.file_bytes // 2**20} MB.")
            data = bytearray()
            async for part in request.stream():
                data += part
                if len(data) > session.limits.file_bytes:
                    raise HTTPException(413, f"Files are limited to {session.limits.file_bytes // 2**20} MB.")
            try:
                from starlette.concurrency import run_in_threadpool
                row = await run_in_threadpool(session.add, name, bytes(data))
            except IngestError as error:
                raise HTTPException(error.status, str(error)) from None
            return dict(document=row, **session.usage())

        @app.delete("/api/files")
        def remove(doc_id: str):
            try:
                session.remove(doc_id)
            except KeyError:
                raise HTTPException(404, "Document not found") from None
            return session.listing()

        @app.delete("/api/session")
        def end():
            session.close()
            return dict(ended=True)

    path = Path(static) if static else Path(__file__).parent / "static"
    if not path.exists() and static is None:
        path = Path(__file__).parents[1] / "web/out"
    if path.is_dir():
        app.mount("/", StaticFiles(directory=path, html=True))
    return app
