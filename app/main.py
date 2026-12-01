"""Svarklar – sanntidsstøtte i krevende intervjuer. FastAPI-app for Railway."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import auth
from .config import settings
from .db import create_store
from .engine.session import LiveSession
from .kb.embed import load_embedder
from .kb.parse import SUPPORTED, UnsupportedFile
from .kb.service import KnowledgeBase
from .llm import prompts
from .llm.client import LlmClient, explain
from .llm.mock import MockLlm
from .stt import soniox

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("svarklar")

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = await create_store(settings.database_url)
    kb = KnowledgeBase(store, None, "Laster embedding-modellen …")
    await kb.startup()
    llm = LlmClient(settings)
    app.state.store, app.state.kb, app.state.llm = store, kb, llm
    app.state.sessions = 0

    async def attach() -> None:
        loop = asyncio.get_running_loop()
        embedder, status = await loop.run_in_executor(
            None, load_embedder, settings.embed_backend, settings.model_dir, settings.embed_repo, settings.embed_file
        )
        await kb.attach_embedder(embedder, status)

    background = [asyncio.create_task(attach()), asyncio.create_task(llm.warm(force=True))]
    if not settings.access_code:
        log.warning("ACCESS_CODE er ikke satt: appen er stengt til den er lagt inn.")
    yield
    for task in background:
        task.cancel()
    await llm.aclose()
    await store.close()


app = FastAPI(title=settings.app_name, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "microphone=(self), camera=(), geolocation=()")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; connect-src 'self' ws: wss:; img-src 'self' data:; "
        "style-src 'self'; script-src 'self'; worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'self'",
    )
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


# ------------------------------------------------------------------ tilgang
def _same_origin(headers) -> bool:
    origin = headers.get("origin")
    if not origin:
        return True
    host = headers.get("x-forwarded-host") or headers.get("host") or ""
    return urlparse(origin).netloc == host


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "ukjent")


def require_auth(request: Request) -> None:
    if not auth.verify_token(request.cookies.get(auth.COOKIE_NAME)):
        raise HTTPException(status_code=401, detail="Ikke innlogget.")
    if request.method not in ("GET", "HEAD") and not _same_origin(request.headers):
        raise HTTPException(status_code=403, detail="Ugyldig opphav.")


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.post("/api/login")
async def login(request: Request):
    if not settings.access_code:
        raise HTTPException(status_code=503, detail="Tilgangskode er ikke satt opp. Legg inn ACCESS_CODE i Railway.")
    if not _same_origin(request.headers):
        raise HTTPException(status_code=403, detail="Ugyldig opphav.")
    key = _client_key(request)
    if auth.limiter.blocked(key):
        raise HTTPException(status_code=429, detail="For mange forsøk. Vent noen minutter.")
    try:
        body = await request.json()
    except ValueError:
        body = {}
    if not auth.check_code(str(body.get("code") or "")):
        auth.limiter.fail(key)
        raise HTTPException(status_code=401, detail="Feil tilgangskode.")
    auth.limiter.ok(key)
    response = JSONResponse({"ok": True})
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").startswith("https")
    response.set_cookie(
        auth.COOKIE_NAME, auth.make_token(), max_age=auth.COOKIE_MAX_AGE, httponly=True, secure=secure, samesite="lax", path="/"
    )
    return response


@app.post("/api/logout")
async def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(auth.COOKIE_NAME, path="/")
    return response


@app.get("/api/status")
async def status(request: Request):
    authed = auth.verify_token(request.cookies.get(auth.COOKIE_NAME))
    base = {"app": settings.app_name, "authed": authed, "access_configured": bool(settings.access_code)}
    if not authed:
        return base
    kb: KnowledgeBase = request.app.state.kb
    docs = await request.app.state.store.list_documents()
    base.update(settings.public_status())
    base["kb"] = {**kb.stats(), "documents": len(docs)}
    base["supported_files"] = list(SUPPORTED)
    base["max_upload_mb"] = settings.max_upload_mb
    return base


# ------------------------------------------------------------------ fagbase
@app.get("/api/kb/docs", dependencies=[Depends(require_auth)])
async def kb_docs(request: Request):
    return {"documents": await request.app.state.store.list_documents(), "stats": request.app.state.kb.stats()}


@app.post("/api/kb/upload", dependencies=[Depends(require_auth)])
async def kb_upload(request: Request, files: list[UploadFile] = File(...)):
    kb: KnowledgeBase = request.app.state.kb
    limit = settings.max_upload_mb * 1024 * 1024
    results = []
    for upload in files[:20]:
        name = os.path.basename(upload.filename or "dokument")
        data = await upload.read(limit + 1)
        if len(data) > limit:
            results.append({"filename": name, "ok": False, "error": f"Filen er større enn {settings.max_upload_mb} MB."})
            continue
        try:
            doc = await kb.ingest_file(name, data)
            results.append({"filename": name, "ok": True, **doc})
        except (UnsupportedFile, ValueError) as exc:
            results.append({"filename": name, "ok": False, "error": str(exc)})
        except Exception as exc:
            log.exception("Inntak feilet for en fil")
            results.append({"filename": name, "ok": False, "error": f"Klarte ikke å lese filen ({type(exc).__name__})."})
    return {"results": results, "stats": kb.stats()}


@app.post("/api/kb/text", dependencies=[Depends(require_auth)])
async def kb_text(request: Request):
    body = await request.json()
    title = str(body.get("title") or "").strip()[:200] or "Notat"
    text = str(body.get("text") or "")
    if len(text) > 2_000_000:
        raise HTTPException(status_code=413, detail="Teksten er for lang.")
    try:
        doc = await request.app.state.kb.ingest_text(title, text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, **doc}


@app.delete("/api/kb/docs/{doc_id}", dependencies=[Depends(require_auth)])
async def kb_delete(doc_id: int, request: Request):
    await request.app.state.kb.delete(doc_id)
    return {"ok": True}


@app.post("/api/kb/search", dependencies=[Depends(require_auth)])
async def kb_search(request: Request):
    body = await request.json()
    query = str(body.get("q") or "").strip()
    if not query:
        return {"hits": [], "timing": {}}
    hits, timing = await request.app.state.kb.search(query, k=settings.kb_top_k)
    return {
        "hits": [
            {
                "title": h.chunk.title,
                "text": h.chunk.text[:600],
                "dense": round(h.dense, 3) if h.dense is not None else None,
                "bm25": round(h.bm25, 2),
            }
            for h in hits
        ],
        "timing": timing,
    }


# ---------------------------------------------------------------- innstillinger
@app.get("/api/settings", dependencies=[Depends(require_auth)])
async def get_settings(request: Request):
    saved = await request.app.state.store.get_settings()
    return {
        "scenario": saved.get("scenario") or "",
        "style": saved.get("style") or "standard",
        "lang": saved.get("lang") or "bokmål",
        "default_scenario": prompts.DEFAULT_SCENARIO,
    }


@app.put("/api/settings", dependencies=[Depends(require_auth)])
async def put_settings(request: Request):
    body = await request.json()
    values = {}
    if "scenario" in body:
        values["scenario"] = str(body["scenario"])[:3000]
    if body.get("style") in prompts.STYLES:
        values["style"] = body["style"]
    if body.get("lang") in prompts.LANGS:
        values["lang"] = body["lang"]
    await request.app.state.store.set_settings(values)
    return {"ok": True}


# -------------------------------------------------------------------- diagnose
@app.post("/api/diag/llm", dependencies=[Depends(require_auth)])
async def diag_llm(request: Request):
    llm: LlmClient = request.app.state.llm
    if not llm.configured:
        return {"ok": False, "error": "LLM_API_KEY er ikke lagt inn i Railway."}
    try:
        return await llm.benchmark(prompts.BENCH_MESSAGES, runs=5)
    except Exception as exc:
        return {"ok": False, "error": explain(exc)}


@app.post("/api/diag/stt", dependencies=[Depends(require_auth)])
async def diag_stt():
    if not settings.stt_configured:
        return {"ok": False, "error": "SONIOX_API_KEY er ikke lagt inn i Railway."}
    return await soniox.probe(settings)


# ------------------------------------------------------------------- live-økt
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    if not auth.verify_token(ws.cookies.get(auth.COOKIE_NAME)) or not _same_origin(ws.headers):
        await ws.close(code=4401)
        return
    await ws.accept()
    queue: asyncio.Queue = asyncio.Queue(maxsize=4000)

    def emit(msg: dict) -> None:
        try:
            queue.put_nowait(msg)
        except asyncio.QueueFull:
            pass

    async def sender() -> None:
        while True:
            msg = await queue.get()
            if msg is None:
                return
            await ws.send_text(json.dumps(msg, ensure_ascii=False, separators=(",", ":")))

    sender_task = asyncio.create_task(sender())
    session: LiveSession | None = None
    counted = False
    try:
        while True:
            incoming = await ws.receive()
            if incoming["type"] == "websocket.disconnect":
                break
            data = incoming.get("bytes")
            if data is not None:
                if session is not None:
                    await session.handle_audio(data)
                continue
            text = incoming.get("text")
            if not text:
                continue
            try:
                msg = json.loads(text)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("t") == "start":
                if session is not None and not session._stopped:
                    continue
                if counted:
                    ws.app.state.sessions -= 1
                    counted = False
                if ws.app.state.sessions >= settings.max_sessions:
                    emit({"t": "err", "fatal": True, "msg": "For mange økter er åpne samtidig. Lukk en og prøv igjen."})
                    continue
                session = LiveSession(
                    emit,
                    kb=ws.app.state.kb,
                    llm=ws.app.state.llm,
                    cfg=settings,
                    store=ws.app.state.store,
                    mock_llm_factory=MockLlm,
                )
                mode = str(msg.get("mode") or "mic")
                speed = 1.0
                if mode == "demo":  # demoen kan spilles raskere; mikrofon er alltid sanntid
                    try:
                        speed = min(8.0, max(0.5, float(msg.get("speed") or 1.0)))
                    except (TypeError, ValueError):
                        speed = 1.0
                if await session.start(mode, speed=speed):
                    ws.app.state.sessions += 1
                    counted = True
                else:
                    session = None
            elif session is not None:
                await session.handle_message(msg)
            elif msg.get("t") == "ping":
                emit({"t": "pong", "ts": msg.get("ts")})
    except Exception as exc:  # brutt forbindelse o.l.
        log.info("WebSocket avsluttet: %s", type(exc).__name__)
    finally:
        if session is not None:
            await session.stop("")
        if counted:
            ws.app.state.sessions -= 1
        emit(None)  # type: ignore[arg-type]
        try:
            await asyncio.wait_for(sender_task, timeout=2)
        except Exception:
            sender_task.cancel()


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
