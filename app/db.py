"""Lagring: Postgres på Railway (DATABASE_URL), ellers et flyktig minnelager.

Fagbasen lagres som dokumenter + tekstbiter med embedding (float32 som bytea).
Selve søket skjer i minnet (se kb/index.py); databasen er kilden til sannhet.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger("svarklar.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id BIGSERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT,
    n_chars INT NOT NULL DEFAULT 0,
    n_chunks INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'indexing',
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord INT NOT NULL,
    text TEXT NOT NULL,
    embedding BYTEA,
    embed_model TEXT
);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks(document_id);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


@dataclass
class ChunkRow:
    id: int
    document_id: int
    ord: int
    text: str
    embedding: bytes | None
    embed_model: str | None
    title: str


class MemoryStore:
    """Brukes lokalt og hvis DATABASE_URL mangler. Ingenting overlever omstart."""

    persistent = False

    def __init__(self) -> None:
        self._docs: dict[int, dict] = {}
        self._chunks: dict[int, ChunkRow] = {}
        self._settings: dict[str, Any] = {}
        self._doc_seq = 0
        self._chunk_seq = 0

    async def init(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def list_documents(self) -> list[dict]:
        return sorted(self._docs.values(), key=lambda d: d["id"], reverse=True)

    async def add_document(self, title: str, filename: str | None, n_chars: int) -> int:
        self._doc_seq += 1
        self._docs[self._doc_seq] = {
            "id": self._doc_seq,
            "title": title,
            "filename": filename,
            "n_chars": n_chars,
            "n_chunks": 0,
            "status": "indexing",
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return self._doc_seq

    async def finish_document(self, doc_id: int, status: str, n_chunks: int, error: str | None = None) -> None:
        if doc_id in self._docs:
            self._docs[doc_id].update(status=status, n_chunks=n_chunks, error=error)

    async def delete_document(self, doc_id: int) -> None:
        self._docs.pop(doc_id, None)
        for cid in [c.id for c in self._chunks.values() if c.document_id == doc_id]:
            self._chunks.pop(cid, None)

    async def add_chunks(self, doc_id: int, rows: list[tuple[int, str, bytes | None, str | None]]) -> list[int]:
        ids = []
        title = self._docs[doc_id]["title"]
        for ord_, text, emb, model in rows:
            self._chunk_seq += 1
            self._chunks[self._chunk_seq] = ChunkRow(self._chunk_seq, doc_id, ord_, text, emb, model, title)
            ids.append(self._chunk_seq)
        return ids

    async def load_chunks(self) -> list[ChunkRow]:
        return sorted(self._chunks.values(), key=lambda c: c.id)

    async def update_embeddings(self, items: list[tuple[int, bytes, str]]) -> None:
        for cid, emb, model in items:
            if cid in self._chunks:
                self._chunks[cid].embedding = emb
                self._chunks[cid].embed_model = model

    async def get_settings(self) -> dict:
        return dict(self._settings)

    async def set_settings(self, values: dict) -> None:
        self._settings.update(values)


class PgStore:
    persistent = True

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._pool = None

    async def init(self) -> None:
        import asyncpg

        self._pool = await asyncpg.create_pool(self._dsn, min_size=1, max_size=5, command_timeout=60)
        async with self._pool.acquire() as con:
            await con.execute(SCHEMA)
        log.info("Postgres klar")

    async def close(self) -> None:
        if self._pool:
            await self._pool.close()

    async def list_documents(self) -> list[dict]:
        rows = await self._pool.fetch(
            "SELECT id, title, filename, n_chars, n_chunks, status, error, created_at "
            "FROM documents ORDER BY id DESC"
        )
        out = []
        for r in rows:
            d = dict(r)
            d["created_at"] = d["created_at"].isoformat()
            out.append(d)
        return out

    async def add_document(self, title: str, filename: str | None, n_chars: int) -> int:
        return await self._pool.fetchval(
            "INSERT INTO documents (title, filename, n_chars) VALUES ($1, $2, $3) RETURNING id",
            title, filename, n_chars,
        )

    async def finish_document(self, doc_id: int, status: str, n_chunks: int, error: str | None = None) -> None:
        await self._pool.execute(
            "UPDATE documents SET status=$2, n_chunks=$3, error=$4 WHERE id=$1",
            doc_id, status, n_chunks, error,
        )

    async def delete_document(self, doc_id: int) -> None:
        await self._pool.execute("DELETE FROM documents WHERE id=$1", doc_id)

    async def add_chunks(self, doc_id: int, rows: list[tuple[int, str, bytes | None, str | None]]) -> list[int]:
        ids: list[int] = []
        async with self._pool.acquire() as con:
            async with con.transaction():
                for ord_, text, emb, model in rows:
                    cid = await con.fetchval(
                        "INSERT INTO chunks (document_id, ord, text, embedding, embed_model) "
                        "VALUES ($1, $2, $3, $4, $5) RETURNING id",
                        doc_id, ord_, text, emb, model,
                    )
                    ids.append(cid)
        return ids

    async def load_chunks(self) -> list[ChunkRow]:
        rows = await self._pool.fetch(
            "SELECT c.id, c.document_id, c.ord, c.text, c.embedding, c.embed_model, d.title "
            "FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY c.id"
        )
        return [
            ChunkRow(r["id"], r["document_id"], r["ord"], r["text"], r["embedding"], r["embed_model"], r["title"])
            for r in rows
        ]

    async def update_embeddings(self, items: list[tuple[int, bytes, str]]) -> None:
        async with self._pool.acquire() as con:
            await con.executemany(
                "UPDATE chunks SET embedding=$2, embed_model=$3 WHERE id=$1", items
            )

    async def get_settings(self) -> dict:
        rows = await self._pool.fetch("SELECT key, value FROM settings")
        out = {}
        for r in rows:
            val = r["value"]
            out[r["key"]] = json.loads(val) if isinstance(val, str) else val
        return out

    async def set_settings(self, values: dict) -> None:
        async with self._pool.acquire() as con:
            for key, value in values.items():
                await con.execute(
                    "INSERT INTO settings (key, value) VALUES ($1, $2::jsonb) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                    key, json.dumps(value),
                )


async def create_store(database_url: str):
    """Postgres når DATABASE_URL er satt, ellers minnelager.

    Er DATABASE_URL satt, men databasen ikke svarer, prøver vi en stund og
    gir så opp med feil. Å falle stille tilbake til minnelager ville betydd
    at opplastede dokumenter forsvant ved neste omstart.
    """
    if not database_url:
        log.warning("DATABASE_URL mangler: fagbasen lagres bare i minnet.")
        store = MemoryStore()
        await store.init()
        return store
    import asyncio

    last: Exception | None = None
    for attempt in range(1, 16):
        store = PgStore(database_url)
        try:
            await store.init()
            return store
        except Exception as exc:  # databasen kan være noen sekunder bak ved oppstart
            last = exc
            log.warning("Postgres svarer ikke ennå (forsøk %d): %s", attempt, type(exc).__name__)
            await asyncio.sleep(2)
    raise RuntimeError(f"Fikk ikke kontakt med Postgres: {type(last).__name__}")
