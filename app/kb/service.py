"""Fagbasen: inntak av dokumenter og lynraskt oppslag under intervjuet."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .chunk import chunk_text
from .embed import Embedder, QueryCache
from .index import ChunkRec, Hit, HybridIndex
from .parse import extract_text

log = logging.getLogger("svarklar.kb")


class KnowledgeBase:
    def __init__(self, store, embedder: Embedder | None, embed_status: str) -> None:
        self.store = store
        self.embedder = embedder
        self.embed_status = embed_status
        self.index = HybridIndex()
        self._lock = asyncio.Lock()
        self._cache = QueryCache()
        # egne tråder for spørringer, så et pågående dokumentinntak ikke
        # stiller seg foran et søk midt i et intervju
        self._query_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="kb-query")
        self._ingest_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kb-ingest")
        self._reembed_task: asyncio.Task | None = None

    # --------------------------------------------------------------- oppstart
    async def startup(self) -> None:
        await self._reload()
        missing = self.index.size - self.index.embedded
        if self.embedder and missing:
            self._reembed_task = asyncio.create_task(self._reembed_missing())

    async def attach_embedder(self, embedder: Embedder | None, status: str) -> None:
        """Kobler på embedding-modellen når den er ferdig lastet (skjer i bakgrunnen)."""
        self.embed_status = status
        if embedder is None:
            return
        async with self._lock:
            self.embedder = embedder
            self._cache = QueryCache()
            await self._reload()
        if self.index.size - self.index.embedded:
            self._reembed_task = asyncio.create_task(self._reembed_missing())

    async def _reload(self) -> None:
        rows = await self.store.load_chunks()
        name = self.embedder.name if self.embedder else None
        recs = []
        for r in rows:
            emb = None
            if r.embedding and name and r.embed_model == name:
                emb = np.frombuffer(r.embedding, dtype=np.float32)
            recs.append(ChunkRec(r.id, r.document_id, r.title, r.text, emb))
        # Bygg en ny indeks ved siden av og bytt i ett grep, så et søk som
        # kjører samtidig aldri ser en halvferdig indeks.
        fresh = HybridIndex()
        fresh._counts = dict(self.index._counts)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._ingest_pool, fresh.rebuild, recs)
        self.index = fresh
        log.info("Fagbase lastet: %d biter (%d med embedding)", self.index.size, self.index.embedded)

    async def _reembed_missing(self) -> None:
        """Fyller inn embeddings som mangler, f.eks. etter modellbytte."""
        try:
            loop = asyncio.get_running_loop()
            todo = [c for c in self.index.chunks if c.emb is None]
            log.info("Lager embeddings for %d biter i bakgrunnen", len(todo))
            for i in range(0, len(todo), 32):
                batch = todo[i:i + 32]
                embs = await loop.run_in_executor(
                    self._ingest_pool, self.embedder.embed_passages, [f"{c.title}\n{c.text}" for c in batch]
                )
                await self.store.update_embeddings(
                    [(c.id, e.astype(np.float32).tobytes(), self.embedder.name) for c, e in zip(batch, embs)]
                )
            async with self._lock:
                await self._reload()
        except Exception:
            log.exception("Bakgrunnsjobb for embeddings feilet")

    # ------------------------------------------------------------------ inntak
    async def ingest_file(self, filename: str, data: bytes, title: str | None = None) -> dict:
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(self._ingest_pool, extract_text, filename, data)
        clean_title = (title or os.path.splitext(os.path.basename(filename))[0]).strip()[:200] or "Uten tittel"
        return await self.ingest_text(clean_title, text, filename=filename)

    async def ingest_text(self, title: str, text: str, filename: str | None = None) -> dict:
        text = (text or "").strip()
        if len(text) < 20:
            raise ValueError(
                "Fant ingen tekst i dokumentet. Er det en skannet PDF uten tekstlag?"
            )
        loop = asyncio.get_running_loop()
        async with self._lock:
            doc_id = await self.store.add_document(title, filename, len(text))
            try:
                chunks = await loop.run_in_executor(self._ingest_pool, chunk_text, text)
                stored = [c.stored_text() for c in chunks]
                embs = None
                if self.embedder:
                    embs = await loop.run_in_executor(
                        self._ingest_pool, self.embedder.embed_passages, [f"{title}\n{s}" for s in stored]
                    )
                rows = []
                for i, body in enumerate(stored):
                    emb_bytes = embs[i].astype(np.float32).tobytes() if embs is not None else None
                    rows.append((i, body, emb_bytes, self.embedder.name if self.embedder else None))
                await self.store.add_chunks(doc_id, rows)
                await self.store.finish_document(doc_id, "ready", len(rows))
            except Exception as exc:
                await self.store.finish_document(doc_id, "error", 0, f"{type(exc).__name__}: {exc}"[:300])
                raise
            await self._reload()
        self._cache = QueryCache()
        return {"id": doc_id, "title": title, "n_chunks": len(rows), "n_chars": len(text)}

    async def delete(self, doc_id: int) -> None:
        async with self._lock:
            await self.store.delete_document(doc_id)
            await self._reload()

    # --------------------------------------------------------------------- søk
    def _search_sync(self, query: str, k: int) -> tuple[list[Hit], dict]:
        t0 = time.perf_counter()
        index = self.index
        emb = None
        cached = False
        if self.embedder and index.embedded:
            emb = self._cache.get(query)
            cached = emb is not None
            if emb is None:
                emb = self.embedder.embed_queries([query])[0]
                self._cache.put(query, emb)
        t1 = time.perf_counter()
        hits = index.search(query, emb, k=k)
        t2 = time.perf_counter()
        return hits, {
            "embed_ms": round((t1 - t0) * 1000, 1),
            "search_ms": round((t2 - t1) * 1000, 1),
            "cached": cached,
            "mode": "hybrid" if emb is not None else "ordsøk",
        }

    async def search(self, query: str, k: int = 4) -> tuple[list[Hit], dict]:
        query = " ".join(query.split())[-600:]
        if not query or self.index.size == 0:
            return [], {"embed_ms": 0.0, "search_ms": 0.0, "cached": False, "mode": "tom"}
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._query_pool, self._search_sync, query, k)

    def stats(self) -> dict:
        return {
            "chunks": self.index.size,
            "embedded": self.index.embedded,
            "embedder": self.embedder.name if self.embedder else None,
            "embed_status": self.embed_status,
            "persistent": bool(getattr(self.store, "persistent", False)),
        }
