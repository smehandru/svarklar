"""Kjører bare når TEST_DATABASE_URL er satt (lokal Postgres)."""
import os

import numpy as np
import pytest

from app.db import PgStore
from app.kb.embed import HashEmbedder
from app.kb.service import KnowledgeBase

DSN = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL ikke satt")


async def test_pg_store_and_kb_survive_restart():
    store = PgStore(DSN)
    await store.init()
    await store._pool.execute("TRUNCATE documents, chunks, settings RESTART IDENTITY CASCADE")
    kb = KnowledgeBase(store, HashEmbedder(), "test")
    await kb.startup()
    doc = await kb.ingest_text("Håndbok æøå", "Forsinkelser på mer enn to uker skal varsles styringsgruppen samme dag. " * 4)
    assert doc["n_chunks"] >= 1
    await store.set_settings({"scenario": "Panelintervju", "style": "kort"})
    await store.set_settings({"style": "standard"})
    assert await store.get_settings() == {"scenario": "Panelintervju", "style": "standard"}
    await store.close()

    # «omstart»: ny tilkobling, indeksen bygges fra databasen
    store2 = PgStore(DSN)
    await store2.init()
    kb2 = KnowledgeBase(store2, HashEmbedder(), "test")
    await kb2.startup()
    assert kb2.index.size == doc["n_chunks"] and kb2.index.embedded == doc["n_chunks"]
    hits, timing = await kb2.search("Hva gjør dere med forsinkelser?")
    assert hits and hits[0].chunk.title == "Håndbok æøå" and timing["mode"] == "hybrid"
    docs = await store2.list_documents()
    assert docs[0]["status"] == "ready" and isinstance(docs[0]["created_at"], str)

    # modellbytte: gamle embeddings brukes ikke, nye lages i bakgrunnen
    class Other(HashEmbedder):
        name = "annen-modell"

    kb3 = KnowledgeBase(store2, Other(), "test")
    await kb3.startup()
    assert kb3.index.embedded == 0
    await kb3._reembed_task
    assert kb3.index.embedded == doc["n_chunks"]
    rows = await store2.load_chunks()
    assert all(r.embed_model == "annen-modell" for r in rows)
    assert np.frombuffer(rows[0].embedding, dtype=np.float32).shape == (384,)

    await kb3.delete(doc["id"])
    assert kb3.index.size == 0 and await store2.load_chunks() == []
    await store2.close()
