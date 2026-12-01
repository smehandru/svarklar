"""Kjører demomanuset gjennom hele motoren uten nettverk og skriver ut tidslinjen.

Bruk:  python -m scripts.simulate [hastighet]
"""
import asyncio
import os
import sys
import time

os.environ.setdefault("EMBED_BACKEND", "hash")

from app.config import settings
from app.db import MemoryStore
from app.engine.session import LiveSession
from app.kb.embed import HashEmbedder
from app.kb.service import KnowledgeBase
from app.llm.mock import MockLlm

FAGBASE = """Lederprinsipper

Ledere med mer enn tjue ansatte skal lede gjennom mellomledere og følge opp på resultater, ikke detaljer. Nye ledere får et 90-dagersprogram med faste lederlinjer og styringsrytme.

Eskalering av avvik

Forsinkelser på mer enn to uker skal varsles styringsgruppen samme dag de oppdages, sammen med konsekvens og forslag til tiltak. Prosjektleder eier avviksmeldingen.
"""


async def main(speed: float) -> None:
    store = MemoryStore()
    kb = KnowledgeBase(store, HashEmbedder(), "test")
    await kb.startup()
    await kb.ingest_text("Lederhåndbok", FAGBASE)
    events = []
    t0 = time.perf_counter()

    def emit(msg):
        events.append((time.perf_counter() - t0, msg))

    llm = MockLlm()
    session = LiveSession(emit, kb=kb, llm=llm, cfg=settings, store=store, mock_llm_factory=MockLlm)
    session.llm = llm
    await session.start("demo", speed=speed)
    while not session._stopped:
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.1)

    shown = {}
    for t, msg in events:
        kind = msg["t"]
        if kind == "tr":
            continue
        if kind == "sg_delta":
            shown[msg["id"]] = shown.get(msg["id"], "") + msg["d"]
            continue
        if kind == "sg_start":
            print(f"{t:7.2f}s  sg_start  #{msg['id']} blokk {msg['block']} ({msg['reason']}, spec={msg['spec']}, upd={msg.get('upd')}) kilder={len(msg['sources'])}")
            print(f"            spm: …{msg['q'][-90:]}")
        elif kind == "sg_end":
            first = shown.get(msg["id"], "").splitlines()[0] if shown.get(msg["id"]) else ""
            print(f"{t:7.2f}s  sg_end    #{msg['id']}  {first}")
        elif kind == "sg_lock":
            m = msg["m"]
            print(f"{t:7.2f}s  sg_lock   #{msg['id']}  e2e={m['e2e_ms']} ms  tidlig={m['early']} (forsprang {m['lead_ms']} ms)  stt={m['stt_lag_ms']} søk={m['retrieval_ms']} ttft={m['ttft_ms']} grunn={m['reason']} forsøk={m['launches']}")
        elif kind == "sg_rev":
            print(f"{t:7.2f}s  sg_rev    #{msg['id']} erstatter #{msg['prev']}  endelig etter {msg['m'].get('final_ms')} ms")
        elif kind == "summary":
            print(f"{t:7.2f}s  summary   spørsmål={msg['questions']} median={msg['median_ms']} maks={msg['max_ms']} tidlige={msg['early']} under300={msg['under_300']} revidert={msg['revised']}")
        else:
            short = {k: v for k, v in msg.items() if k != "t"}
            print(f"{t:7.2f}s  {kind:9s} {short}")
    print("LLM-kall:", len(llm.calls))


if __name__ == "__main__":
    asyncio.run(main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0))
