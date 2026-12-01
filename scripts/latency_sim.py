"""Simulerer mange spørsmål med ulike antakelser om STT-forsinkelse og LLM-oppstartstid.

Viser hva den spekulative strategien gir i tid-til-første-linje. Dette er en
simulering av motorens logikk, ikke en måling av ekte leverandører.

Bruk:  python -m scripts.latency_sim
"""
import asyncio
import os
import statistics

os.environ.setdefault("EMBED_BACKEND", "hash")

from app.config import settings
from app.db import MemoryStore
from app.engine.session import LiveSession
from app.kb.embed import HashEmbedder
from app.kb.service import KnowledgeBase
from app.llm.mock import MockLlm

QUESTIONS = [
    "Hvorfor søkte du denne stillingen?",
    "Hva er din største svakhet som leder?",
    "Du har byttet jobb tre ganger på fem år. Hvorfor skal vi tro at du blir her?",
    "Fortell om en gang du tok en beslutning som viste seg å være feil, og hva du gjorde etterpå.",
    "Hvordan håndterer du en medarbeider som ikke leverer?",
    "Vi har et budsjett som er kuttet med femten prosent. Hva ville du prioritert bort først?",
    "Hva vet du egentlig om oss?",
    "I referansene dine sies det at du kan være utålmodig. Hvordan vil det påvirke teamet her hos oss?",
    "Hvor ser du deg selv om fem år?",
    "Kan du gi et konkret eksempel på at du har snudd en konflikt i en ledergruppe?",
    "Hvorfor deg og ikke en intern kandidat?",
    "Du mangler formell lederutdanning. Er ikke det et problem i en så stor organisasjon?",
    "Hva gjør du de første nitti dagene?",
    "Hvis styret ber deg gjennomføre en omorganisering du er faglig uenig i, hva gjør du da?",
    "Hvordan måler du om du lykkes?",
    "Beskriv en situasjon der du måtte levere dårlige nyheter til de ansatte, og hvordan du la det frem.",
    "Hva er lønnsforventningen din?",
    "Du sa tidligere at du eskalerte for sent i forrige prosjekt. Hvordan vet vi at det ikke skjer igjen?",
    "Hva ville din forrige sjef sagt er det vanskeligste med å lede deg?",
    "Har du noen spørsmål til oss?",
]


class SimLlm(MockLlm):
    """Svarer på alt som ligner et spørsmål; første linje avhenger bare av starten på spørsmålet."""

    def _answer(self, messages):
        if "JSON-objekt" in messages[0]["content"]:
            return '{"dekket":[0],"neste":"Gi ett konkret eksempel.","obs":"","ferdig":false}'
        last = messages[-1]["content"].split("SISTE FRA INTERVJUERNE")[-1].split("\n")[1]
        w = last.split()
        if len(w) < 4:
            return "PASS"
        return f"KJERNE: Direkte svar om {' '.join(w[1:5]).lower()}\n• Konkret eksempel [GK]\n• Hva du lærte [GK]"


def script():
    out = []
    for i, q in enumerate(QUESTIONS):
        out.append(("1" if i % 2 == 0 else "2", q, 1400))
        out.append(("3", "Det er et godt spørsmål. Jeg vil svare kort og konkret på det.", 900))
    return out


async def run(lag_ms: int, ttft_ms: int, speed: float = 5.0) -> dict:
    store = MemoryStore()
    kb = KnowledgeBase(store, HashEmbedder(), "sim")
    await kb.startup()
    await kb.ingest_text("Håndbok", "Ledere følger opp på resultater. Avvik varsles samme dag. " * 6)
    session = LiveSession(lambda m: None, kb=kb, llm=SimLlm(ttft_ms=int(ttft_ms / speed), tokens_per_s=int(400 * speed)), cfg=settings, store=store)
    session.demo_options = {"script": script(), "lag_ms": lag_ms}
    session.rtt_ms = 60.0  # antatt nettverksrunde mobil ↔ server
    await session.start("demo", speed=speed)
    while not session._stopped:
        await asyncio.sleep(0.05)
    t = sorted(m["e2e_ms"] for m in session.metrics)
    return {
        "n": len(t),
        "median": round(statistics.median(t)),
        "p90": t[int(0.9 * (len(t) - 1))],
        "under_300": sum(1 for x in t if x <= 300),
        "early": sum(1 for m in session.metrics if m["early"]),
        "kept": sum(1 for m in session.metrics if m["kept_early"]),
        "calls": len(session.llm.calls),
    }


async def main():
    print("Antakelser: nettverksrunde 60 ms, 20 spørsmål på 5–22 ord, talefart ca. 2,9 ord/s.")
    print(f"{'STT-forsinkelse':>16} {'LLM første token':>17} | {'median':>7} {'p90':>6} {'≤300 ms':>8} {'klar før slutt':>15} {'LLM-kall/spm':>13}")
    for lag, ttft in [(250, 300), (250, 500), (350, 700), (350, 1100)]:
        r = await run(lag, ttft)
        baseline = lag + ttft + 60
        print(f"{lag:>13} ms {ttft:>14} ms | {r['median']:>5} ms {r['p90']:>4} ms {r['under_300']:>4}/{r['n']:<3} {r['early']:>10}/{r['n']:<3} {r['calls'] / r['n']:>10.1f}   (uten tidligstart: {baseline} ms)")


if __name__ == "__main__":
    asyncio.run(main())
