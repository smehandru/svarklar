"""Hermet språkmodell for demomodus og tester. Ingen nettverkskall."""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

CANNED = [
    (
        ("spranget", "førti", "personalansvar"),
        "KJERNE: Spranget er mindre enn det ser ut – jeg har allerede ledet gjennom andre ledere.\n"
        "• To år med ledelse via mellomledere under sammenslåingen av to team{c1}\n"
        "• Førti krever struktur: faste lederlinjer, tydelige mål, oppfølging på resultater{c2}\n"
        "• Første 90 dager: bli kjent med lederne, avklare forventninger, sette styringsrytme [GK]\n"
        "UNNGÅ: Å forsvare tallet seks – snakk om måten du leder på",
    ),
    (
        ("feil", "forsinket", "måneder"),
        "KJERNE: Feilen min var at jeg eskalerte for sent – det eier jeg fullt ut.\n"
        "• Jeg trodde vi kunne hente inn forsinkelsen selv, og ventet for lenge{c1}\n"
        "• Lærdom: varsle tidlig, med konsekvens og forslag til tiltak{c2}\n"
        "• I dag har jeg faste terskler for når styringsgruppen skal ha beskjed [GK]\n"
        "UNNGÅ: Å skylde på leverandør eller rammebetingelser",
    ),
    (
        ("annerledes", "første uke", "samme skjer"),
        "KJERNE: Første uke varsler jeg styringsgruppen og legger frem en revidert plan.\n"
        "• Du har allerede sagt at du ventet for lenge – vis at terskelen nå er lav{c1}\n"
        "• Konkret: avviksmelding dag én, ny milepælsplan innen fredag{c2}\n"
        "• Avtal på forhånd hvem som eier beslutningen om omprioritering [GK]",
    ),
    (
        ("sluttet", "forrige jobb"),
        "KJERNE: Jeg sluttet fordi jeg ville ha et større lederansvar enn rollen kunne gi.\n"
        "• Si det positivt: hva du søker deg mot, ikke hva du forlot [GK]\n"
        "• Gi ett konkret eksempel på noe du fikk til før du gikk [GK]\n"
        "UNNGÅ: Kritikk av tidligere leder eller kolleger",
    ),
]

GENERIC = (
    "KJERNE: Svar direkte på spørsmålet først, og begrunn etterpå.\n"
    "• Ett konkret eksempel fra egen erfaring [GK]\n"
    "• Hva du lærte, og hva du gjør annerledes i dag [GK]"
)


class MockLlm:
    name = "mock"
    configured = True
    reasoning_effort = None

    def __init__(self, ttft_ms: int = 260, tokens_per_s: int = 320) -> None:
        self.ttft_ms = ttft_ms
        self.tokens_per_s = tokens_per_s
        self.last_ttft_ms: float | None = None
        self.calls: list[list[dict]] = []

    async def warm(self, force: bool = False) -> None:
        return None

    async def aclose(self) -> None:
        return None

    def _answer(self, messages: list[dict]) -> str:
        system = messages[0]["content"]
        user = messages[-1]["content"]
        if "JSON-objekt" in system:
            said = user.split("KANDIDATEN HAR SAGT SÅ LANGT")[-1].lower()
            covered = [0] if len(said.split()) > 12 else []
            if "mellomledere" in said or "eskalere" in said or "styringsgruppen" in said:
                covered.append(1)
            done = len(said.split()) > 38
            return json.dumps(
                {
                    "dekket": covered,
                    "neste": "Rund av med hva du gjør annerledes i dag." if done else "Gi ett konkret eksempel med resultat.",
                    "obs": "",
                    "ferdig": done,
                },
                ensure_ascii=False,
            )
        last = user.split("SISTE FRA INTERVJUERNE")[-1].lower()
        has_sources = "[1]" in user.split("DIALOG SÅ LANGT")[0]
        cites = {"c1": " [1]", "c2": " [2]" if "[2]" in user else " [1]"} if has_sources else {"c1": " [GK]", "c2": " [GK]"}
        for keys, text in CANNED:
            if any(k in last for k in keys):
                return text.format(**cites)
        cues = ("fortell", "beskriv", "forklar", "hvorfor", "hvordan", "hva ", "hvilke", "kan du", "har du")
        if "?" not in last and not any(w in last for w in cues):
            return "PASS"
        return GENERIC

    async def stream(self, messages: list[dict], max_tokens: int | None = None) -> AsyncIterator[str]:
        self.calls.append(messages)
        text = self._answer(messages)
        await asyncio.sleep(self.ttft_ms / 1000)
        self.last_ttft_ms = float(self.ttft_ms)
        step = 6
        for i in range(0, len(text), step):
            yield text[i:i + step]
            await asyncio.sleep(step / 4 / self.tokens_per_s)

    async def complete(self, messages: list[dict], max_tokens: int = 160) -> str:
        return "".join([p async for p in self.stream(messages, max_tokens)])

    async def benchmark(self, messages: list[dict], runs: int = 5) -> dict:
        return {
            "ok": True,
            "model": "demo (ingen ekte modell)",
            "runs": 0,
            "ttft_ms": {"min": self.ttft_ms, "median": self.ttft_ms, "max": self.ttft_ms},
            "total_ms_median": self.ttft_ms + 300,
            "reasoning_effort_sent": None,
            "sample": GENERIC,
        }
