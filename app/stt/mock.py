"""Simulert talegjenkjenning: spiller av et manus som om det ble sagt i rommet.

Brukes til demomodus (ingen mikrofon, ingen API-nøkkel) og i testene. Oppfører
seg som en ekte sanntids-STT: ord dukker opp som ikke-endelige med litt
forsinkelse, blir endelige i klumper, og "<end>" kommer etter en pause.
"""
from __future__ import annotations

import asyncio
import time

from .base import EventHandler, SttEvent, SttStream, Token

# (taler-ID, replikk, pause etterpå i ms). Taler "3" er kandidaten.
DEMO_SCRIPT: list[tuple[str, str, int]] = [
    ("1", "Velkommen skal du ha. Vi er tre stykker i panelet i dag, og vi har satt av omtrent en time.", 900),
    ("1", "La oss gå rett på sak. Du har ledet et team på seks personer, men denne stillingen har personalansvar for førti. Hvorfor skal vi tro at du klarer det spranget?", 1100),
    ("3", "Det er et godt spørsmål. Jeg har ikke hatt førti direkte rapporterende, men jeg har ledet gjennom andre i to år, blant annet da vi slo sammen to team under omorganiseringen.", 700),
    ("3", "Det jeg lærte der var å bygge et lag av mellomledere jeg stoler på, og å følge opp på resultater fremfor detaljer.", 1200),
    ("2", "Men i det prosjektet du nevner ble dere jo forsinket med fire måneder. Hva gjorde du konkret feil der?", 1300),
    ("3", "Jeg ventet for lenge med å eskalere. Jeg trodde vi kunne ta igjen forsinkelsen selv.", 1500),
    ("2", "Og hvis det samme skjer hos oss, hva gjør du annerledes første uke?", 2500),
    ("3", "Da varsler jeg styringsgruppen med en gang og legger frem en plan med tydelige milepæler.", 1500),
    ("1", "Siste spørsmål fra meg. Hvorfor sluttet du egentlig i forrige jobb?", 2500),
]

WORDS_PER_SECOND = 2.9
STT_LAG_MS = 220  # tid fra et ord er sagt til det vises som ikke-endelig
FINALIZE_EVERY = 6  # ord blir endelige i klumper, slik ekte STT gjør


class MockStream(SttStream):
    name = "mock"

    def __init__(self, handler: EventHandler, script=None, speed: float = 1.0, start_delay_ms: int = 1200, lag_ms: int = STT_LAG_MS) -> None:
        self._handler = handler
        self._lag_ms = lag_ms
        self._script = script or DEMO_SCRIPT
        self._speed = max(0.1, speed)
        self._start_delay_ms = start_delay_ms
        self._task: asyncio.Task | None = None
        self._closing = False
        self.connect_ms = 0.0
        self.t0 = 0.0  # veggklokke for lydtid 0

    async def start(self) -> None:
        self.t0 = time.perf_counter()
        self._task = asyncio.create_task(self._run())

    async def send_audio(self, pcm: bytes) -> None:
        return None

    def audio_now_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000 * self._speed

    def wall_of(self, audio_ms: float) -> float | None:
        return self.t0 + audio_ms / 1000.0 / self._speed

    async def _sleep_until(self, audio_ms: float) -> None:
        delay = (audio_ms - self.audio_now_ms()) / 1000 / self._speed
        if delay > 0:
            await asyncio.sleep(delay)

    async def _run(self) -> None:
        try:
            clock = float(self._start_delay_ms)
            word_ms = 1000.0 / WORDS_PER_SECOND
            for speaker, line, pause_after in self._script:
                words = line.split()
                pending: list[Token] = []
                for i, word in enumerate(words):
                    start = clock
                    clock += word_ms * (0.75 + 0.5 * ((len(word) % 5) / 4))
                    tok = Token(text=" " + word, start_ms=int(start), end_ms=int(clock), speaker=speaker)
                    await self._sleep_until(clock + self._lag_ms)
                    if self._closing:
                        return
                    pending.append(tok)
                    final: list[Token] = []
                    if len(pending) > FINALIZE_EVERY:
                        final, pending = pending[:-2], pending[-2:]
                        for t in final:
                            t.is_final = True
                    await self._handler(SttEvent("tokens", final=final, nonfinal=list(pending)))
                # pause → resten blir endelig og taleren regnes som ferdig
                endpoint_delay = min(pause_after, 650)
                await self._sleep_until(clock + endpoint_delay)
                if self._closing:
                    return
                for t in pending:
                    t.is_final = True
                await self._handler(SttEvent("tokens", final=pending, nonfinal=[], endpoint=True))
                clock += pause_after
            await self._sleep_until(clock + 1500)
            await self._handler(SttEvent("closed", message="Demoen er ferdig."))
        except asyncio.CancelledError:
            pass

    async def close(self) -> None:
        self._closing = True
        if self._task:
            self._task.cancel()
