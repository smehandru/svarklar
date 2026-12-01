"""Soniox sanntids-STT over WebSocket (modell stt-rt-v6).

Protokoll, slik den er dokumentert på docs.soniox.com:
  * API-nøkkel sendes i Authorization-headeren ved tilkobling.
  * Første melding er en JSON-konfigurasjon, deretter rå lyd som binære rammer.
  * Svar kommer som {"tokens": [...]}; ikke-endelige tokens erstattes i hvert
    svar, endelige sendes én gang. "<end>" markerer at taleren er ferdig.
  * Tom tekstramme avslutter strømmen. Ping minst hvert 5. sekund.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from .base import EventHandler, SttEvent, SttStream, Token

log = logging.getLogger("svarklar.soniox")

SAMPLE_RATE = 16000
MARKERS = ("<end>", "<fin>")


class SonioxError(RuntimeError):
    """Feil fra Soniox med en melding som kan vises til brukeren."""


class SonioxStream(SttStream):
    name = "soniox"

    def __init__(self, cfg, context: dict | None, handler: EventHandler) -> None:
        self._cfg = cfg
        self._context = context or {}
        self._handler = handler
        self._ws = None
        self._reader: asyncio.Task | None = None
        self._pinger: asyncio.Task | None = None
        self._closing = False
        self._reconnects = 0
        self._opened_at = 0.0
        self.t0: float | None = None
        self.connect_ms: float | None = None

    def _config_message(self) -> dict:
        cfg = self._cfg
        msg = {
            "model": cfg.soniox_model,
            "audio_format": "pcm_s16le",
            "sample_rate": SAMPLE_RATE,
            "num_channels": 1,
            "language_hints": cfg.stt_language_hints,
            "language_hints_strict": bool(cfg.stt_language_strict and cfg.stt_language_hints),
            "enable_speaker_diarization": True,
            "enable_endpoint_detection": cfg.stt_endpoint_detection,
        }
        if cfg.stt_endpoint_detection:
            msg["endpoint_latency_adjustment_level"] = cfg.stt_endpoint_level
            msg["endpoint_sensitivity"] = cfg.stt_endpoint_sensitivity
            msg["max_endpoint_delay_ms"] = cfg.stt_max_endpoint_delay_ms
        if self._context:
            msg["context"] = self._context
        return msg

    async def _open(self) -> None:
        t0 = time.perf_counter()
        self._ws = await connect(
            self._cfg.soniox_ws_url,
            additional_headers={"Authorization": f"Bearer {self._cfg.soniox_api_key}"},
            open_timeout=10,
            ping_interval=None,  # Soniox har sin egen ping på applikasjonsnivå
            max_size=4 * 1024 * 1024,
        )
        try:
            await self._ws.send(json.dumps(self._config_message()))
        except ConnectionClosed:
            # Serveren lukket med en gang, typisk fordi nøkkelen ble avvist.
            # Feilmeldingen ligger da som siste melding på forbindelsen.
            raise SonioxError(await self._pending_error() or "Soniox lukket forbindelsen ved oppstart.")
        self.t0 = None  # settes når første lydbit er sendt på denne forbindelsen
        self._opened_at = time.perf_counter()
        self.connect_ms = (self._opened_at - t0) * 1000

    async def _pending_error(self) -> str | None:
        for _ in range(3):
            try:
                raw = await asyncio.wait_for(self._ws.recv(), timeout=0.5)
            except Exception:
                return None
            try:
                msg = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if isinstance(msg, dict) and msg.get("error_code") is not None:
                return _error_text(msg.get("error_code"), msg.get("error_type") or "", msg.get("error_message") or "")
        return None

    async def start(self) -> None:
        await self._open()
        self._reader = asyncio.create_task(self._read_loop())
        self._pinger = asyncio.create_task(self._ping_loop())

    async def send_audio(self, pcm: bytes) -> None:
        ws = self._ws
        if ws is None or self._closing:
            return
        try:
            await ws.send(pcm)
            if self.t0 is None:
                # lydtid 0 i denne strømmen = nå (minus lengden på første bit)
                self.t0 = time.perf_counter() - len(pcm) / 2 / SAMPLE_RATE
        except ConnectionClosed:
            pass  # leseløkka oppdager bruddet og kobler til på nytt

    def wall_of(self, audio_ms: float) -> float | None:
        """Veggklokketid (perf_counter) for et tidspunkt i lydstrømmen."""
        return None if self.t0 is None else self.t0 + audio_ms / 1000.0

    async def _ping_loop(self) -> None:
        n = 0
        try:
            while not self._closing:
                await asyncio.sleep(5)
                n += 1
                ws = self._ws
                if ws is not None:
                    try:
                        await ws.send(json.dumps({"type": "ping", "id": n}))
                    except ConnectionClosed:
                        pass
        except asyncio.CancelledError:
            pass

    async def _read_loop(self) -> None:
        while not self._closing:
            try:
                async for raw in self._ws:
                    if isinstance(raw, bytes):
                        continue
                    await self._handle(json.loads(raw))
                if self._closing:
                    break
                raise ConnectionClosed(None, None)
            except asyncio.CancelledError:
                return
            except ConnectionClosed:
                if self._closing:
                    break
                if not await self._reconnect():
                    return
            except Exception as exc:
                log.exception("Uventet feil i Soniox-leseren")
                await self._handler(SttEvent("error", message=f"Talegjenkjenning feilet: {type(exc).__name__}", fatal=True))
                return
        await self._handler(SttEvent("closed"))

    async def _reconnect(self) -> bool:
        if time.perf_counter() - self._opened_at > 60:
            self._reconnects = 0  # forbindelsen var stabil; start tellingen på nytt
        self._reconnects += 1
        if self._reconnects > 4:
            await self._handler(SttEvent("error", message="Mistet forbindelsen til talegjenkjenningen.", fatal=True))
            return False
        await asyncio.sleep(min(0.3 * self._reconnects, 1.5))
        try:
            await self._open()
        except Exception as exc:
            log.warning("Ny tilkobling til Soniox feilet: %s", type(exc).__name__)
            return await self._reconnect()
        # Ny strøm betyr nye taler-ID-er og ny tidslinje.
        await self._handler(SttEvent("reset", message="Koblet til talegjenkjenningen på nytt."))
        return True

    async def _handle(self, msg: dict) -> None:
        if msg.get("type") == "pong":
            return
        if msg.get("error_code") is not None:
            etype = msg.get("error_type") or ""
            text = _error_text(msg.get("error_code"), etype, msg.get("error_message") or "")
            retry = etype in ("service_unavailable", "internal_error", "request_timeout")
            if retry and not self._closing:
                log.warning("Soniox-feil %s, prøver på nytt", etype)
                return  # serveren lukker; leseløkka kobler til igjen
            self._closing = True
            await self._handler(SttEvent("error", message=text, fatal=True))
            return
        final: list[Token] = []
        nonfinal: list[Token] = []
        endpoint = False
        for tok in msg.get("tokens") or []:
            text = tok.get("text") or ""
            if not text:
                continue
            if text in MARKERS:
                endpoint = True
                continue
            token = Token(
                text=text,
                start_ms=tok.get("start_ms"),
                end_ms=tok.get("end_ms"),
                is_final=bool(tok.get("is_final")),
                speaker=str(tok["speaker"]) if tok.get("speaker") is not None else None,
            )
            (final if token.is_final else nonfinal).append(token)
        if final or nonfinal or endpoint:
            await self._handler(SttEvent("tokens", final=final, nonfinal=nonfinal, endpoint=endpoint))
        elif msg.get("tokens") == [] and not msg.get("finished"):
            # tomt svar = ingen ikke-endelige tokens igjen
            await self._handler(SttEvent("tokens"))

    async def close(self) -> None:
        self._closing = True
        if self._pinger:
            self._pinger.cancel()
        ws = self._ws
        if ws is not None:
            try:
                await ws.send("")  # tom tekstramme = slutt på lyd
                await asyncio.wait_for(ws.close(), timeout=2)
            except Exception:
                pass
        if self._reader:
            self._reader.cancel()


def _error_text(code, etype: str, message: str) -> str:
    known = {
        "unauthenticated": "Soniox godtok ikke API-nøkkelen (SONIOX_API_KEY). Husk at EU-prosjekter har egne nøkler og eget endepunkt.",
        "permission_denied": "Soniox-nøkkelen mangler tilgang til sanntidstranskribering.",
        "organization_balance_exhausted": "Soniox-kontoen er tom for kreditt.",
        "organization_monthly_budget_exhausted": "Månedsbudsjettet hos Soniox er brukt opp.",
        "project_monthly_budget_exhausted": "Prosjektbudsjettet hos Soniox er brukt opp.",
        "model_not_available": "Soniox-modellen finnes ikke for denne nøkkelen (SONIOX_MODEL).",
        "limit_exceeded": "Soniox avviste strømmen på grunn av rategrense.",
        "max_concurrent_connections_reached": "For mange samtidige strømmer hos Soniox.",
        "max_duration_reached": "Strømmen nådde makslengden hos Soniox. Start økten på nytt.",
        "invalid_request": f"Soniox avviste oppsettet: {message[:160]}",
    }
    return known.get(etype) or f"Soniox-feil {code}: {message[:160]}"


async def probe(cfg) -> dict:
    """Rask tilkoblingstest for diagnosesiden: åpner en strøm og sender stillhet."""
    events: list[SttEvent] = []

    async def handler(ev: SttEvent) -> None:
        events.append(ev)

    stream = SonioxStream(cfg, None, handler)
    t0 = time.perf_counter()
    try:
        await stream.start()
        silence = b"\x00" * (SAMPLE_RATE * 2 // 10)  # 100 ms
        for _ in range(8):
            await stream.send_audio(silence)
            await asyncio.sleep(0.1)
        errors = [e.message for e in events if e.kind == "error"]
        if errors:
            return {"ok": False, "error": errors[0]}
        return {
            "ok": True,
            "connect_ms": round(stream.connect_ms or 0),
            "total_ms": round((time.perf_counter() - t0) * 1000),
        }
    except Exception as exc:
        return {"ok": False, "error": explain_connect_error(exc)}
    finally:
        await stream.close()


def explain_connect_error(exc: Exception) -> str:
    """Gjør en tilkoblingsfeil om til noe man kan handle på."""
    if isinstance(exc, SonioxError):
        return str(exc)
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return (
            "Soniox godtok ikke API-nøkkelen (SONIOX_API_KEY). Nøkler er knyttet til region: "
            "en EU-nøkkel virker bare mot stt-rt.eu.soniox.com (SONIOX_WS_URL)."
        )
    if status == 429:
        return "Soniox avviste tilkoblingen på grunn av rategrense eller for mange samtidige strømmer."
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "Tidsavbrudd mot Soniox. Sjekk SONIOX_WS_URL."
    return f"Fikk ikke kontakt med Soniox ({type(exc).__name__})."
