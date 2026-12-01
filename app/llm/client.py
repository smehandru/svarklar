"""Strømmende klient mot et OpenAI-kompatibelt chat-endepunkt.

Fungerer mot Cerebras, Groq, OpenAI, Azure OpenAI (v1), Mistral, Gemini sitt
OpenAI-endepunkt m.fl. Tre ting er gjort for å holde første-token-tiden nede:

  1. Én varm HTTP/2-forbindelse gjenbrukes (ingen TLS-håndtrykk per kall).
  2. Resonnering slås av/ned der modellen støtter det (reasoning_effort).
  3. Kun innholdstokens teller; resonneringstokens vises aldri.

Leverandørene er uenige om noen parameternavn. Klienten prøver seg frem én
gang og husker hva som virket.
"""
from __future__ import annotations

import asyncio
import json
import logging
import statistics
import time
from typing import AsyncIterator

import httpx

log = logging.getLogger("svarklar.llm")


class LlmError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"LLM {status}: {detail}")
        self.status = status
        self.detail = detail


class LlmClient:
    name = "openai-compatible"

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.configured = cfg.llm_configured
        headers = {"Authorization": f"Bearer {cfg.llm_api_key}", "Content-Type": "application/json"}
        if "azure" in cfg.llm_base_url:
            headers["api-key"] = cfg.llm_api_key
        self._http = httpx.AsyncClient(
            http2=True,
            headers=headers,
            timeout=httpx.Timeout(connect=5.0, read=20.0, write=5.0, pool=5.0),
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=120.0),
        )
        self._tokens_param = "max_completion_tokens"
        self._send_temperature = cfg.llm_temperature.lower() not in ("", "none", "off")
        # Ikke alle modeller kan slå resonnering helt av; da er «low» nest best.
        effort = cfg.llm_reasoning_effort.lower()
        self._reasoning_chain = [effort] if effort else []
        if effort in ("none", "minimal"):
            self._reasoning_chain.append("low")
        self._last_warm = 0.0
        self.last_ttft_ms: float | None = None

    async def aclose(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------ varm
    async def warm(self, force: bool = False) -> None:
        """Holder forbindelsen åpen. Billig GET, ingen tokens brukt."""
        if not self.configured:
            return
        now = time.monotonic()
        if not force and now - self._last_warm < 20:
            return
        self._last_warm = now
        try:
            await self._http.get(f"{self.cfg.llm_base_url}/models", timeout=5.0)
        except Exception:
            pass

    # ---------------------------------------------------------------- forespørsel
    def _body(self, messages: list[dict], max_tokens: int, stream: bool) -> dict:
        body: dict = {"model": self.cfg.llm_model, "messages": messages, "stream": stream}
        body[self._tokens_param] = max_tokens
        if self._send_temperature:
            try:
                body["temperature"] = float(self.cfg.llm_temperature)
            except ValueError:
                pass
        if self._reasoning_chain:
            body["reasoning_effort"] = self._reasoning_chain[0]
        body.update(self.cfg.llm_extra_body)
        return body

    @property
    def reasoning_effort(self) -> str | None:
        return self._reasoning_chain[0] if self._reasoning_chain else None

    def _adapt(self, detail: str) -> bool:
        """Leser en 400-feil og justerer parametere. True = prøv igjen."""
        low = detail.lower()
        if "max_completion_tokens" in low and self._tokens_param == "max_completion_tokens":
            self._tokens_param = "max_tokens"
            return True
        if "max_tokens" in low and self._tokens_param == "max_tokens":
            self._tokens_param = "max_completion_tokens"
            return True
        if "reasoning" in low and self._reasoning_chain:
            rejected = self._reasoning_chain.pop(0)
            log.warning("Modellen godtar ikke reasoning_effort=%s; prøver %s", rejected, self.reasoning_effort)
            return True
        if "temperature" in low and self._send_temperature:
            self._send_temperature = False
            return True
        return False

    async def stream(self, messages: list[dict], max_tokens: int | None = None) -> AsyncIterator[str]:
        """Gir innholdsbiter etter hvert som de kommer."""
        if not self.configured:
            raise LlmError(0, "Språkmodellen er ikke konfigurert (LLM_API_KEY).")
        url = f"{self.cfg.llm_base_url}/chat/completions"
        max_tokens = max_tokens or self.cfg.llm_max_tokens
        for _attempt in range(4):
            body = self._body(messages, max_tokens, stream=True)
            started = time.perf_counter()
            first = True
            think: str | None = ""  # "" = vi vet ikke ennå om svaret åpner med <think>
            async with self._http.stream("POST", url, json=body) as resp:
                if resp.status_code != 200:
                    detail = (await resp.aread()).decode("utf-8", "replace")[:600]
                    if resp.status_code in (400, 422) and self._adapt(detail):
                        continue
                    raise LlmError(resp.status_code, _short_error(detail))
                self._last_warm = time.monotonic()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        return
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    piece = (choices[0].get("delta") or {}).get("content")
                    if not isinstance(piece, str) or not piece:
                        continue
                    # Noen leverandører legger resonneringen i selve teksten,
                    # pakket i <think>…</think>. Den skal aldri vises.
                    if think is not None:
                        think += piece
                        head = think.lstrip()
                        if "</think>" in head:
                            piece = head.split("</think>", 1)[1].lstrip("\n")
                            think = None
                            if not piece:
                                continue
                        elif head.startswith("<think>") or (len(head) < 7 and "<think>".startswith(head)):
                            continue
                        else:
                            piece, think = think, None
                    if first:
                        first = False
                        self.last_ttft_ms = (time.perf_counter() - started) * 1000
                    yield piece
                return
        raise LlmError(400, "Modellen avviste parameterne.")

    async def complete(self, messages: list[dict], max_tokens: int = 160) -> str:
        parts = []
        async for piece in self.stream(messages, max_tokens=max_tokens):
            parts.append(piece)
        return "".join(parts)

    # -------------------------------------------------------------- måling
    async def benchmark(self, messages: list[dict], runs: int = 5) -> dict:
        """Måler tid til første innholdstoken fra denne serveren."""
        await self.warm(force=True)
        ttfts: list[float] = []
        totals: list[float] = []
        sample = ""
        for _ in range(runs):
            t0 = time.perf_counter()
            first = None
            chunks = []
            async for piece in self.stream(messages, max_tokens=120):
                if first is None:
                    first = (time.perf_counter() - t0) * 1000
                chunks.append(piece)
            if first is not None:
                ttfts.append(first)
                totals.append((time.perf_counter() - t0) * 1000)
                sample = "".join(chunks)
            await asyncio.sleep(0.15)
        if not ttfts:
            return {"ok": False, "error": "Modellen ga ingen tekst tilbake."}
        return {
            "ok": True,
            "model": self.cfg.llm_model,
            "runs": len(ttfts),
            "ttft_ms": {
                "min": round(min(ttfts)),
                "median": round(statistics.median(ttfts)),
                "max": round(max(ttfts)),
            },
            "total_ms_median": round(statistics.median(totals)),
            "reasoning_effort_sent": self.reasoning_effort,
            "sample": sample[:400],
        }


def _short_error(detail: str) -> str:
    try:
        obj = json.loads(detail)
        err = obj.get("error", obj)
        if isinstance(err, dict):
            return str(err.get("message") or err)[:300]
        return str(err)[:300]
    except ValueError:
        return detail[:300]


def explain(exc: Exception) -> str:
    """Kort, norsk forklaring til brukeren."""
    if isinstance(exc, LlmError):
        if exc.status in (401, 403):
            return "Språkmodellen godtok ikke API-nøkkelen (LLM_API_KEY)."
        if exc.status == 404:
            return "Fant ikke modellen eller endepunktet (LLM_MODEL / LLM_BASE_URL)."
        if exc.status == 429:
            return "Språkmodellen avviste kallet på grunn av rategrense."
        if exc.status == 0:
            return exc.detail
        return f"Språkmodellen svarte med feil {exc.status}: {exc.detail[:140]}"
    if isinstance(exc, httpx.TimeoutException):
        return "Språkmodellen svarte ikke i tide."
    if isinstance(exc, httpx.HTTPError):
        return f"Fikk ikke kontakt med språkmodellen ({type(exc).__name__})."
    return f"Uventet feil mot språkmodellen ({type(exc).__name__})."
