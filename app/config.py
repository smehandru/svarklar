"""Konfigurasjon lest fra miljøvariabler (Railway → Variables).

Alt som er hemmelig (API-nøkler, tilgangskode) kommer herfra og skrives aldri
til logg eller sendes til nettleseren.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = _env(name, "1" if default else "0").lower()
    return raw in ("1", "true", "yes", "ja", "on")


def _json(name: str) -> dict:
    raw = _env(name)
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except ValueError:
        return {}


@dataclass
class Settings:
    app_name: str = field(default_factory=lambda: _env("APP_NAME", "Svarklar"))

    # --- tilgang -----------------------------------------------------------
    access_code: str = field(default_factory=lambda: _env("ACCESS_CODE"))
    session_secret_env: str = field(default_factory=lambda: _env("SESSION_SECRET"))
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))

    # --- tale-til-tekst ----------------------------------------------------
    stt_provider: str = field(default_factory=lambda: _env("STT_PROVIDER").lower())
    soniox_api_key: str = field(default_factory=lambda: _env("SONIOX_API_KEY"))
    # EU-prosjekt hos Soniox: wss://stt-rt.eu.soniox.com/transcribe-websocket
    soniox_ws_url: str = field(
        default_factory=lambda: _env(
            "SONIOX_WS_URL", "wss://stt-rt.soniox.com/transcribe-websocket"
        )
    )
    soniox_model: str = field(default_factory=lambda: _env("SONIOX_MODEL", "stt-rt-v6"))
    stt_language_hints: list[str] = field(
        default_factory=lambda: [
            x.strip() for x in _env("STT_LANGUAGE_HINTS", "no").split(",") if x.strip()
        ]
    )
    # Soniox anbefaler å låse til ett språk når språket er kjent: mest robust,
    # og hindrer at norsk blir tolket som svensk eller dansk.
    stt_language_strict: bool = field(default_factory=lambda: _bool("STT_LANGUAGE_STRICT", True))
    stt_endpoint_detection: bool = field(
        default_factory=lambda: _bool("STT_ENDPOINT_DETECTION", True)
    )
    stt_endpoint_level: int = field(default_factory=lambda: _int("STT_ENDPOINT_LEVEL", 2))
    stt_endpoint_sensitivity: float = field(
        default_factory=lambda: _float("STT_ENDPOINT_SENSITIVITY", 0.3)
    )
    stt_max_endpoint_delay_ms: int = field(
        default_factory=lambda: _int("STT_MAX_ENDPOINT_DELAY_MS", 1500)
    )

    # --- språkmodell (OpenAI-kompatibelt endepunkt) -------------------------
    llm_base_url: str = field(
        default_factory=lambda: _env("LLM_BASE_URL", "https://api.cerebras.ai/v1").rstrip("/")
    )
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen-3.8-27b"))
    # "none" slår av resonnering der modellen støtter det (viktig for første-token-tid)
    llm_reasoning_effort: str = field(
        default_factory=lambda: _env("LLM_REASONING_EFFORT", "none")
    )
    llm_temperature: str = field(default_factory=lambda: _env("LLM_TEMPERATURE", "0.3"))
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 230))
    llm_extra_body: dict = field(default_factory=lambda: _json("LLM_EXTRA_BODY"))

    # --- embeddings for fagbasen -------------------------------------------
    embed_backend: str = field(default_factory=lambda: _env("EMBED_BACKEND", "onnx").lower())
    embed_repo: str = field(
        default_factory=lambda: _env("EMBED_REPO", "Xenova/multilingual-e5-small")
    )
    embed_file: str = field(
        default_factory=lambda: _env("EMBED_FILE", "onnx/model_quantized.onnx")
    )
    model_dir: str = field(default_factory=lambda: _env("MODEL_DIR", "/app/models"))

    # --- sanntidsmotor ------------------------------------------------------
    spec_first_words_cue: int = field(default_factory=lambda: _int("SPEC_FIRST_WORDS_CUE", 4))
    spec_first_words: int = field(default_factory=lambda: _int("SPEC_FIRST_WORDS", 8))
    keep_coverage: float = field(default_factory=lambda: _float("KEEP_COVERAGE", 0.6))
    keep_max_tail: int = field(default_factory=lambda: _int("KEEP_MAX_TAIL", 5))
    pause_ms: int = field(default_factory=lambda: _int("PAUSE_MS", 400))
    verify_similarity: float = field(default_factory=lambda: _float("VERIFY_SIMILARITY", 0.45))
    min_launch_gap_ms: int = field(default_factory=lambda: _int("MIN_LAUNCH_GAP_MS", 300))
    follow_step_words: int = field(default_factory=lambda: _int("FOLLOW_STEP_WORDS", 10))
    follow_min_gap_ms: int = field(default_factory=lambda: _int("FOLLOW_MIN_GAP_MS", 1500))
    kb_top_k: int = field(default_factory=lambda: _int("KB_TOP_K", 4))
    max_sessions: int = field(default_factory=lambda: _int("MAX_SESSIONS", 3))
    idle_stop_s: int = field(default_factory=lambda: _int("IDLE_STOP_S", 300))
    max_session_s: int = field(default_factory=lambda: _int("MAX_SESSION_S", 3 * 3600))
    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 25))

    port: int = field(default_factory=lambda: _int("PORT", 8000))

    # ----------------------------------------------------------------------
    @property
    def session_secret(self) -> bytes:
        base = self.session_secret_env or ("svarklar|" + self.access_code)
        return hashlib.sha256(base.encode("utf-8")).digest()

    @property
    def stt_configured(self) -> bool:
        return bool(self.soniox_api_key)

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_base_url and self.llm_model)

    @property
    def effective_stt(self) -> str:
        if self.stt_provider in ("soniox", "mock"):
            return self.stt_provider
        return "soniox" if self.stt_configured else "mock"

    def public_status(self) -> dict:
        """Det nettleseren får vite om oppsettet. Ingen hemmeligheter."""
        host = self.soniox_ws_url.split("//")[-1].split("/")[0]
        return {
            "stt": {
                "configured": self.stt_configured,
                "provider": "Soniox",
                "model": self.soniox_model,
                "host": host,
                "languages": self.stt_language_hints,
            },
            "llm": {
                "configured": self.llm_configured,
                "model": self.llm_model,
                "host": self.llm_base_url.split("//")[-1].split("/")[0],
                "reasoning_effort": self.llm_reasoning_effort or None,
            },
            "db": {"configured": bool(self.database_url)},
        }


settings = Settings()
