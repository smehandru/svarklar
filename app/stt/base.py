"""Felles grensesnitt for tale-til-tekst i sanntid."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Awaitable, Callable


@dataclass
class Token:
    text: str
    start_ms: int | None = None
    end_ms: int | None = None
    is_final: bool = False
    speaker: str | None = None


@dataclass
class SttEvent:
    kind: str  # "tokens" | "error" | "reset" | "closed"
    final: list[Token] = field(default_factory=list)
    nonfinal: list[Token] = field(default_factory=list)
    endpoint: bool = False
    message: str = ""
    fatal: bool = False


EventHandler = Callable[[SttEvent], Awaitable[None]]


class SttStream:
    """Én lydstrøm inn, tokens med taler-ID ut."""

    name = "stt"

    async def start(self) -> None:
        raise NotImplementedError

    async def send_audio(self, pcm: bytes) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError
