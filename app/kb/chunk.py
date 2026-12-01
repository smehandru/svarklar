"""Deler dokumenttekst i biter som passer både for søk og for et raskt prompt.

Mål: ca. 700–900 tegn per bit (≈ 120–150 ord). Korte nok til at fire biter
får plass i promptet uten å koste første-token-tid, lange nok til å bære et
helt resonnement. Nærmeste overskrift følger med som kontekst.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÆØÅ0-9«\"(])")
_HEADING_MD = re.compile(r"^#{1,6}\s+")


@dataclass
class Chunk:
    ord: int
    heading: str
    text: str

    def stored_text(self) -> str:
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def _is_heading(par: str) -> bool:
    if "\n" in par:
        return False
    if _HEADING_MD.match(par):
        return True
    if len(par) > 90 or len(par) < 3:
        return False
    if par.endswith((".", "!", "?", ":", ";", ",")):
        return par.endswith(":") and len(par) < 60
    words = par.split()
    return len(words) <= 12


def _split_long(par: str, target: int) -> list[str]:
    if len(par) <= target:
        return [par]
    sentences = _SENT_SPLIT.split(par)
    out: list[str] = []
    for sent in sentences:
        while len(sent) > target * 1.5:  # setning uten punktum, f.eks. tabellrad
            cut = sent.rfind(" ", 0, target)
            cut = cut if cut > target // 2 else target
            out.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            out.append(sent)
    return out


def chunk_text(text: str, target_chars: int = 850, overlap_chars: int = 140) -> list[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    heading = ""
    buf: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal buf, size
        body = " ".join(buf).strip()
        if len(body) >= 40 or (body and not chunks):
            chunks.append(Chunk(len(chunks), heading, body))
        buf, size = [], 0

    for par in paragraphs:
        if _is_heading(par):
            flush()
            heading = _HEADING_MD.sub("", par).rstrip(":").strip()
            continue
        for piece in _split_long(par.replace("\n", " "), target_chars):
            if size and size + len(piece) + 1 > target_chars:
                carry = buf[-1] if buf and len(buf[-1]) <= overlap_chars else ""
                flush()
                if carry:
                    buf, size = [carry], len(carry)
            buf.append(piece)
            size += len(piece) + 1
    flush()
    return chunks
