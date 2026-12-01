"""Dialogtilstand: hvem sa hva, hvem er kandidaten, og hva er «siste spørsmål».

Talegjenkjenningen gir tokens merket med taler-ID ("1", "2", …). Her settes
de sammen til replikker, taler-ID-ene knyttes til roller, og dialogen deles i
blokker: det intervjuerne har sagt siden kandidaten sist snakket (spørsmålet),
og det kandidaten har sagt siden (svaret). Dette skjer uansett om kandidaten
bruker forslagene eller ikke – alt som sies blir med i konteksten videre.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..stt.base import Token

_WORD = re.compile(r"[0-9A-Za-zÆØÅæøåÉéÈèÜüÖöÄä]+")

CANDIDATE = "candidate"
INTERVIEWER = "interviewer"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


@dataclass
class Turn:
    id: int
    speaker: str
    text: str = ""
    start_ms: int = 0
    end_ms: int = 0
    closed: bool = False


@dataclass
class Segment:
    """En sammenhengende ytring fra én taler: endelig tekst pluss det som er på vei."""

    speaker: str
    text: str
    start_ms: int
    end_ms: int
    turn_id: int | None  # None = bare ikke-endelige tokens ennå
    live: bool  # noe av teksten kan fortsatt endre seg
    open: bool  # taleren kan fortsette på denne ytringen

    @property
    def n_words(self) -> int:
        return len(words(self.text))

    @property
    def significant(self) -> bool:
        """Korte bekreftelser («ja», «mhm») skal ikke bytte hvem som har ordet."""
        return self.n_words >= 3 or "?" in self.text


@dataclass
class DialogState:
    mode: str  # "idle" | "question" | "answer"
    question: str = ""
    question_speaker: str = ""
    question_end_ms: int = 0
    question_live: bool = False
    answer: str = ""
    answer_live: bool = False
    asker_ids: list[str] = field(default_factory=list)
    answer_ids: list[str] = field(default_factory=list)
    history: str = ""


class Dialogue:
    def __init__(self) -> None:
        self.turns: list[Turn] = []
        self.tail: list[Token] = []
        self.roles: dict[str, str] = {}
        self._order: list[str] = []  # talere i den rekkefølgen de først ble hørt
        self._next_id = 1
        self._epoch = 0  # øker når STT-strømmen startes på nytt (nye taler-ID-er)
        self._last_speaker = self._key("1")

    # ----------------------------------------------------------------- talere
    def _key(self, raw: str | None) -> str:
        return f"{self._epoch}:{raw}" if raw is not None else self._last_speaker

    def _note(self, speaker: str) -> None:
        if speaker not in self._order:
            self._order.append(speaker)

    def _current(self, speaker: str) -> bool:
        return speaker.startswith(f"{self._epoch}:")

    def role_of(self, speaker: str) -> str:
        return self.roles.get(speaker, INTERVIEWER)

    def has_candidate(self) -> bool:
        return any(r == CANDIDATE and self._current(sp) for sp, r in self.roles.items())

    def candidate_id(self) -> str | None:
        for sp, role in self.roles.items():
            if role == CANDIDATE and self._current(sp):
                return sp
        return None

    def set_role(self, speaker: str, role: str, exclusive: bool = False) -> None:
        """Sett rolle. Flere taler-ID-er kan være kandidaten samtidig – det
        trengs når talerskillet deler én stemme i to. exclusive=True (brukt
        ved kalibrering) gjør denne ID-en til den eneste kandidaten."""
        if role == CANDIDATE and exclusive:
            for sp, r in list(self.roles.items()):
                if r == CANDIDATE and sp != speaker and self._current(sp):
                    self.roles[sp] = INTERVIEWER
        self.roles[speaker] = role

    def current_speaker(self) -> str | None:
        """Den som snakker akkurat nå (siste ytring)."""
        segs = self.segments(last=3)
        return segs[-1].speaker if segs else None

    def label_of(self, speaker: str) -> str:
        if self.role_of(speaker) == CANDIDATE:
            return "Kandidat"
        others = [sp for sp in self._order if self.role_of(sp) != CANDIDATE]
        try:
            idx = others.index(speaker)
        except ValueError:
            idx = len(others)
        return f"Intervjuer {_LETTERS[idx % len(_LETTERS)]}"

    def reset_speakers(self) -> None:
        """STT-strømmen ble startet på nytt: taler-ID-ene derfra er ikke de samme."""
        self.close_open()
        self.tail = []
        self._epoch += 1
        self._last_speaker = self._key("1")

    # ------------------------------------------------------------------ tokens
    def add_final(self, tokens: list[Token]) -> None:
        for tok in tokens:
            speaker = self._key(tok.speaker)
            self._last_speaker = speaker
            open_turn = self.turns[-1] if self.turns and not self.turns[-1].closed else None
            if not tok.text.strip():
                if open_turn is not None:
                    open_turn.text += tok.text
                continue
            if open_turn is None or open_turn.speaker != speaker:
                if open_turn is not None:
                    open_turn.closed = True
                open_turn = Turn(self._next_id, speaker, start_ms=tok.start_ms or 0)
                self._next_id += 1
                self.turns.append(open_turn)
                self._note(speaker)
            open_turn.text += tok.text
            if tok.end_ms is not None:
                open_turn.end_ms = max(open_turn.end_ms, tok.end_ms)
        if len(self.turns) > 400:
            del self.turns[:100]

    def set_tail(self, tokens: list[Token]) -> None:
        self.tail = tokens

    def close_open(self) -> None:
        if self.turns:
            self.turns[-1].closed = True

    def speaker_word_counts(self, tokens: list[Token]) -> dict[str, int]:
        """Antall ord per taler i en tokenliste (brukes ved stemmekalibrering)."""
        counts: dict[str, int] = {}
        speaker = self._last_speaker
        for tok in tokens:
            speaker = self._key(tok.speaker) if tok.speaker is not None else speaker
            n = len(words(tok.text))
            if n:
                counts[speaker] = counts.get(speaker, 0) + n
        return counts

    # ---------------------------------------------------------------- utsnitt
    def segments(self, last: int = 40) -> list[Segment]:
        segs: list[Segment] = []
        recent = self.turns[-last:]
        for i, turn in enumerate(recent):
            if turn.text.strip():
                is_last = i == len(recent) - 1
                segs.append(
                    Segment(turn.speaker, turn.text, turn.start_ms, turn.end_ms, turn.id, False, is_last and not turn.closed)
                )
        speaker = self._last_speaker
        for tok in self.tail:
            speaker = self._key(tok.speaker) if tok.speaker is not None else speaker
            if segs and segs[-1].speaker == speaker and segs[-1].open:
                seg = segs[-1]
                seg.text += tok.text
                seg.live = True
            elif tok.text.strip():
                seg = Segment(speaker, tok.text, tok.start_ms or 0, tok.end_ms or 0, None, True, True)
                if segs:
                    segs[-1].open = False
                segs.append(seg)
                self._note(speaker)
            else:
                continue
            if tok.end_ms is not None:
                seg.end_ms = max(seg.end_ms, tok.end_ms)
        for seg in segs:
            seg.text = " ".join(seg.text.split())
        return [s for s in segs if s.text]

    def state(self) -> DialogState:
        all_segs = self.segments()
        sig = [(i, s) for i, s in enumerate(all_segs) if s.significant]
        if not sig:
            return DialogState("idle")
        last_role = self.role_of(sig[-1][1].speaker)
        i = len(sig)
        while i > 0 and self.role_of(sig[i - 1][1].speaker) == last_role:
            i -= 1
        block = sig[i:]
        if last_role == INTERVIEWER:
            q, answer = block, []
        else:
            answer = block
            j = i
            while j > 0 and self.role_of(sig[j - 1][1].speaker) == INTERVIEWER:
                j -= 1
            q = sig[j:i]
        first_idx = q[0][0] if q else answer[0][0]
        lines: list[str] = []
        total = 0
        for seg in reversed(all_segs[:first_idx]):
            line = f"{self.label_of(seg.speaker)}: {seg.text}"
            if len(line) > 380:
                line = line[:379] + "…"
            total += len(line)
            if len(lines) >= 10 or total > 1500:
                break
            lines.append(line)
        asker_ids: list[str] = []
        for _i, s in q:
            if s.speaker not in asker_ids:
                asker_ids.append(s.speaker)
        answer_ids: list[str] = []
        for _i, s in answer:
            if s.speaker not in answer_ids:
                answer_ids.append(s.speaker)
        return DialogState(
            mode="question" if last_role == INTERVIEWER else "answer",
            question=" ".join(s.text for _i, s in q),
            question_speaker=self.label_of(q[-1][1].speaker) if q else "",
            question_end_ms=q[-1][1].end_ms if q else 0,
            question_live=any(s.live for _i, s in q),
            answer=" ".join(s.text for _i, s in answer),
            answer_live=any(s.live for _i, s in answer),
            asker_ids=asker_ids,
            answer_ids=answer_ids,
            history="\n".join(reversed(lines)),
        )

    def view(self, last: int = 30) -> list[dict]:
        return [
            {
                "id": seg.turn_id,
                "sp": seg.speaker,
                "label": self.label_of(seg.speaker),
                "role": self.role_of(seg.speaker),
                "text": seg.text,
                "live": seg.live,
            }
            for seg in self.segments(last=last)
        ]
