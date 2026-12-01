"""Én live-økt: lyd inn → transkript → svarforslag ut, med lavest mulig ventetid.

Kjernen er at vi ikke venter til spørsmålet er ferdig stilt. Så snart det er
nok ord til å skjønne hvor spørsmålet er på vei, startes et forslag
(spekulativt). Endrer spørsmålet seg, startes et nytt. Når intervjueren er
ferdig, beholdes forslaget hvis det dekker det som faktisk ble spurt om –
ellers lages et siste. Slik kan første linje stå på skjermen idet spørsmålet
avsluttes, selv om språkmodellen bruker flere hundre millisekunder på å komme
i gang.

Mens kandidaten svarer følger motoren med og oppdaterer rådene etter det
kandidaten faktisk sier.
"""
from __future__ import annotations

import asyncio
import logging
import re
import statistics
import time
from contextlib import aclosing
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Callable

from ..kb.index import tokenize
from ..llm import prompts
from ..llm.client import explain as explain_llm
from ..stt.base import SttEvent
from ..stt.mock import MockStream
from ..stt.soniox import SonioxStream, explain_connect_error
from .dialogue import CANDIDATE, INTERVIEWER, DialogState, Dialogue, words

log = logging.getLogger("svarklar.session")

QUESTION_WORDS = frozenset(
    "hva hvordan hvorfor hvilke hvilken hvilket hvem hvor når fortell beskriv forklar utdyp begrunn".split()
)
VERB_FIRST = frozenset("kan kunne vil ville har er var skal skulle mener tror synes bør burde må".split())
SUBJECTS = frozenset("du dere vi det de man den".split())
# Ord som kan snu meningen når de kommer helt til slutt i et spørsmål.
PIVOT = frozenset(
    "men ikke hvorfor hvordan hva hvem hvilke hvilken hvilket eller unntatt derimot likevel aldri ingen uten".split()
)


def has_cue(text: str) -> bool:
    """Ser dette ut som et spørsmål eller en oppfordring allerede nå?

    Spørreord hvor som helst, eller en setning som åpner med verb + subjekt
    («Kan du …», «Har dere …»).
    """
    for sentence in re.split(r"[.!?]+", text):
        w = words(sentence)
        if any(x in QUESTION_WORDS for x in w):
            return True
        if len(w) >= 2 and w[0] in VERB_FIRST and w[1] in SUBJECTS:
            return True
        if len(w) >= 3 and w[0] in ("og", "men", "så") and w[1] in VERB_FIRST and w[2] in SUBJECTS:
            return True
    return False


def covers(gen_words: list[str], final_words: list[str], min_ratio: float = 0.75, max_tail: int = 4) -> bool:
    """Dekker et forslag startet på gen_words det spørsmålet som til slutt ble stilt?

    Ja hvis det meste av spørsmålet var med da forslaget ble startet, det som
    kom etterpå er kort, og ingen av de nye ordene er av typen som snur
    meningen («men», «ikke», «hvorfor» …).
    """
    if not gen_words or not final_words:
        return False
    if gen_words == final_words:
        return True
    blocks = SequenceMatcher(None, gen_words, final_words, autojunk=False).get_matching_blocks()
    matched = sum(b.size for b in blocks)
    last_end = max((b.b + b.size for b in blocks if b.size), default=0)
    tail = final_words[last_end:]
    if matched / len(final_words) < min_ratio:
        return False
    if len(tail) > max_tail:
        return False
    return not any(t in PIVOT for t in tail)


def similar(a: str, b: str, threshold: float) -> bool:
    """Sier to åpningslinjer i praksis det samme? Sammenligner innholdsord."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= threshold


@dataclass
class Generation:
    id: int
    block_id: int
    reason: str
    speculative: bool
    q_text: str
    q_words: list[str]
    started: float
    stt_lag_ms: float = 0.0
    retrieval_ms: float = 0.0
    ttft_ms: float | None = None
    first_token_at: float | None = None
    text: str = ""
    done: bool = False
    dropped: bool = False
    failed: bool = False
    locked: bool = False
    lock_reported: bool = False
    q_final_end_ms: int = 0
    q_final_text: str = ""
    by: str = ""
    verified_for: list[str] | None = None
    metric: dict | None = None
    hits: list = field(default_factory=list)
    task: asyncio.Task | None = None


@dataclass
class Block:
    id: int
    answered: bool = False
    finalized: bool = False
    gen: Generation | None = None
    shown: Generation | None = None  # det som faktisk står på skjermen
    launches: int = 0
    last_launch_at: float = 0.0
    last_text: str = ""
    asker_ids: list[str] = field(default_factory=list)
    suggestion: prompts.Suggestion | None = None
    suggestion_hits: list = field(default_factory=list)
    question: str = ""
    follow_words: int = 0
    follow_at: float = 0.0
    follow_task: asyncio.Task | None = None
    verify_task: asyncio.Task | None = None
    metric: dict | None = None


class LiveSession:
    def __init__(self, emit: Callable[[dict], None], *, kb, llm, cfg, store, mock_llm_factory=None) -> None:
        self._emit_raw = emit
        self.kb = kb
        self.llm = llm
        self.cfg = cfg
        self.store = store
        self._mock_llm_factory = mock_llm_factory
        self.dialogue = Dialogue()
        self.stt = None
        self.mode = "mic"
        self.block: Block | None = None
        self._block_seq = 0
        self._gen_seq = 0
        self._sent_turns: dict[int, tuple] = {}
        self._last_mode = ""
        self._pause_handle: asyncio.TimerHandle | None = None
        self._cal: dict | None = None
        self._cal_handle: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task] = set()
        self._stopped = False
        self._started_at = 0.0
        self._last_speech_at = 0.0
        self._time_scale = 1.0
        self.rtt_ms = 0.0
        self._rtts: list[float] = []
        self.metrics: list[dict] = []
        self.scenario = ""
        self.style = "standard"
        self.lang = "bokmål"
        self.llm_ok = True
        self.demo_options: dict = {}  # manus/forsinkelse for simuleringer
        # Tellere som skrives til loggen når økten slutter. Ingen tekst fra
        # samtalen logges, bare antall – nok til å feilsøke og justere.
        self._count = {"final": 0, "nonfinal_with_speaker": 0, "nonfinal_without_speaker": 0, "endpoints": 0, "reconnects": 0}

    # ------------------------------------------------------------- hjelpere
    def emit(self, msg: dict) -> None:
        if not self._stopped or msg.get("t") in ("summary", "ended"):
            self._emit_raw(msg)

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    # ---------------------------------------------------------------- start
    async def start(self, mode: str, speed: float = 1.0) -> bool:
        self.mode = "demo" if mode == "demo" else "mic"
        saved = await self.store.get_settings()
        self.scenario = str(saved.get("scenario") or "")
        self.style = str(saved.get("style") or "standard")
        self.lang = str(saved.get("lang") or "bokmål")
        self._started_at = self._last_speech_at = time.perf_counter()

        if self.mode == "demo":
            self._time_scale = max(0.1, speed)
            self.stt = MockStream(self._on_stt, speed=self._time_scale, **self.demo_options)
            self.dialogue.set_role(self.dialogue._key("3"), CANDIDATE, exclusive=True)
            if not self.llm.configured and self._mock_llm_factory:
                self.llm = self._mock_llm_factory()
        else:
            if not self.cfg.stt_configured:
                self.emit({"t": "err", "fatal": True, "msg": "Talegjenkjenning er ikke satt opp ennå (SONIOX_API_KEY mangler i Railway). Prøv demoen i mellomtiden."})
                return False
            # Kontekst til talegjenkjenningen: hva slags samtale dette er, og
            # egennavn og fagord fra fagbasen som den ellers lett bommer på.
            context: dict = {
                "general": [
                    {"key": "domain", "value": "intervju"},
                    {"key": "setting", "value": "flere personer i samme rom"},
                ],
            }
            terms = self.kb.index.key_terms(120)
            if terms:
                context["terms"] = terms
            if self.scenario.strip():
                context["text"] = self.scenario.strip()[:1500]
            self.stt = SonioxStream(self.cfg, context, self._on_stt)
            if not self.llm.configured:
                self.llm_ok = False

        try:
            await self.stt.start()
        except Exception as exc:
            log.warning("STT-start feilet: %s", type(exc).__name__)
            self.emit({"t": "err", "fatal": True, "msg": explain_connect_error(exc)})
            return False

        self.emit(
            {
                "t": "ready",
                "mode": self.mode,
                "stt": self.stt.name,
                "llm": getattr(self.llm, "name", "llm"),
                "llm_ok": self.llm_ok,
                "kb_chunks": self.kb.index.size,
                "needs_cal": self.mode == "mic",
                "stt_connect_ms": round(getattr(self.stt, "connect_ms", 0) or 0),
            }
        )
        if not self.llm_ok:
            self.emit({"t": "info", "msg": "Språkmodell mangler (LLM_API_KEY) – viser bare transkripsjon."})
        self._spawn(self._housekeeping())
        return True

    async def _housekeeping(self) -> None:
        """Holder LLM-forbindelsen varm og stopper økter som er glemt åpne."""
        try:
            while not self._stopped:
                await self.llm.warm()
                now = time.perf_counter()
                if now - self._last_speech_at > self.cfg.idle_stop_s:
                    await self.stop("Ingen tale på en stund – økten ble stoppet for å spare kostnader.")
                    return
                if now - self._started_at > self.cfg.max_session_s:
                    await self.stop("Økten nådde makslengden og ble stoppet.")
                    return
                await asyncio.sleep(5)
        except asyncio.CancelledError:
            pass

    # ----------------------------------------------------------------- inn
    async def handle_audio(self, pcm: bytes) -> None:
        if self.stt is None or self._stopped or self.mode != "mic" or len(pcm) > 65536:
            return
        await self.stt.send_audio(pcm)

    async def handle_message(self, msg: dict) -> None:
        kind = msg.get("t")
        if kind == "ping":
            rtt = msg.get("rtt")
            if isinstance(rtt, (int, float)) and 0 <= rtt < 5000:
                self._rtts = (self._rtts + [float(rtt)])[-7:]
                self.rtt_ms = statistics.median(self._rtts)
            self.emit({"t": "pong", "ts": msg.get("ts")})
        elif kind == "cal":
            self._start_calibration()
        elif kind == "cal_cancel":
            self._cal = None
            if self._cal_handle:
                self._cal_handle.cancel()
        elif kind == "role":
            speaker = str(msg.get("sp") or "")
            role = CANDIDATE if msg.get("role") == CANDIDATE else INTERVIEWER
            if speaker:
                self.dialogue.set_role(speaker, role)
                self._roles_changed()
        elif kind == "me":
            speaker = self.dialogue.current_speaker()
            if speaker:
                self.dialogue.set_role(speaker, CANDIDATE)
                self._roles_changed()
        elif kind == "regen":
            self._regenerate()
        elif kind == "stop":
            await self.stop("")

    def _roles_changed(self) -> None:
        """En taler har fått ny rolle. Det kan bety at det vi trodde var et
        spørsmål, egentlig var kandidatens eget svar – da bygges blokken på nytt."""
        self._push_transcript(full=True)
        state = self.dialogue.state()
        blk = self.block
        if blk is not None and blk.last_text and state.question != blk.last_text:
            for task in (blk.gen.task if blk.gen else None, blk.verify_task, blk.follow_task):
                if task and not task.done():
                    task.cancel()
            blk = self._new_block()
            if self.llm_ok and len(words(state.question)) >= 3:
                blk.last_text = blk.question = state.question
                blk.asker_ids = list(state.asker_ids)
                gen = self._launch(blk, state, "rolle rettet", speculative=False)
                self._lock(blk, gen, state)
                if state.mode == "answer":
                    blk.answered = True
        self._evaluate(endpoint=False)

    def _regenerate(self) -> None:
        state = self.dialogue.state()
        blk = self.block
        if blk is None or not state.question:
            return
        self._launch(blk, state, "manuell", speculative=False)
        if blk.gen:
            self._lock(blk, blk.gen, state)

    # ---------------------------------------------------------- kalibrering
    def _start_calibration(self) -> None:
        self._cal = {"final": {}}
        if self._cal_handle:
            self._cal_handle.cancel()
        self._cal_handle = asyncio.get_running_loop().call_later(12 / self._time_scale, self._calibration_timeout)
        self.emit({"t": "cal", "status": "listening"})

    def _calibration_timeout(self) -> None:
        if self._cal is not None:
            self._cal = None
            self.emit({"t": "cal", "status": "timeout"})

    def _calibration_step(self, ev: SttEvent) -> None:
        if self._cal is None:
            return
        for speaker, n in self.dialogue.speaker_word_counts(ev.final).items():
            self._cal["final"][speaker] = self._cal["final"].get(speaker, 0) + n
        totals = dict(self._cal["final"])
        for speaker, n in self.dialogue.speaker_word_counts(ev.nonfinal).items():
            totals[speaker] = totals.get(speaker, 0) + n
        if not totals:
            return
        speaker, n = max(totals.items(), key=lambda kv: kv[1])
        if n >= 4:
            self._cal = None
            if self._cal_handle:
                self._cal_handle.cancel()
            self.dialogue.set_role(speaker, CANDIDATE, exclusive=True)
            self.emit({"t": "cal", "status": "ok", "sp": speaker})
            self._push_transcript(full=True)

    # ------------------------------------------------------------- STT-hendelser
    async def _on_stt(self, ev: SttEvent) -> None:
        if self._stopped:
            return
        if ev.kind == "tokens":
            if ev.final or ev.nonfinal:
                self._last_speech_at = time.perf_counter()
            self._count["final"] += len(ev.final)
            self._count["endpoints"] += 1 if ev.endpoint else 0
            for tok in ev.nonfinal:
                self._count["nonfinal_with_speaker" if tok.speaker is not None else "nonfinal_without_speaker"] += 1
            if ev.final:
                self.dialogue.add_final(ev.final)
            self.dialogue.set_tail(ev.nonfinal)
            if ev.endpoint:
                self.dialogue.close_open()
            self._calibration_step(ev)
            self._push_transcript()
            self._evaluate(endpoint=ev.endpoint)
        elif ev.kind == "reset":
            self._count["reconnects"] += 1
            self.dialogue.reset_speakers()
            self._cancel_pause()
            self.emit({"t": "info", "msg": "Koblet til talegjenkjenningen på nytt. Trykk «Det er meg nå» neste gang du snakker.", "recal": True})
        elif ev.kind == "error":
            self.emit({"t": "err", "msg": ev.message, "fatal": ev.fatal})
            if ev.fatal:
                await self.stop("")
        elif ev.kind == "closed":
            if self.mode == "demo":
                await self.stop(ev.message or "Demoen er ferdig.")

    def _push_transcript(self, full: bool = False) -> None:
        turns, tail = [], []
        for item in self.dialogue.view(last=30):
            if item["id"] is None:
                tail.append(item)
                continue
            key = (item["text"], item["label"], item["role"], item["live"])
            if full or self._sent_turns.get(item["id"]) != key:
                self._sent_turns[item["id"]] = key
                turns.append(item)
        if turns or tail or full:
            self.emit({"t": "tr", "turns": turns, "tail": tail, "full": full})

    # ------------------------------------------------------------ beslutninger
    def _covers(self, gen: Generation, w: list[str]) -> bool:
        return covers(gen.q_words, w, self.cfg.keep_coverage, self.cfg.keep_max_tail)

    def _stt_lag_ms(self, audio_end_ms: int) -> float:
        wall = self.stt.wall_of(audio_end_ms) if self.stt else None
        return max(0.0, (time.perf_counter() - wall) * 1000 * self._time_scale) if wall is not None else 0.0

    def _new_block(self) -> Block:
        self._block_seq += 1
        self._cancel_pause()
        old = self.block
        if old and old.follow_task and not old.follow_task.done():
            old.follow_task.cancel()
        self.block = Block(self._block_seq)
        self.emit({"t": "block", "id": self.block.id})
        return self.block

    def _maybe_assign_candidate(self, state: DialogState) -> DialogState:
        """Ingen kalibrert kandidat: den som tar ordet rett etter et ferdig
        stilt spørsmål, og som ikke var med på å stille det, antas å være
        kandidaten. Kan rettes med ett trykk i transkriptet."""
        blk = self.block
        if self.dialogue.has_candidate() or blk is None or not blk.finalized or blk.answered:
            return state
        if blk.shown is None or state.mode != "question":
            return state
        newcomers = [sp for sp in state.asker_ids if sp not in blk.asker_ids]
        if not newcomers:
            return state
        self.dialogue.set_role(newcomers[0], CANDIDATE)
        self.emit({"t": "info", "msg": "Antar at den som svarer nå er deg. Trykk på en replikk for å rette.", "assumed": newcomers[0]})
        self._push_transcript(full=True)
        return self.dialogue.state()

    def _evaluate(self, endpoint: bool) -> None:
        if self._cal is not None or self._stopped:
            return
        state = self._maybe_assign_candidate(self.dialogue.state())
        if state.mode != self._last_mode:
            self._last_mode = state.mode
            self.emit({"t": "mode", "mode": state.mode})
        if state.mode == "question":
            self._on_question(state, endpoint)
        elif state.mode == "answer":
            self._on_answer(state, endpoint)

    def _on_question(self, state: DialogState, endpoint: bool) -> None:
        blk = self.block
        if blk is None or blk.answered:
            blk = self._new_block()
        w = words(state.question)
        now = time.perf_counter()
        changed = state.question != blk.last_text
        if changed:
            blk.last_text = state.question
            blk.question = state.question
            self._arm_pause(blk, state.question)

        if endpoint:
            self._finalize(blk, state, w, hard=True)
            return
        if not changed or not self.llm_ok:
            return
        if state.question.rstrip().endswith("?"):
            # Et spørsmålstegn er som regel slutten. Kommer det mer, tar vi det da.
            self._finalize(blk, state, w, hard=False)
            return
        gen = blk.gen
        alive = gen is not None and not gen.failed
        if alive and self._covers(gen, w):
            return  # forslaget som er i gang, holder fortsatt hvis spørsmålet slutter nå
        if not alive:
            enough = (has_cue(state.question) and len(w) >= self.cfg.spec_first_words_cue) or len(w) >= self.cfg.spec_first_words
            if not enough:
                return
        if (now - blk.last_launch_at) * 1000 * self._time_scale >= self.cfg.min_launch_gap_ms:
            self._launch(blk, state, "tidlig", speculative=True)

    def _finalize(self, blk: Block, state: DialogState, w: list[str], hard: bool) -> None:
        """Spørsmålet ser ferdig ut. Behold forslaget som er i gang, eller lag et siste.

        hard=True: talegjenkjenningen har meldt at taleren er ferdig.
        hard=False: teksten endte med spørsmålstegn.
        """
        if hard:
            self._cancel_pause()
            blk.finalized = True
            blk.asker_ids = list(state.asker_ids)
        if len(w) < 2 or not self.llm_ok:
            return
        gen = blk.gen
        keep = gen is not None and not gen.failed and self._covers(gen, w)
        if keep and gen.dropped and state.question.rstrip().endswith("?") and gen.q_words != w:
            keep = False  # et tidlig «ikke noe å svare på» stoler vi ikke på når det endte i et spørsmål
        if not keep:
            gen = self._launch(blk, state, "ferdig" if hard else "spørsmålstegn", speculative=False)
        elif gen.q_words != w and gen.verified_for != w:
            # Forslaget ble startet før de siste ordene kom. Vis det nå, men
            # kontroller mot hele spørsmålet i bakgrunnen.
            gen.verified_for = list(w)
            self._verify(blk, gen, state)
        self._lock(blk, gen, state)

    def _on_answer(self, state: DialogState, endpoint: bool) -> None:
        blk = self.block
        if blk is None:
            return
        now = time.perf_counter()
        if not blk.answered:
            blk.answered = True
            self._cancel_pause()
            blk.asker_ids = blk.asker_ids or list(state.asker_ids)
            if blk.gen is None and self.llm_ok and len(words(state.question)) >= 3:
                # Kandidaten kom oss i forkjøpet. Lag forslaget likevel, så
                # oppfølgingen har noe å bygge på.
                blk.question = state.question
                self._launch(blk, state, "svar startet", speculative=False)
            # Kandidaten har begynt: det som står på skjermen gjelder.
            if blk.gen is not None and not blk.gen.locked and not blk.gen.dropped:
                self._lock(blk, blk.gen, state)
        if not self.llm_ok or blk.suggestion is None:
            return
        aw = len(words(state.answer))
        grown = aw - blk.follow_words
        due = grown >= self.cfg.follow_step_words and (now - blk.follow_at) * 1000 * self._time_scale >= self.cfg.follow_min_gap_ms
        if endpoint and grown >= 3:
            due = True
        if due and (blk.follow_task is None or blk.follow_task.done()):
            blk.follow_words = aw
            blk.follow_at = now
            blk.follow_task = self._spawn(self._run_follow(blk, state.answer))

    # ------------------------------------------------------------- pausevakt
    def _arm_pause(self, blk: Block, text: str) -> None:
        self._cancel_pause()
        delay = self.cfg.pause_ms / 1000 / self._time_scale
        self._pause_handle = asyncio.get_running_loop().call_later(delay, self._on_pause, blk.id, text)

    def _cancel_pause(self) -> None:
        if self._pause_handle:
            self._pause_handle.cancel()
            self._pause_handle = None

    def _on_pause(self, block_id: int, text: str) -> None:
        """Ingen nye ord på en liten stund: sannsynligvis ferdig spurt."""
        blk = self.block
        if self._stopped or blk is None or blk.id != block_id or blk.answered or not self.llm_ok:
            return
        state = self.dialogue.state()
        if state.mode != "question" or state.question != text:
            return
        w = words(text)
        if len(w) < 3 and "?" not in text:
            return
        if not self.cfg.stt_endpoint_detection and self.mode == "mic":
            # Uten endepunkt fra talegjenkjenningen er pausen vårt «ferdig snakket».
            self._finalize(blk, state, w, hard=True)
            return
        if blk.gen is not None and not blk.gen.failed and self._covers(blk.gen, w):
            return
        self._launch(blk, state, "pause", speculative=True)

    # ------------------------------------------------------------- generering
    def _new_generation(self, state: DialogState, block_id: int, reason: str, speculative: bool) -> Generation:
        self._gen_seq += 1
        return Generation(
            id=self._gen_seq,
            block_id=block_id,
            reason=reason,
            speculative=speculative,
            q_text=" ".join(state.question.split()[-130:]),
            q_words=words(state.question),
            started=time.perf_counter(),
            stt_lag_ms=self._stt_lag_ms(state.question_end_ms),
            by=state.question_speaker,
        )

    def _launch(self, blk: Block, state: DialogState, reason: str, speculative: bool) -> Generation:
        prev = blk.gen
        if prev and prev.task and not prev.task.done():
            prev.task.cancel()
        if blk.verify_task and not blk.verify_task.done():
            blk.verify_task.cancel()
        gen = self._new_generation(state, blk.id, reason, speculative)
        blk.gen = gen
        blk.launches += 1
        blk.last_launch_at = gen.started
        gen.task = self._spawn(self._run_generation(blk, gen, state))
        return gen

    def _verify(self, blk: Block, kept: Generation, state: DialogState) -> None:
        if blk.verify_task and not blk.verify_task.done():
            blk.verify_task.cancel()
        check = self._new_generation(state, blk.id, "kontroll", speculative=False)
        blk.verify_task = self._spawn(self._run_verify(blk, kept, check, state))

    def _lock(self, blk: Block, gen: Generation, state: DialogState) -> None:
        gen.locked = True
        gen.q_final_end_ms = state.question_end_ms
        gen.q_final_text = state.question[-240:]
        if gen.first_token_at is not None and not gen.dropped:
            self._report_lock(blk, gen)

    def _visible_ms(self, gen: Generation, end_ms: int) -> float:
        """Tid fra spørsmålets siste ord til første linje er synlig hos kandidaten.

        Serveren ser lyden når den kommer frem og sender teksten når den er
        klar; nettverksrunden til og fra mobilen (målt av klienten) legges til.
        """
        wall = self.stt.wall_of(end_ms) if self.stt else None
        if wall is None or gen.first_token_at is None:
            return 0.0
        return (gen.first_token_at - wall) * 1000 * self._time_scale + self.rtt_ms

    def _report_lock(self, blk: Block, gen: Generation) -> None:
        if gen.lock_reported:
            return
        gen.lock_reported = True
        visible_ms = self._visible_ms(gen, gen.q_final_end_ms)
        metric = {
            "e2e_ms": round(max(0.0, visible_ms)),
            "early": visible_ms <= 0,
            "lead_ms": round(-visible_ms) if visible_ms < 0 else 0,
            "stt_lag_ms": round(gen.stt_lag_ms),
            "retrieval_ms": round(gen.retrieval_ms, 1),
            "ttft_ms": round(gen.ttft_ms or 0),
            "rtt_ms": round(self.rtt_ms),
            "reason": gen.reason,
            "launches": blk.launches,
            "kept_early": gen.speculative,
            "revised": False,
        }
        gen.metric = metric
        # Ett tall per spørsmål: fortsetter intervjueren etter en pause, er det
        # den siste målingen for blokken som gjelder.
        if blk.metric is not None and blk.metric in self.metrics:
            self.metrics.remove(blk.metric)
        blk.metric = metric
        self.metrics.append(metric)
        self.emit({"t": "sg_lock", "id": gen.id, "block": blk.id, "m": metric, "q": gen.q_final_text})

    async def _prepare(self, gen: Generation, state: DialogState) -> tuple[list[dict], list[dict]]:
        t0 = time.perf_counter()
        query = " ".join(state.question.split()[-60:])
        hits, _timing = await self.kb.search(query, k=self.cfg.kb_top_k)
        gen.hits = hits
        gen.retrieval_ms = (time.perf_counter() - t0) * 1000
        return prompts.suggestion_messages(
            scenario=self.scenario,
            style=self.style,
            lang=self.lang,
            hits=hits,
            history=state.history,
            question=gen.q_text,
            speaker=state.question_speaker or "Intervjuer",
            speculative=gen.reason == "tidlig",
        )

    async def _run_generation(self, blk: Block, gen: Generation, state: DialogState) -> None:
        try:
            messages, sources = await self._prepare(gen, state)
            t_llm = time.perf_counter()
            showing = False
            async with aclosing(self.llm.stream(messages)) as stream:
                async for piece in stream:
                    gen.text += piece
                    if showing:
                        self.emit({"t": "sg_delta", "id": gen.id, "d": piece})
                        continue
                    head = gen.text.lstrip()
                    if len(head) < 5 and "\n" not in head:
                        continue  # for kort til å avgjøre om det er PASS
                    if prompts.is_pass(head):
                        gen.dropped = True
                        break
                    showing = True
                    self._show(blk, gen, sources, t_llm)
            if not showing and not gen.dropped:
                if gen.text.strip() and not prompts.is_pass(gen.text):
                    self._show(blk, gen, sources, t_llm)
                else:
                    gen.dropped = True
            gen.done = True
            if gen.dropped:
                self._clear_shown(blk, gen.id)
                return
            blk.suggestion = prompts.parse_suggestion(gen.text)
            blk.suggestion_hits = gen.hits
            self.emit({"t": "sg_end", "id": gen.id})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            gen.failed = True
            gen.done = True
            log.warning("Generering feilet: %s", exc)
            self.emit({"t": "err", "msg": explain_llm(exc), "fatal": False})

    def _clear_shown(self, blk: Block, gen_id: int) -> None:
        clear = blk.shown is not None
        if clear:
            blk.shown = None
            blk.suggestion = None
        self.emit({"t": "sg_drop", "id": gen_id, "block": blk.id, "clear": clear})

    def _show(self, blk: Block, gen: Generation, sources: list[dict], t_llm: float, update: bool = False) -> None:
        gen.first_token_at = time.perf_counter()
        gen.ttft_ms = (gen.first_token_at - t_llm) * 1000
        blk.shown = gen
        self.emit(
            {
                "t": "sg_start",
                "id": gen.id,
                "block": blk.id,
                "spec": not gen.locked,
                "upd": update,
                "q": gen.q_text[-240:],
                "by": gen.by,
                "sources": sources,
                "reason": gen.reason,
            }
        )
        self.emit({"t": "sg_delta", "id": gen.id, "d": gen.text.lstrip()})
        if gen.locked and not update:
            self._report_lock(blk, gen)

    # ----------------------------------------------- kontroll av tidlige forslag
    async def _verdict(self, blk: Block, kept: Generation, head: str) -> str:
        """Sammenligner kontrollsvaret (hele spørsmålet) med det tidlige forslaget."""
        for _ in range(40):  # vent til det tidlige forslaget har en første linje
            if blk.gen is not kept or self._stopped:
                return "stale"
            if kept.done or kept.failed or "\n" in kept.text.lstrip():
                break
            await asyncio.sleep(0.05 / self._time_scale)
        if blk.gen is not kept:
            return "stale"
        new_pass = prompts.is_pass(head)
        if kept.dropped:
            return "keep" if new_pass else "replace"
        if kept.failed or not kept.text.strip():
            return "keep" if new_pass else "replace"
        if new_pass:
            return "clear"
        kept_first = kept.text.lstrip().split("\n")[0]
        new_first = head.split("\n")[0]
        return "keep" if similar(kept_first, new_first, self.cfg.verify_similarity) else "replace"

    def _switch_to(self, blk: Block, kept: Generation, check: Generation, sources: list[dict], t_llm: float) -> None:
        if kept.task and not kept.task.done():
            kept.task.cancel()
        check.locked = True
        check.q_final_end_ms = kept.q_final_end_ms
        revised = kept.lock_reported
        blk.gen = check
        self._show(blk, check, sources, t_llm, update=revised)
        if revised:
            check.lock_reported = True
            metric = kept.metric or {}
            metric["revised"] = True
            metric["final_ms"] = round(max(0.0, self._visible_ms(check, check.q_final_end_ms)))
            self.emit({"t": "sg_rev", "id": check.id, "prev": kept.id, "block": blk.id, "m": metric})

    async def _run_verify(self, blk: Block, kept: Generation, check: Generation, state: DialogState) -> None:
        try:
            messages, sources = await self._prepare(check, state)
            t_llm = time.perf_counter()
            switched = False
            async with aclosing(self.llm.stream(messages)) as stream:
                async for piece in stream:
                    check.text += piece
                    if switched:
                        self.emit({"t": "sg_delta", "id": check.id, "d": piece})
                        continue
                    head = check.text.lstrip()
                    is_pass = len(head) >= 5 and prompts.is_pass(head)
                    if "\n" not in head and len(head) < 220 and not is_pass:
                        continue  # vent på hele første linje
                    verdict = await self._verdict(blk, kept, head)
                    if verdict == "replace":
                        switched = True
                        self._switch_to(blk, kept, check, sources, t_llm)
                        continue
                    if verdict == "clear":
                        if kept.task and not kept.task.done():
                            kept.task.cancel()
                        if kept.metric is not None:
                            kept.metric["revised"] = True
                        self._clear_shown(blk, check.id)
                    return
            if not switched:
                head = check.text.strip()
                if not head or await self._verdict(blk, kept, head) != "replace":
                    return
                self._switch_to(blk, kept, check, sources, t_llm)
            check.done = True
            blk.suggestion = prompts.parse_suggestion(check.text)
            blk.suggestion_hits = check.hits
            self.emit({"t": "sg_end", "id": check.id})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Kontroll av tidlig forslag feilet: %s", exc)

    async def _run_follow(self, blk: Block, answer: str) -> None:
        try:
            if blk.suggestion is None:
                return
            t0 = time.perf_counter()
            messages = prompts.follow_messages(
                lang=self.lang,
                question=blk.question,
                suggestion=blk.suggestion,
                hits=blk.suggestion_hits,
                answer=answer,
            )
            text = await self.llm.complete(messages, max_tokens=140)
            parsed = prompts.parse_follow(text)
            if parsed is None or self.block is not blk:
                return
            parsed.update({"t": "follow", "block": blk.id, "ms": round((time.perf_counter() - t0) * 1000)})
            self.emit(parsed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Oppfølging feilet: %s", exc)

    # ----------------------------------------------------------------- stopp
    def summary(self) -> dict:
        times = [m["e2e_ms"] for m in self.metrics]
        return {
            "t": "summary",
            "questions": len(times),
            "median_ms": round(statistics.median(times)) if times else None,
            "max_ms": max(times) if times else None,
            "early": sum(1 for m in self.metrics if m["early"]),
            "under_300": sum(1 for t in times if t <= 300),
            "revised": sum(1 for m in self.metrics if m.get("revised")),
            "duration_s": round(time.perf_counter() - self._started_at) if self._started_at else 0,
            "sim": {
                "stt": getattr(self.stt, "name", "") == "mock",
                "llm": getattr(self.llm, "name", "") == "mock",
            },
            "metrics": self.metrics[-50:],
        }

    async def stop(self, reason: str) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._cancel_pause()
        if self._cal_handle:
            self._cal_handle.cancel()
        current = asyncio.current_task()
        for task in list(self._tasks):
            if task is not current:
                task.cancel()
        if self.stt is not None:
            try:
                await self.stt.close()
            except Exception:
                pass
        summary = self.summary()
        log.info(
            "Økt slutt: modus=%s varighet=%ss spørsmål=%s median=%sms under300=%s justert=%s forslagskall=%s tokens=%s",
            self.mode, summary["duration_s"], summary["questions"], summary["median_ms"], summary["under_300"],
            summary["revised"], self._gen_seq, self._count,
        )
        self.emit(summary)
        self.emit({"t": "ended", "msg": reason})
