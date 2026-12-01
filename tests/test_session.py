"""Oppførselen til sanntidsmotoren med manus: roller, tidligstart, kontroll og oppfølging."""
import asyncio

from app.config import settings
from app.db import MemoryStore
from app.engine.dialogue import CANDIDATE
from app.engine.session import LiveSession
from app.kb.embed import HashEmbedder
from app.kb.service import KnowledgeBase
from app.llm.mock import MockLlm

SPEED = 8.0


class ScriptedLlm(MockLlm):
    """Svarer ulikt på tidlige og fullstendige spørsmål når testen ber om det."""

    def __init__(self, differ=False):
        super().__init__(ttft_ms=20, tokens_per_s=4000)
        self.differ = differ

    def _answer(self, messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "JSON-objekt" in system:
            return '{"dekket":[0],"neste":"Gi et eksempel.","obs":"","ferdig":false}'
        last = user.split("SISTE FRA INTERVJUERNE")[-1].split("\n")[1]
        if "velkommen" in last.lower() and "?" not in last:
            return "PASS"
        if self.differ and last.rstrip().endswith("?"):
            return "KJERNE: Feilen min var at jeg eskalerte altfor sent.\n• Lærdom [GK]"
        return "KJERNE: Jeg leverte prosjektet og holdt planen hele veien.\n• Eksempel [GK]"


async def run(script, *, llm=None, roles=None, during=None):
    store = MemoryStore()
    kb = KnowledgeBase(store, HashEmbedder(), "test")
    await kb.startup()
    events = []
    session = LiveSession(events.append, kb=kb, llm=llm or ScriptedLlm(), cfg=settings, store=store)
    session.demo_options = {"script": script, "start_delay_ms": 200}
    await session.start("demo", speed=SPEED)
    session.dialogue.roles.clear()
    for speaker in roles or []:
        session.dialogue.set_role(session.dialogue._key(speaker), CANDIDATE, exclusive=True)
    if during:
        asyncio.create_task(during(session, events))
    while not session._stopped:
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.05)
    return session, events


def of(events, kind):
    return [e for e in events if e["t"] == kind]


def shown_text(events, gen_id):
    return "".join(e["d"] for e in of(events, "sg_delta") if e["id"] == gen_id)


async def test_smalltalk_gives_no_card_and_question_gives_one():
    script = [
        ("1", "Velkommen skal du ha, fint at du kunne komme.", 900),
        ("2", "Takk for det, hyggelig å være her i dag.", 900),
        ("1", "Fortell om det vanskeligste prosjektet du har ledet og hvordan det gikk til slutt?", 1200),
        ("2", "Det var en stor omlegging som jeg ledet i to år med godt resultat.", 800),
    ]
    session, events = await run(script, roles=["2"])
    locks = of(events, "sg_lock")
    assert len(locks) == 1
    assert shown_text(events, locks[0]["id"]).startswith("KJERNE: Jeg leverte")
    assert locks[0]["q"].endswith("til slutt?")
    assert of(events, "follow"), "skal følge med mens kandidaten svarer"
    # det kandidaten sa uten hjelp, er med i historikken
    assert "Kandidat: Takk for det" in session.dialogue.state().history or "Takk for det" in str(events)


async def test_early_answer_is_replaced_when_full_question_means_something_else():
    script = [
        ("1", "Du ledet prosjektet i to år og hva gjorde du da som du i ettertid ser var direkte galt?", 1500),
        ("2", "Jeg ventet for lenge med å si ifra om forsinkelsen.", 800),
    ]
    _session, events = await run(script, llm=ScriptedLlm(differ=True), roles=["2"])
    revs = of(events, "sg_rev")
    starts = of(events, "sg_start")
    final_ids = {e["id"] for e in starts if not e["spec"]}
    final_texts = [shown_text(events, i) for i in final_ids]
    assert any("eskalerte altfor sent" in t for t in final_texts), "det endelige kortet skal bygge på hele spørsmålet"
    if revs:  # et tidlig forslag ble vist først og så justert
        assert revs[0]["m"]["revised"] is True and revs[0]["m"]["final_ms"] >= revs[0]["m"]["e2e_ms"]
        assert any(e.get("upd") for e in starts)


async def test_candidate_is_assumed_when_not_calibrated():
    script = [
        ("1", "Hvorfor søkte du egentlig på denne stillingen hos oss?", 1200),
        ("2", "Fordi jeg vil ha et større ansvar enn jeg har i dag.", 800),
        ("1", "Og hva gjør du hvis du ikke får jobben?", 1200),
    ]
    session, events = await run(script)
    assumed = [e for e in of(events, "info") if e.get("assumed")]
    assert assumed and assumed[0]["assumed"] == "0:2"
    assert session.dialogue.role_of("0:2") == CANDIDATE
    assert len(of(events, "sg_lock")) == 2  # to spørsmål, to forslag – svaret ble ikke tatt for et spørsmål
    assert all("større ansvar" not in e["q"] for e in of(events, "sg_lock"))


async def test_manual_role_fix_rebuilds_the_card():
    script = [
        ("1", "Hva er din største svakhet som leder for en stor avdeling?", 1500),
        ("2", "Jeg kan være utålmodig og det har jeg jobbet mye med de siste årene fordi det går ut over teamet.", 1200),
    ]

    async def fix(session, events):
        # vent til «svaret» feilaktig er blitt en del av spørsmålet, og rett det
        while not session._stopped:
            await asyncio.sleep(0.02)
            st = session.dialogue.state()
            if "utålmodig" in st.question and "jobbet" in st.question:
                await session.handle_message({"t": "role", "sp": "0:2", "role": "candidate"})
                return

    script_no_endpoint_assume = script
    session, events = await run(script_no_endpoint_assume, during=fix, roles=[])
    session_roles = session.dialogue.role_of("0:2")
    assert session_roles == CANDIDATE
    last_lock = of(events, "sg_lock")[-1]
    assert "utålmodig" not in last_lock["q"] and last_lock["q"].endswith("avdeling?")


async def test_two_interviewers_and_follow_up_uses_what_candidate_said():
    llm = ScriptedLlm()
    script = [
        ("1", "Du har lite erfaring med store budsjetter.", 500),
        ("3", "Ja, og hvorfor skal vi da stole på at du klarer dette ansvaret?", 1200),
        ("2", "Jeg hadde ansvar for tolv millioner i forrige stilling og leverte i balanse.", 900),
        ("3", "Tolv millioner er lite her. Hva gjør du annerledes med to hundre?", 1200),
    ]
    session, events = await run(script, llm=llm, roles=["2"])
    assert len(session.metrics) == 2  # ett tall per spørsmål, selv om det første kom i to drag
    first = [e for e in of(events, "sg_lock") if e["block"] == 1][-1]
    assert "store budsjetter" in first["q"] and "stole på" in first["q"]  # begge intervjuerne i samme spørsmål
    final_prompt = [m for m in llm.calls if "to hundre?" in m[-1]["content"]][-1][-1]["content"]
    assert "Kandidat: Jeg hadde ansvar for tolv millioner" in final_prompt
    assert "Intervjuer A:" in final_prompt and "Intervjuer B" in final_prompt


# ------------------------------------------------- hele mikrofonløpet mot en etterlignet Soniox
import json
import socket

from websockets.asyncio.server import serve

from app.config import Settings


def _tok(text, start, end, speaker, final):
    return {"text": text, "start_ms": start, "end_ms": end, "is_final": final, "speaker": speaker}


def _schedule():
    """(lydtid i ms når svaret sendes, svar). Etterligner Soniox: ikke-endelige tokens først, så endelige."""
    out = []
    cal = ["Jeg", " er", " klar", " til", " å", " begynne"]
    t = 300
    for i in range(len(cal)):
        toks = [_tok(w, 300 + j * 150, 430 + j * 150, "1", False) for j, w in enumerate(cal[: i + 1])]
        out.append((t + i * 150 + 200, {"tokens": toks}))
    out.append((1500, {"tokens": [_tok(w, 300 + j * 150, 430 + j * 150, "1", True) for j, w in enumerate(cal)] + [{"text": "<end>", "is_final": True}]}))
    q = ["Hvorfor", " sluttet", " du", " i", " forrige", " jobb", "?"]
    for i in range(len(q)):
        toks = [_tok(w, 2000 + j * 250, 2200 + j * 250, "2", False) for j, w in enumerate(q[: i + 1])]
        out.append((2000 + i * 250 + 400, {"tokens": toks}))
    out.append((4300, {"tokens": [_tok(w, 2000 + j * 250, 2200 + j * 250, "2", True) for j, w in enumerate(q)] + [{"text": "<end>", "is_final": True}]}))
    a = ["Jeg", " ville", " ha", " større", " ansvar", " enn", " rollen", " kunne", " gi", " meg", " der"]
    for i in range(len(a)):
        toks = [_tok(w, 4800 + j * 200, 4950 + j * 200, "1", False) for j, w in enumerate(a[: i + 1])]
        out.append((4800 + i * 200 + 300, {"tokens": toks}))
    out.append((7600, {"tokens": [_tok(w, 4800 + j * 200, 4950 + j * 200, "1", True) for j, w in enumerate(a)] + [{"text": "<end>", "is_final": True}]}))
    return out


async def test_microphone_path_against_fake_soniox():
    schedule = _schedule()
    seen = {"config": None, "auth": None}

    async def handler(ws):
        seen["auth"] = ws.request.headers.get("Authorization")
        received = 0
        pending = list(schedule)
        first = True
        async for raw in ws:
            if first:
                seen["config"] = json.loads(raw)
                first = False
                continue
            if isinstance(raw, bytes):
                received += len(raw)
                audio_ms = received / 32  # 16 kHz, 16 bit → 32 byte per ms
                while pending and pending[0][0] <= audio_ms:
                    await ws.send(json.dumps(pending.pop(0)[1]))
            elif raw == "":
                await ws.send(json.dumps({"tokens": [], "finished": True}))
                return
            else:
                msg = json.loads(raw)
                if msg.get("type") == "ping":
                    await ws.send(json.dumps({"type": "pong", "id": msg.get("id")}))

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cfg = Settings()
    cfg.soniox_api_key = "sx-test"
    cfg.soniox_ws_url = f"ws://127.0.0.1:{port}/transcribe-websocket"

    store = MemoryStore()
    await store.set_settings({"scenario": "Intervju for lederstilling."})
    kb = KnowledgeBase(store, HashEmbedder(), "test")
    await kb.startup()
    await kb.ingest_text("Håndbok", "Samarbeidet med Helse Sør-Øst og DIPS er viktig. Vi bruker DIPS daglig sammen med Helse Sør-Øst. " * 2)
    events = []
    async with serve(handler, "127.0.0.1", port):
        session = LiveSession(events.append, kb=kb, llm=ScriptedLlm(), cfg=cfg, store=store)
        assert await session.start("mic")
        await session.handle_message({"t": "ping", "ts": 1, "rtt": 50})
        await session.handle_message({"t": "cal"})
        chunk = b"\x00" * 1280  # 40 ms
        for _ in range(200):  # 8 sekunder lyd i sanntid
            await session.handle_audio(chunk)
            await asyncio.sleep(0.04)
        await session.stop("")

    assert seen["auth"] == "Bearer sx-test"
    cfg_msg = seen["config"]
    assert cfg_msg["context"]["text"] == "Intervju for lederstilling."
    assert "DIPS" in cfg_msg["context"]["terms"]

    ready = of(events, "ready")[0]
    assert ready["mode"] == "mic" and ready["stt"] == "soniox" and ready["needs_cal"] is True
    cal = of(events, "cal")
    assert [c["status"] for c in cal] == ["listening", "ok"] and cal[-1]["sp"] == "0:1"
    assert session.dialogue.role_of("0:1") == CANDIDATE

    locks = of(events, "sg_lock")
    assert len(session.metrics) == 1
    m = locks[-1]["m"]
    assert locks[-1]["q"] == "Hvorfor sluttet du i forrige jobb?"
    assert 0 <= m["e2e_ms"] < 1500 and m["rtt_ms"] == 50 and m["stt_lag_ms"] > 100
    assert "answer" in [e["mode"] for e in of(events, "mode")]
    assert of(events, "follow")
    labels = {t["label"] for e in of(events, "tr") for t in e["turns"]}
    assert labels == {"Kandidat", "Intervjuer A"}
    summary = of(events, "summary")[0]
    assert summary["questions"] == 1 and summary["sim"] == {"stt": False, "llm": True}
