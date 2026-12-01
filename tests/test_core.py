import os

os.environ.setdefault("EMBED_BACKEND", "hash")
os.environ.setdefault("ACCESS_CODE", "test-kode-123")

import numpy as np

from app import auth
from app.engine.dialogue import CANDIDATE, Dialogue
from app.engine.session import covers, has_cue, similar
from app.kb.chunk import chunk_text
from app.kb.embed import HashEmbedder
from app.kb.index import ChunkRec, HybridIndex, tokenize
from app.kb.parse import extract_text, normalize
from app.llm import prompts
from app.stt.base import Token


def W(text):
    from app.engine.dialogue import words
    return words(text)


def toks(speaker, text, final=True, t0=0):
    out = []
    for i, w in enumerate(text.split()):
        out.append(Token(" " + w, t0 + i * 300, t0 + i * 300 + 250, final, speaker))
    return out


# ----------------------------------------------------------------- covers
def test_covers_identical_and_short_tail():
    a = W("hvorfor skal vi tro at du klarer")
    assert covers(a, a)
    assert covers(a, W("hvorfor skal vi tro at du klarer det spranget"))


def test_covers_rejects_long_tail_and_pivot():
    base = W("du har ledet et team på seks personer")
    assert not covers(base, W("du har ledet et team på seks personer men hvorfor sluttet du"))
    # ett nytt ord, men det snur meningen
    assert not covers(W("var det riktig å eskalere saken til ledelsen"), W("var det riktig å eskalere saken til ledelsen eller"))
    assert not covers(W("fortell om prosjektet"), W("fortell om prosjektet og hva som gikk galt underveis der"))


def test_covers_tolerates_stt_revision():
    early = W("hva gjorde du konkret feil dær")
    final = W("hva gjorde du konkret feil der")
    assert covers(early, final)


def test_has_cue():
    assert has_cue("Du nevnte prosjektet. Hvorfor sluttet du")
    assert has_cue("Kan du utdype det")
    assert has_cue("La oss gå videre. Og har dere vurdert")
    assert not has_cue("Velkommen skal du ha")
    assert not has_cue("Vi er tre stykker i panelet i dag")


def test_similar():
    assert similar("Feilen min var at jeg eskalerte for sent.", "Jeg eskalerte for sent, og det var feilen min.", 0.45)
    assert not similar("Jeg bygde et lag av mellomledere.", "Feilen min var at jeg eskalerte for sent.", 0.45)


# --------------------------------------------------------------- dialogue
def test_dialogue_question_then_answer():
    d = Dialogue()
    d.add_final(toks("1", "Hvorfor sluttet du i forrige jobb?"))
    st = d.state()
    assert st.mode == "question" and st.question.endswith("jobb?")
    d.set_role(d._key("2"), CANDIDATE, exclusive=True)
    d.close_open()
    d.add_final(toks("2", "Jeg ville ha større ansvar enn rollen ga", t0=3000))
    st = d.state()
    assert st.mode == "answer"
    assert "større ansvar" in st.answer
    assert st.question.startswith("Hvorfor sluttet")
    assert d.label_of(d._key("2")) == "Kandidat"
    assert d.label_of(d._key("1")) == "Intervjuer A"


def test_backchannel_does_not_flip_mode():
    d = Dialogue()
    d.set_role(d._key("9"), CANDIDATE, exclusive=True)
    d.add_final(toks("1", "Fortell om en gang du tok feil i en viktig beslutning"))
    d.add_final(toks("9", "Ja", t0=4000))  # kandidaten nikker
    d.add_final(toks("1", "og hva du lærte av det", t0=4500))
    st = d.state()
    assert st.mode == "question"
    assert "tok feil" in st.question and "lærte" in st.question


def test_tail_extends_open_turn_and_new_speaker_tail():
    d = Dialogue()
    d.add_final(toks("1", "Hvorfor skal vi"))
    d.set_tail(toks("1", "tro at du", final=False, t0=900))
    st = d.state()
    assert st.question == "Hvorfor skal vi tro at du"
    assert st.question_live
    d.close_open()
    d.set_tail(toks("2", "Det er et godt spørsmål", final=False, t0=3000))
    segs = d.segments()
    assert [s.speaker for s in segs] == ["0:1", "0:2"]


def test_multiple_interviewers_form_one_block_and_history():
    d = Dialogue()
    d.set_role(d._key("3"), CANDIDATE, exclusive=True)
    d.add_final(toks("1", "Velkommen hit til oss i dag"))
    d.add_final(toks("3", "Tusen takk for invitasjonen", t0=2000))
    d.add_final(toks("1", "Du har lite erfaring med budsjett", t0=4000))
    d.add_final(toks("2", "og hvorfor skal vi stole på deg da?", t0=6000))
    st = d.state()
    assert st.mode == "question"
    assert st.question.startswith("Du har lite") and st.question.endswith("da?")
    assert len(st.asker_ids) == 2
    assert "Kandidat: Tusen takk" in st.history and "Intervjuer A: Velkommen" in st.history
    assert d.label_of(d._key("2")) == "Intervjuer B"


def test_reset_speakers_keeps_old_roles_and_separates_ids():
    d = Dialogue()
    d.set_role(d._key("2"), CANDIDATE, exclusive=True)
    d.add_final(toks("2", "Jeg har ledet team i åtte år"))
    assert d.has_candidate()
    d.reset_speakers()
    assert not d.has_candidate()  # ny strøm: kandidaten må pekes ut på nytt
    d.add_final(toks("2", "Hva er din største svakhet da?"))
    st = d.state()
    assert st.mode == "question"


def test_two_ids_can_both_be_candidate():
    d = Dialogue()
    d.set_role(d._key("2"), CANDIDATE, exclusive=True)
    d.set_role(d._key("4"), CANDIDATE)
    d.add_final(toks("1", "Hva gjorde du konkret feil der?"))
    d.add_final(toks("2", "Jeg ventet for lenge", t0=3000))
    d.add_final(toks("4", "med å si ifra til styringsgruppen", t0=5000))
    st = d.state()
    assert st.mode == "answer" and "styringsgruppen" in st.answer and "ventet" in st.answer


# -------------------------------------------------------------------- kb
SAMPLE = """Eskalering av avvik

Forsinkelser på mer enn to uker skal varsles styringsgruppen samme dag de oppdages, sammen med konsekvens og forslag til tiltak. Prosjektleder eier avviksmeldingen.

Lederprinsipper

Ledere med mer enn tjue ansatte skal lede gjennom mellomledere og følge opp på resultater, ikke detaljer.
"""


def test_chunk_text_keeps_headings():
    chunks = chunk_text(SAMPLE)
    assert len(chunks) == 2
    assert chunks[0].heading == "Eskalering av avvik"
    assert chunks[0].stored_text().startswith("Eskalering av avvik\nForsinkelser")


def test_chunk_text_splits_long_text():
    long = " ".join(f"Dette er setning nummer {i} i et langt dokument om prosjektstyring." for i in range(120))
    chunks = chunk_text(long)
    assert len(chunks) > 5
    assert all(len(c.text) < 1500 for c in chunks)


def test_tokenize_stems_norwegian():
    assert tokenize("Forsinkelsene i prosjektene") == tokenize("forsinkelse prosjekt")
    assert "og" not in tokenize("ledere og ansatte")


def test_index_bm25_and_hybrid():
    emb = HashEmbedder()
    chunks = chunk_text(SAMPLE)
    vecs = emb.embed_passages([c.stored_text() for c in chunks])
    recs = [ChunkRec(i + 1, 1, "Håndbok", c.stored_text(), vecs[i]) for i, c in enumerate(chunks)]
    index = HybridIndex()
    index.rebuild(recs)
    q = "Hva gjør du når prosjektet blir forsinket?"
    lexical = index.search(q, None, k=2)
    assert lexical and "Forsinkelser" in lexical[0].chunk.text
    hybrid = index.search(q, emb.embed_queries([q])[0], k=2)
    assert "Forsinkelser" in hybrid[0].chunk.text and hybrid[0].dense is not None
    assert index.search("helt urelatert kvantefysikk", None, k=2) == []


def test_index_empty_and_dim_mismatch():
    index = HybridIndex()
    assert index.search("noe", None) == []
    index.rebuild([ChunkRec(1, 1, "T", "Budsjettansvar og økonomistyring i kommunen", np.ones(8, dtype=np.float32))])
    hits = index.search("budsjettansvar", np.ones(384, dtype=np.float32), k=3)
    assert len(hits) == 1 and hits[0].dense is None


def test_key_terms_pick_names_and_acronyms():
    recs = [
        ChunkRec(i, 1, "T", "Samarbeidet med Helse Sør-Øst og DIPS er viktig. Vi bruker DIPS daglig sammen med Helse Sør-Øst.")
        for i in range(1, 3)
    ]
    index = HybridIndex()
    index.rebuild(recs)
    terms = index.key_terms()
    assert "DIPS" in terms
    assert any(t.startswith("Helse") for t in terms)


def test_extract_text_txt_and_html():
    assert extract_text("a.txt", "Hei på deg\r\n\r\n\r\nNy linje".encode()) == "Hei på deg\n\nNy linje"
    html = b"<html><head><style>x{}</style></head><body><h1>Tittel</h1><p>Avsnitt \xc3\xa9n.</p><script>1</script></body></html>"
    out = extract_text("a.html", html)
    assert "Tittel" in out and "Avsnitt én." in out and "x{}" not in out
    assert normalize("a  b\n\n\n\nc") == "a b\n\nc"


def test_extract_docx_roundtrip(tmp_path):
    from docx import Document

    doc = Document()
    doc.add_paragraph("Strategi 2027")
    doc.add_paragraph("Vi skal doble kapasiteten innen to år.")
    path = tmp_path / "s.docx"
    doc.save(path)
    text = extract_text("s.docx", path.read_bytes())
    assert "doble kapasiteten" in text


# --------------------------------------------------------------- prompts
def test_parse_suggestion_and_pass():
    text = "KJERNE: Jeg eier feilen.\n• Varslet for sent [1]\n- Lærte å eskalere tidlig [GK]\nUNNGÅ: Å skylde på andre"
    sug = prompts.parse_suggestion(text)
    assert sug.kjerne == "Jeg eier feilen."
    assert sug.punkter == ["Varslet for sent [1]", "Lærte å eskalere tidlig [GK]"]
    assert sug.unngaa == "Å skylde på andre"
    assert prompts.is_pass("PASS") and prompts.is_pass(" pass.") and not prompts.is_pass("KJERNE: Passe på")


def test_parse_follow():
    out = prompts.parse_follow('Her: {"dekket":[0,"2"],"neste":"Gi et eksempel.","obs":"","ferdig":false} takk')
    assert out == {"covered": [0, 2], "next": "Gi et eksempel.", "obs": "", "done": False}
    assert prompts.parse_follow("ingen json") is None


def test_suggestion_messages_contain_kb_and_rules():
    class H:
        def __init__(self, title, text):
            self.chunk = type("C", (), {"title": title, "text": text, "doc_id": 7})()

    msgs, sources = prompts.suggestion_messages(
        scenario="", style="kort", lang="nynorsk", hits=[H("Håndbok", "Varsle samme dag.")],
        history="Intervjuer A: Hei", question="Hva gjør du ved forsinkelser?", speaker="Intervjuer B", speculative=True,
    )
    assert sources == [{"n": 1, "title": "Håndbok", "doc_id": 7}]
    assert "[1] Håndbok: Varsle samme dag." in msgs[1]["content"]
    assert "nynorsk" in msgs[0]["content"] and "[GK]" in msgs[0]["content"]
    assert "fortsatt i gang" in msgs[1]["content"]


# ------------------------------------------------------------------ auth
def test_auth_token_roundtrip_and_tamper():
    token = auth.make_token()
    assert auth.verify_token(token)
    assert not auth.verify_token(token[:-2] + "xx")
    assert not auth.verify_token("")
    assert auth.check_code("test-kode-123") and not auth.check_code("feil")


def test_login_limiter():
    lim = auth.LoginLimiter(max_attempts=3, window_s=60)
    for _ in range(3):
        assert not lim.blocked("ip")
        lim.fail("ip")
    assert lim.blocked("ip")
    lim.ok("ip")
    assert not lim.blocked("ip")
