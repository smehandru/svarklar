"""Ende-til-ende mot selve appen: innlogging, fagbase, innstillinger og en demoøkt over WebSocket."""
import json

import pytest
from starlette.testclient import TestClient

from app.main import app

CODE = "test-kode-123"


@pytest.fixture(scope="module")
def client():
    with TestClient(app, base_url="http://testserver") as c:
        yield c


def test_everything_is_closed_without_login(client):
    assert client.get("/healthz").json() == {"ok": True}
    st = client.get("/api/status").json()
    assert st["authed"] is False and "llm" not in st and "kb" not in st
    assert client.get("/api/kb/docs").status_code == 401
    assert client.post("/api/kb/search", json={"q": "x"}).status_code == 401
    assert client.put("/api/settings", json={"scenario": "x"}).status_code == 401
    with pytest.raises(Exception):
        with client.websocket_connect("/ws"):
            pass


def test_login_wrong_then_right(client):
    assert client.post("/api/login", json={"code": "feil"}).status_code == 401
    res = client.post("/api/login", json={"code": CODE})
    assert res.status_code == 200
    cookie = res.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    st = client.get("/api/status").json()
    assert st["authed"] is True
    assert st["stt"]["configured"] is False and st["llm"]["configured"] is False
    assert "api" not in json.dumps(st).lower().replace("api.cerebras.ai", "")  # ingen nøkler i svaret


def test_cross_origin_post_is_refused(client):
    res = client.post("/api/kb/text", json={"title": "x", "text": "y" * 50}, headers={"Origin": "https://ond.example"})
    assert res.status_code == 403


def test_knowledge_base_roundtrip(client):
    text = (
        "Eskalering av avvik\n\nForsinkelser på mer enn to uker skal varsles styringsgruppen samme dag de oppdages, "
        "sammen med konsekvens og forslag til tiltak.\n\nLederprinsipper\n\nLedere med mer enn tjue ansatte skal lede "
        "gjennom mellomledere og følge opp på resultater."
    )
    res = client.post("/api/kb/upload", files=[("files", ("Lederhåndbok.txt", text.encode(), "text/plain"))]).json()
    assert res["results"][0]["ok"] and res["results"][0]["n_chunks"] == 2
    bad = client.post("/api/kb/upload", files=[("files", ("bilde.png", b"\x89PNG", "image/png"))]).json()
    assert bad["results"][0]["ok"] is False and "støttes ikke" in bad["results"][0]["error"]
    empty = client.post("/api/kb/text", json={"title": "Tom", "text": "kort"})
    assert empty.status_code == 400

    docs = client.get("/api/kb/docs").json()
    assert [d["title"] for d in docs["documents"] if d["status"] == "ready"] == ["Lederhåndbok"]
    assert docs["stats"]["chunks"] == 2

    hits = client.post("/api/kb/search", json={"q": "Hva gjør du når prosjektet blir forsinket?"}).json()
    assert "Forsinkelser" in hits["hits"][0]["text"]
    assert hits["timing"]["search_ms"] < 50

    doc_id = docs["documents"][0]["id"]
    assert client.delete(f"/api/kb/docs/{doc_id}").json() == {"ok": True}
    assert client.get("/api/kb/docs").json()["stats"]["chunks"] == 0


def test_settings_roundtrip(client):
    assert client.put("/api/settings", json={"scenario": "Intervju for overlegestilling.", "style": "kort", "lang": "nynorsk"}).json() == {"ok": True}
    got = client.get("/api/settings").json()
    assert got["scenario"] == "Intervju for overlegestilling." and got["style"] == "kort" and got["lang"] == "nynorsk"
    client.put("/api/settings", json={"style": "tull", "lang": "bokmål"})
    assert client.get("/api/settings").json()["style"] == "kort"


def test_diagnostics_report_missing_keys(client):
    assert "LLM_API_KEY" in client.post("/api/diag/llm").json()["error"]
    assert "SONIOX_API_KEY" in client.post("/api/diag/stt").json()["error"]


def test_mic_session_without_stt_key_gives_clear_error(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"t": "start", "mode": "mic"}))
        msg = ws.receive_json()
        assert msg["t"] == "err" and msg["fatal"] and "SONIOX_API_KEY" in msg["msg"]


def test_demo_session_over_websocket(client):
    client.post("/api/kb/text", json={"title": "Håndbok", "text": "Forsinkelser på mer enn to uker skal varsles styringsgruppen samme dag. " * 3})
    seen = {}
    texts = {}
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"t": "start", "mode": "demo", "speed": 8}))
        ws.send_text(json.dumps({"t": "ping", "ts": 1, "rtt": 40}))
        while True:
            msg = ws.receive_json()
            seen.setdefault(msg["t"], []).append(msg)
            if msg["t"] == "sg_delta":
                texts[msg["id"]] = texts.get(msg["id"], "") + msg["d"]
            if msg["t"] == "ended":
                break
    assert seen["ready"][0]["mode"] == "demo" and seen["ready"][0]["kb_chunks"] >= 1
    assert seen["pong"][0]["ts"] == 1
    # transkript med roller
    labels = {t["label"] for m in seen["tr"] for t in m["turns"]}
    assert {"Kandidat", "Intervjuer A", "Intervjuer B"} <= labels
    # forslag: fire spørsmål i manuset → fire låste forslag med måling
    assert len(seen["sg_lock"]) == 4
    for lock in seen["sg_lock"]:
        assert texts[lock["id"]].startswith("KJERNE:")
        assert set(lock["m"]) >= {"e2e_ms", "early", "stt_lag_ms", "ttft_ms", "retrieval_ms", "revised"}
    assert any(m["sources"] for m in seen["sg_start"])
    # oppfølging mens kandidaten svarer
    assert seen["follow"] and all("next" in f for f in seen["follow"])
    assert {m["mode"] for m in seen["mode"]} >= {"question", "answer"}
    summary = seen["summary"][0]
    assert summary["questions"] == 4 and summary["median_ms"] is not None
