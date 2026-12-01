"""Tester STT- og LLM-adapterne mot lokale etterligninger av de dokumenterte protokollene."""
import asyncio
import json
import os
import socket

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route
from websockets.asyncio.server import serve

from app.config import Settings
from app.llm.client import LlmClient, LlmError, explain
from app.stt import soniox
from app.stt.base import SttEvent
from app.stt.soniox import SonioxStream


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------------ Soniox
class FakeSoniox:
    def __init__(self):
        self.configs = []
        self.audio_bytes = 0
        self.pings = 0
        self.connections = 0
        self.drop_after = None  # bryt forbindelsen etter så mange byte (kun første gang)
        self.ended = False

    async def handler(self, ws):
        self.connections += 1
        if ws.request.headers.get("Authorization") != "Bearer sx-test":
            await ws.send(json.dumps({"tokens": [], "error_code": 401, "error_type": "unauthenticated", "error_message": "bad key"}))
            await ws.close()
            return
        first = True
        sent = 0
        async for raw in ws:
            if first:
                first = False
                self.configs.append(json.loads(raw))
                continue
            if isinstance(raw, bytes):
                self.audio_bytes += len(raw)
                sent += len(raw)
                if self.drop_after and self.connections == 1 and sent >= self.drop_after:
                    await ws.close(code=1011)
                    return
                if sent == 3200:
                    await ws.send(json.dumps({"tokens": [
                        {"text": "Hvorfor", "start_ms": 0, "end_ms": 300, "confidence": 0.9, "is_final": False, "speaker": "1", "language": "no"},
                    ], "final_audio_proc_ms": 0, "total_audio_proc_ms": 300}))
                if sent == 6400:
                    await ws.send(json.dumps({"tokens": [
                        {"text": "Hvorfor", "start_ms": 0, "end_ms": 300, "is_final": True, "speaker": "1"},
                        {"text": " ", "is_final": True, "speaker": "1"},
                        {"text": "det", "start_ms": 320, "end_ms": 480, "is_final": True, "speaker": "1"},
                        {"text": "?", "start_ms": 480, "end_ms": 500, "is_final": True, "speaker": "1"},
                        {"text": "<end>", "is_final": True},
                        {"text": " Fordi", "start_ms": 900, "end_ms": 1100, "is_final": False, "speaker": "2"},
                    ], "final_audio_proc_ms": 500, "total_audio_proc_ms": 1100}))
                continue
            if raw == "":
                self.ended = True
                await ws.send(json.dumps({"tokens": [], "final_audio_proc_ms": 1, "total_audio_proc_ms": 1, "finished": True}))
                await ws.close()
                return
            msg = json.loads(raw)
            if msg.get("type") == "ping":
                self.pings += 1
                await ws.send(json.dumps({"type": "pong", "id": msg.get("id")}))


def soniox_cfg(port, key="sx-test"):
    cfg = Settings()
    cfg.soniox_api_key = key
    cfg.soniox_ws_url = f"ws://127.0.0.1:{port}/transcribe-websocket"
    return cfg


async def test_soniox_stream_protocol():
    fake = FakeSoniox()
    port = free_port()
    async with serve(fake.handler, "127.0.0.1", port):
        events: list[SttEvent] = []

        async def on_event(ev):
            events.append(ev)

        stream = SonioxStream(soniox_cfg(port), {"terms": ["DIPS"]}, on_event)
        await stream.start()
        for _ in range(2):
            await stream.send_audio(b"\x00" * 3200)
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.1)
        await stream.close()
        await asyncio.sleep(0.1)

    cfg_msg = fake.configs[0]
    assert cfg_msg["model"] == "stt-rt-v6"
    assert cfg_msg["audio_format"] == "pcm_s16le" and cfg_msg["sample_rate"] == 16000 and cfg_msg["num_channels"] == 1
    assert cfg_msg["enable_speaker_diarization"] is True and cfg_msg["enable_endpoint_detection"] is True
    assert cfg_msg["language_hints"] == ["no"] and cfg_msg["language_hints_strict"] is True
    assert cfg_msg["endpoint_latency_adjustment_level"] == 2 and cfg_msg["max_endpoint_delay_ms"] == 1500
    assert cfg_msg["context"] == {"terms": ["DIPS"]}
    assert "api_key" not in cfg_msg  # nøkkelen går i headeren, ikke i meldingen
    assert fake.audio_bytes == 6400 and fake.ended

    token_events = [e for e in events if e.kind == "tokens"]
    assert token_events[0].nonfinal[0].text == "Hvorfor" and not token_events[0].final
    second = token_events[1]
    assert "".join(t.text for t in second.final) == "Hvorfor det?"
    assert second.endpoint is True
    assert all(t.text != "<end>" for t in second.final)
    assert second.final[0].speaker == "1" and second.nonfinal[0].speaker == "2"
    assert stream.wall_of(0) is not None


async def test_soniox_bad_key_is_reported_clearly():
    fake = FakeSoniox()
    port = free_port()
    async with serve(fake.handler, "127.0.0.1", port):
        result = await soniox.probe(soniox_cfg(port, key="feil"))
    assert result["ok"] is False and "API-nøkkelen" in result["error"]


async def test_soniox_probe_ok():
    fake = FakeSoniox()
    port = free_port()
    async with serve(fake.handler, "127.0.0.1", port):
        result = await soniox.probe(soniox_cfg(port))
    assert result["ok"] is True and result["connect_ms"] >= 0


async def test_soniox_reconnects_and_signals_reset():
    fake = FakeSoniox()
    fake.drop_after = 3200
    port = free_port()
    async with serve(fake.handler, "127.0.0.1", port):
        events: list[SttEvent] = []

        async def on_event(ev):
            events.append(ev)

        stream = SonioxStream(soniox_cfg(port), None, on_event)
        await stream.start()
        await stream.send_audio(b"\x00" * 3200)
        for _ in range(40):
            await asyncio.sleep(0.05)
            if any(e.kind == "reset" for e in events):
                break
        assert any(e.kind == "reset" for e in events)
        assert fake.connections == 2 and len(fake.configs) == 2
        await stream.send_audio(b"\x00" * 3200)
        await asyncio.sleep(0.1)
        await stream.close()


async def test_soniox_unreachable_host():
    result = await soniox.probe(soniox_cfg(free_port()))
    assert result["ok"] is False and "kontakt" in result["error"]


# --------------------------------------------------------------------- LLM
class FakeLlm:
    def __init__(self):
        self.bodies = []
        self.reject_new_tokens_param = False
        self.reject_reasoning_none = False

    async def models(self, request):
        return JSONResponse({"data": [{"id": "test-model"}]})

    async def chat(self, request):
        if request.headers.get("authorization") != "Bearer llm-test":
            return JSONResponse({"error": {"message": "Invalid API key"}}, status_code=401)
        body = await request.json()
        self.bodies.append(body)
        if self.reject_new_tokens_param and "max_completion_tokens" in body:
            return JSONResponse({"error": {"message": "Unsupported parameter: 'max_completion_tokens'"}}, status_code=400)
        if self.reject_reasoning_none and body.get("reasoning_effort") == "none":
            return JSONResponse({"error": {"message": "reasoning_effort must be one of low, medium, high"}}, status_code=400)

        async def gen():
            def chunk(delta):
                return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}) + "\n\n"

            yield chunk({"role": "assistant"})
            yield chunk({"reasoning": "tenker..."})
            yield chunk({"reasoning_content": "mer tenking"})
            await asyncio.sleep(0.05)
            for piece in ["KJERNE: ", "Jeg eier ", "feilen.\n", "• Punkt [1]"]:
                yield chunk({"content": piece})
            yield "data: " + json.dumps({"choices": [], "usage": {"total_tokens": 9}}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")


@pytest.fixture
async def llm_server():
    fake = FakeLlm()
    app = Starlette(routes=[Route("/v1/models", fake.models), Route("/v1/chat/completions", fake.chat, methods=["POST"])])
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    task = asyncio.create_task(server.serve())
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.02)
    yield fake, port
    server.should_exit = True
    await task


def llm_cfg(port, key="llm-test"):
    cfg = Settings()
    cfg.llm_api_key = key
    cfg.llm_base_url = f"http://127.0.0.1:{port}/v1"
    cfg.llm_model = "test-model"
    cfg.llm_reasoning_effort = "none"
    return cfg


MSG = [{"role": "user", "content": "hei"}]


async def test_llm_stream_ignores_reasoning_tokens(llm_server):
    fake, port = llm_server
    client = LlmClient(llm_cfg(port))
    text = await client.complete(MSG)
    assert text == "KJERNE: Jeg eier feilen.\n• Punkt [1]"
    body = fake.bodies[0]
    assert body["stream"] is True and body["model"] == "test-model"
    assert body["reasoning_effort"] == "none" and body["max_completion_tokens"] == 160
    assert client.last_ttft_ms is not None and client.last_ttft_ms >= 40  # etter resonneringsbitene
    await client.aclose()


async def test_llm_adapts_parameter_names_once(llm_server):
    fake, port = llm_server
    fake.reject_new_tokens_param = True
    fake.reject_reasoning_none = True
    client = LlmClient(llm_cfg(port))
    assert (await client.complete(MSG)).startswith("KJERNE")
    assert "max_tokens" in fake.bodies[-1] and fake.bodies[-1]["reasoning_effort"] == "low"
    n = len(fake.bodies)
    await client.complete(MSG)
    assert len(fake.bodies) == n + 1  # husker hva som virket, ingen nye feilrunder
    assert client.reasoning_effort == "low"
    await client.aclose()


async def test_llm_bad_key_explained(llm_server):
    _fake, port = llm_server
    client = LlmClient(llm_cfg(port, key="feil"))
    with pytest.raises(LlmError) as err:
        await client.complete(MSG)
    assert err.value.status == 401 and "API-nøkkelen" in explain(err.value)
    await client.aclose()


async def test_llm_benchmark_and_cancel(llm_server):
    fake, port = llm_server
    client = LlmClient(llm_cfg(port))
    result = await client.benchmark(MSG, runs=3)
    assert result["ok"] and result["runs"] == 3 and result["ttft_ms"]["median"] >= 40
    # avbrutt strøm skal ikke henge eller lekke
    agen = client.stream(MSG)
    first = await agen.__anext__()
    assert first == "KJERNE: "
    await agen.aclose()
    assert await client.complete(MSG)
    await client.aclose()


async def test_llm_extra_body_and_no_temperature(llm_server):
    fake, port = llm_server
    cfg = llm_cfg(port)
    cfg.llm_temperature = "none"
    cfg.llm_extra_body = {"service_tier": "priority"}
    cfg.llm_reasoning_effort = ""
    client = LlmClient(cfg)
    await client.complete(MSG)
    body = fake.bodies[-1]
    assert "temperature" not in body and "reasoning_effort" not in body and body["service_tier"] == "priority"
    await client.aclose()


async def test_llm_hides_inline_think_block(llm_server):
    fake, port = llm_server

    async def chat(request):
        async def gen():
            def chunk(text):
                return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"

            for piece in ["<th", "ink>\nla meg tenke", " litt til</thi", "nk>\n\nKJERNE: ", "Svar.\n• Punkt"]:
                yield chunk(piece)
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    app = Starlette(routes=[Route("/v1/chat/completions", chat, methods=["POST"])])
    port2 = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port2, log_level="error"))
    task = asyncio.create_task(server.serve())
    for _ in range(100):
        if server.started:
            break
        await asyncio.sleep(0.02)
    client = LlmClient(llm_cfg(port2))
    assert await client.complete(MSG) == "KJERNE: Svar.\n• Punkt"
    await client.aclose()
    # vanlig tekst som tilfeldigvis begynner med «<» skal ikke forsvinne
    client = LlmClient(llm_cfg(port))
    assert (await client.complete(MSG)).startswith("KJERNE")
    await client.aclose()
    server.should_exit = True
    await task
