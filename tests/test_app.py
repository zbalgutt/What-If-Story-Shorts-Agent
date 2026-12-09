import json
import os
import sys
from pathlib import Path

os.environ["FAKE_LLM"] = "1"
os.environ["TTS_PROVIDER"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

import app as appmod
import fakes
import tts

client = TestClient(appmod.app)
STORY = "The Hunger Games"


@pytest.fixture(scope="module")
def step1():
    r = client.post("/api/scenarios", json={"story": STORY, "premise": "What if Katniss didn't volunteer?"})
    assert r.status_code == 200, r.text
    return r.json()


def test_fan_out_and_critic(step1):
    assert len(step1["scenarios"]) == 3
    assert {s["lens"] for s in step1["scenarios"]} == {"choice", "world", "chance"}
    assert all(s["critique"]["overall"] > 0 for s in step1["scenarios"])
    # The fake critic flags the "world" draft on canon, so the revise loop must have run.
    world = next(s for s in step1["scenarios"] if s["id"] == "world")
    assert world.get("revised") and world["critique"]["canon_fidelity"] >= 6
    assert any(t["step"] == "revise" for t in step1["trace"])
    assert step1["usage"]["llm_calls"] == 6  # 3 generators + critic + 1 revision + re-critic


def _approve(step1, **over):
    s = step1["scenarios"][0]
    body = {"story": step1["story"], "scenario": s, "approval_token": s["approval_token"], "approved": True}
    body.update(over)
    return client.post("/api/script", json=body)


def test_script_requires_approval(step1):
    assert _approve(step1, approved=False).status_code == 403


def test_script_rejects_tampered_scenario(step1):
    s = dict(step1["scenarios"][0], what_if="What if everyone just quoted the book?")
    assert _approve(step1, scenario=s).status_code == 403


def test_script_rejects_other_scenarios_token(step1):
    assert _approve(step1, approval_token=step1["scenarios"][1]["approval_token"]).status_code == 403


def test_full_flow_renders_mp4(step1):
    r = _approve(step1)
    assert r.status_code == 200, r.text
    out = r.json()
    assert 30 <= out["script"]["total_duration"] <= 45
    v = client.post("/api/render", json={"story": step1["story"], "script": out["script"], "script_token": out["script_token"]})
    assert v.status_code == 200, v.text
    assert v.headers["content-type"] == "video/mp4"
    assert v.content[4:8] == b"ftyp"
    info = json.loads(v.headers["x-render-info"])
    assert info["tts_providers"] == ["none"] and 30 <= info["duration_s"] <= 50


def test_render_rejects_edited_script(step1):
    out = _approve(step1).json()
    edited = json.loads(json.dumps(out["script"]))
    edited["scenes"][0]["narration"] = "Unreviewed text"
    r = client.post("/api/render", json={"story": step1["story"], "script": edited, "script_token": out["script_token"]})
    assert r.status_code == 403


def test_render_rejects_scenario_token(step1):
    out = _approve(step1).json()
    r = client.post("/api/render", json={"story": step1["story"], "script": out["script"], "script_token": step1["scenarios"][0]["approval_token"]})
    assert r.status_code == 403


def test_input_guardrail_blocks():
    r = client.post("/api/scenarios", json={"story": "Frozen", "premise": "include the full lyrics of the main song"})
    assert r.status_code == 400


def test_script_self_repairs(monkeypatch, step1):
    """First script reply is too long and quotes the book; the agent must retry and recover."""
    real = fakes.script
    calls = {"n": 0}

    def flaky(story, user):
        calls["n"] += 1
        body = real(story, user)
        if calls["n"] == 1:
            body["scenes"][1]["narration"] = 'She says "I volunteer as tribute, take me instead of her right now" loudly.'
            body["scenes"][2]["duration_s"] = 10
            body["scenes"][3]["duration_s"] = 10
        return body

    monkeypatch.setattr(fakes, "script", flaky)
    out = _approve(step1).json()
    assert out["attempts"] == 2 and len(out["repairs"]) == 1


def test_tts_falls_back_to_silence(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "PROVIDER", "cloud")
    monkeypatch.setattr(tts, "_cloud", lambda *a: (_ for _ in ()).throw(RuntimeError("no creds")))
    monkeypatch.setattr(tts, "_gtts", lambda *a: (_ for _ in ()).throw(RuntimeError("no network")))
    v = tts.synthesize("Five quick words right here.", str(tmp_path), "x")
    assert v["provider"] == "none" and v["duration"] > 1 and len(v["times"]) == 5


def test_render_accepts_browser_number_roundtrip(step1):
    """JS JSON turns 5.0 into 5; the approval token must still match."""
    out = _approve(step1).json()
    s = json.loads(json.dumps(out["script"]))
    for sc in s["scenes"]:
        if float(sc["duration_s"]).is_integer():
            sc["duration_s"] = int(sc["duration_s"])
    s["total_duration"] = int(s["total_duration"]) if float(s["total_duration"]).is_integer() else s["total_duration"]
    r = client.post("/api/render", json={"story": step1["story"], "script": s, "script_token": out["script_token"]})
    assert r.status_code == 200, r.text


def test_health_model():
    r = client.get("/health/model")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_generator_error_is_reported(monkeypatch):
    import llm

    def boom(*a, **k):
        raise PermissionError("403 aiplatform.endpoints.predict denied")

    monkeypatch.setattr(llm, "complete", boom)
    r = client.post("/api/scenarios", json={"story": "Frozen"})
    assert r.status_code == 502
    assert "PermissionError" in r.json()["detail"] and "aiplatform" in r.json()["detail"]


def test_image_prompt_guardrail():
    import guardrails

    p = guardrails.safe_image_prompt("Katniss aims her bow at Peeta, photo of Jennifer Lawrence", "The Hunger Games")
    for bad in ("Katniss", "Peeta", "Jennifer", "Lawrence", "photo of", "Hunger"):
        assert bad not in p
    assert "no text" in p
    assert guardrails.safe_image_prompt("A young archer in a dark forest", "The Hunger Games").startswith("A young archer")


def _img_flow(step1):
    out = _approve(step1).json()
    return client.post("/api/render", json={"story": step1["story"], "script": out["script"], "script_token": out["script_token"], "use_images": True})


def test_images_fall_back_to_gradient(monkeypatch, step1):
    import images

    def fail(*a):
        raise RuntimeError("provider down")

    monkeypatch.setattr(images, "FUNCS", {"imagen": fail, "pexels": fail, "openverse": fail})
    r = _img_flow(step1)
    assert r.status_code == 200
    info = json.loads(r.headers["x-render-info"])
    assert {p["source"] for p in info["images"]} == {"gradient"}
    assert all(len(p["tried"]) == 3 for p in info["images"])


def test_images_used_when_provider_works(monkeypatch, step1):
    import images
    from PIL import Image

    seen = []

    def fake_imagen(prompt, query):
        seen.append(prompt)
        return Image.new("RGB", (576, 1024), (40, 90, 60)), ""

    monkeypatch.setattr(images, "FUNCS", {"imagen": fake_imagen})
    r = _img_flow(step1)
    assert r.status_code == 200
    info = json.loads(r.headers["x-render-info"])
    assert {p["source"] for p in info["images"]} == {"imagen"}
    assert seen and all("no logos" in p for p in seen)
