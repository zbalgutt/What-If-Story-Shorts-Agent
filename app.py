"""What-If Story Shorts: FastAPI app.

Step 1  POST /api/scenarios      fan-out generators + critic -> 3 scored scenarios, each with a signed approval token
Step 2  (human)                  the user reads the critic's scores and approves one scenario
Step 3  POST /api/script         needs approved=true + that scenario's token -> validated scene JSON + script token
        POST /api/script/edit    human edits (text, narration, image prompts, add/delete/reorder) -> re-validated, new script token
        POST /api/script/revise  human's free-text note -> script agent revises -> re-validated, new script token
Step 4  POST /api/render         needs the script token -> MP4 (base64) + per-scene image sources and thumbnails
        POST /api/docx           needs the script token -> Word document (script + publishing kit)
"""

import base64
import json
import logging
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ValidationError

import agents
import export_docx
import guardrails
import hitl
import images
import llm
import video
from schemas import Script, explain, fit_durations

VERSION = "1.7.0-image-sources"
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")
app = FastAPI(title="What-If Story Shorts")
ROOT = Path(__file__).parent


@app.get("/")
def index():
    # no-cache so a new deploy shows up right away instead of an old cached page
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/healthz")
def health():
    return {
        "ok": True,
        "version": VERSION,
        "model": "fake" if llm.fake_enabled() else llm.MODEL,
        "features": {
            "images": {"loaded": True, "providers": images.PROVIDERS, "imagen_model": images.IMAGEN_MODEL,
                       "pexels_key": bool(images.PEXELS_KEY)},
            "script_editing": True,
            "ai_revision": True,
            "docx_export": True,
            "modes": list(agents.MODES),
        },
    }


@app.get("/health/model")
def health_model():
    """One tiny completion, so model/auth problems can be diagnosed from a browser."""
    try:
        text = llm.complete([{"role": "user", "content": "Reply with the single word OK."}])
        return {"ok": True, "model": llm.MODEL, "location": llm.LOCATION, "reply": text[:50]}
    except Exception as e:
        log.exception("model health check failed")
        return {"ok": False, "model": llm.MODEL, "location": llm.LOCATION, "error": llm.describe_error(e, 1500)}


@app.get("/health/images")
def health_images(refresh: bool = False, test: bool = False):
    """Which Imagen model/region works for this project (and, with ?test=1, one real image)."""
    out = {"providers": images.PROVIDERS, "pexels_key": bool(images.PEXELS_KEY),
           "imagen": {"models_tried_in_order": images.IMAGEN_MODELS, "locations": images.IMAGEN_LOCATIONS,
                      **images.ai_status("imagen", force=refresh)},
           "gemini_image": {"models_tried_in_order": images.GEMINI_IMAGE_MODELS, "locations": images.GEMINI_IMAGE_LOCATIONS,
                            **images.ai_status("gemini", force=refresh)}}
    if test:
        r = images.scene_images([{"image_prompt": "a quiet mountain lake at sunrise", "image_query": "mountain lake sunrise",
                                  "on_screen_text": "test"}], "test")[0]
        out["test"] = {"source": r["source"], "credit": r["credit"], "tried": r["tried"]}
    return out


class ScenarioRequest(BaseModel):
    story: str
    premise: str = ""
    mode: str = "whatif"  # "whatif" or "explain" (Ask anything)


@app.post("/api/scenarios")
def scenarios(req: ScenarioRequest):
    problems = guardrails.check_input(req.story, req.premise)
    if problems:
        raise HTTPException(400, " ".join(problems))
    try:
        result = agents.generate_and_critique(req.story.strip(), req.premise.strip(), req.mode)
    except Exception as e:
        log.exception("scenario step failed")
        raise HTTPException(502, f"Scenario agents failed: {llm.describe_error(e, 800)}")
    for s in result["scenarios"]:
        s["approval_token"] = hitl.sign("scenario", {"story": result["story"], "scenario": _core(s)})
    return result


def _core(s: dict) -> dict:
    return {k: s.get(k) for k in ("id", "title", "what_if", "divergence_point", "summary", "consequences", "tone", "mode", "answer_type")}


def _require_approval(story: str, scenario: dict, token: str) -> dict:
    core = _core(scenario)
    try:
        hitl.verify("scenario", {"story": story, "scenario": core}, token)
    except hitl.ApprovalError as e:
        raise HTTPException(403, str(e))
    return core


def _issue(story: str, result: dict) -> dict:
    result["script_token"] = hitl.sign("script", {"story": story, "script": result["script"]})
    return result


class ScriptRequest(BaseModel):
    story: str
    scenario: dict
    approval_token: str
    approved: bool = False


@app.post("/api/script")
def script(req: ScriptRequest):
    if not req.approved:
        raise HTTPException(403, "Approve a scenario first. Scripts are only written for a scenario you picked.")
    core = _require_approval(req.story, req.scenario, req.approval_token)
    try:
        result = agents.write_script(req.story, core)
    except Exception as e:
        log.exception("script step failed")
        raise HTTPException(502, f"Script agent failed: {llm.describe_error(e, 800)}")
    return _issue(req.story, result)


class EditRequest(BaseModel):
    story: str
    scenario: dict
    approval_token: str
    script: dict
    fit: bool = True


def validate_script(script: dict, fit: bool = True) -> dict:
    """Schema + guardrails for a human-edited script. Raises HTTPException(400) with readable problems."""
    script = json.loads(json.dumps(script))
    script.pop("total_duration", None)
    for sc in script.get("scenes") or []:
        for k in ("on_screen_text", "narration", "image_prompt", "image_query"):
            if isinstance(sc.get(k), str):
                sc[k] = " ".join(sc[k].split())
    if fit:
        fit_durations(script)
    try:
        parsed = Script.model_validate(script)
    except ValidationError as e:
        raise HTTPException(400, {"problems": explain(e)})
    problems = guardrails.check_script(parsed.model_dump())
    if problems:
        raise HTTPException(400, {"problems": problems})
    out = parsed.model_dump()
    out["total_duration"] = parsed.total_duration
    return out


@app.post("/api/script/edit")
def script_edit(req: EditRequest):
    # Edits are only accepted inside an approved session (the scenario token proves the human approved it).
    _require_approval(req.story, req.scenario, req.approval_token)
    out = validate_script(req.script, req.fit)
    return _issue(req.story, {"script": out, "edited": True})


class ReviseRequest(EditRequest):
    suggestion: str


@app.post("/api/script/revise")
def script_revise(req: ReviseRequest):
    core = _require_approval(req.story, req.scenario, req.approval_token)
    note = (req.suggestion or "").strip()
    if not note:
        raise HTTPException(400, "Write what you want changed, for example: make the hook punchier.")
    problems = guardrails.check_input(req.story, note[:300])
    if len(note) > 300:
        problems.append("Keep the note under 300 characters.")
    if problems:
        raise HTTPException(400, " ".join(problems))
    try:
        result = agents.revise_script(req.story, core, req.script, note)
    except Exception as e:
        log.exception("revise failed")
        raise HTTPException(502, f"Revision failed: {llm.describe_error(e, 800)}")
    result["suggestion"] = note
    return _issue(req.story, result)


class RenderRequest(BaseModel):
    story: str
    script: dict
    script_token: str
    use_images: bool = False
    mode: str = "whatif"
    image_plan: str = "mix"  # "mix" = 2 AI + 2 stock + 1 gradient; "best" = AI first everywhere


def _require_script(story: str, script: dict, token: str) -> None:
    try:
        hitl.verify("script", {"story": story, "script": script}, token)
    except hitl.ApprovalError as e:
        raise HTTPException(403, str(e))


@app.post("/api/render")
def render(req: RenderRequest):
    _require_script(req.story, req.script, req.script_token)
    # Belt and braces: re-validate before spending CPU.
    try:
        Script.model_validate({k: v for k, v in req.script.items() if k != "total_duration"})
    except ValidationError as e:
        raise HTTPException(400, {"problems": explain(e)})
    problems = guardrails.check_script(req.script)
    if problems:
        raise HTTPException(400, {"problems": problems})
    try:
        info = video.render(req.script, req.story, use_images=req.use_images, mode=req.mode, image_plan=req.image_plan)
    except Exception as e:
        log.exception("render failed")
        raise HTTPException(500, f"Video render failed: {llm.describe_error(e, 500)}")
    data = Path(info["path"]).read_bytes()
    shutil.rmtree(os.path.dirname(info["path"]), ignore_errors=True)
    info.pop("path")
    info["video_b64"] = base64.b64encode(data).decode()
    info["bytes"] = len(data)
    return info


class DocxRequest(BaseModel):
    story: str
    scenario: dict
    script: dict
    script_token: str
    images: list[dict] = []
    thumbs: list[str] = []


@app.post("/api/docx")
def docx(req: DocxRequest):
    _require_script(req.story, req.script, req.script_token)
    data = export_docx.build(req.story, req.scenario, req.script, req.images, req.thumbs[:8])
    return Response(content=data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": 'attachment; filename="what-if-short.docx"'})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
