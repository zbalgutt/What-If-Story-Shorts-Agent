"""What-If Story Shorts: FastAPI app.

Step 1  POST /api/scenarios  fan-out generators + critic  -> 3 scored scenarios, each with a signed token
Step 2  (human)              the user reads the critic's scores and approves one scenario
Step 3  POST /api/script     needs approved=true + that scenario's token -> validated scene JSON + script token
Step 4  POST /api/render     needs the script token -> MP4 bytes returned in the response
"""

import json
import logging
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ValidationError

import agents
import guardrails
import hitl
import llm
import video
from schemas import Script

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")
app = FastAPI(title="What-If Story Shorts")
ROOT = Path(__file__).parent


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/healthz")
def health():
    return {"ok": True, "model": "fake" if llm.fake_enabled() else llm.MODEL}


@app.get("/health/model")
def health_model():
    """One tiny completion, so model/auth problems can be diagnosed from a browser."""
    try:
        text = llm.complete([{"role": "user", "content": "Reply with the single word OK."}])
        return {"ok": True, "model": llm.MODEL, "location": llm.LOCATION, "reply": text[:50]}
    except Exception as e:
        log.exception("model health check failed")
        return {"ok": False, "model": llm.MODEL, "location": llm.LOCATION, "error": llm.describe_error(e, 1500)}


class ScenarioRequest(BaseModel):
    story: str
    premise: str = ""


@app.post("/api/scenarios")
def scenarios(req: ScenarioRequest):
    problems = guardrails.check_input(req.story, req.premise)
    if problems:
        raise HTTPException(400, " ".join(problems))
    try:
        result = agents.generate_and_critique(req.story.strip(), req.premise.strip())
    except Exception as e:
        log.exception("scenario step failed")
        raise HTTPException(502, f"Scenario agents failed: {llm.describe_error(e, 800)}")
    for s in result["scenarios"]:
        s["approval_token"] = hitl.sign("scenario", {"story": result["story"], "scenario": _core(s)})
    return result


def _core(s: dict) -> dict:
    return {k: s.get(k) for k in ("id", "title", "what_if", "divergence_point", "summary", "consequences", "tone")}


class ScriptRequest(BaseModel):
    story: str
    scenario: dict
    approval_token: str
    approved: bool = False


@app.post("/api/script")
def script(req: ScriptRequest):
    if not req.approved:
        raise HTTPException(403, "Approve a scenario first. Scripts are only written for a scenario you picked.")
    core = _core(req.scenario)
    try:
        hitl.verify("scenario", {"story": req.story, "scenario": core}, req.approval_token)
    except hitl.ApprovalError as e:
        raise HTTPException(403, str(e))
    try:
        result = agents.write_script(req.story, core)
    except Exception as e:
        log.exception("script step failed")
        raise HTTPException(502, f"Script agent failed: {llm.describe_error(e, 800)}")
    result["script_token"] = hitl.sign("script", {"story": req.story, "script": result["script"]})
    return result


class RenderRequest(BaseModel):
    story: str
    script: dict
    script_token: str
    use_images: bool = False


@app.post("/api/render")
def render(req: RenderRequest):
    try:
        hitl.verify("script", {"story": req.story, "script": req.script}, req.script_token)
    except hitl.ApprovalError as e:
        raise HTTPException(403, str(e))
    # Belt and braces: re-validate before spending CPU.
    try:
        Script.model_validate(req.script)
    except ValidationError as e:
        raise HTTPException(400, f"Script failed validation: {e}")
    problems = guardrails.check_script(req.script)
    if problems:
        raise HTTPException(400, "; ".join(problems))
    try:
        info = video.render(req.script, req.story, use_images=req.use_images)
    except Exception as e:
        log.exception("render failed")
        raise HTTPException(500, f"Video render failed: {e}")
    data = Path(info["path"]).read_bytes()
    shutil.rmtree(os.path.dirname(info["path"]), ignore_errors=True)
    info.pop("path")
    return Response(content=data, media_type="video/mp4", headers={"X-Render-Info": json.dumps(info), "Access-Control-Expose-Headers": "X-Render-Info"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
