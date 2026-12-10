"""Structured output contracts. Every model reply is parsed into one of these or rejected."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Mood = Literal["tense", "hopeful", "dark", "epic", "bittersweet", "mysterious"]

MIN_TOTAL_S = 30
MAX_TOTAL_S = 45


class Scenario(BaseModel):
    id: str = ""
    lens: str = ""
    title: str = Field(min_length=3, max_length=80)
    what_if: str = Field(min_length=10, max_length=200, description="One-line 'What if ...?' question")
    divergence_point: str = Field(min_length=5, max_length=300)
    summary: str = Field(min_length=20, max_length=700)
    consequences: list[str] = Field(min_length=2, max_length=4)
    tone: Mood
    # Explainer mode only: is the answer established canon, imagined from canon rules, or both?
    answer_type: Literal["canon", "speculative", "mixed"] = "canon"


class Critique(BaseModel):
    scenario_id: str
    canon_fidelity: int = Field(ge=1, le=10, description="Facts before the divergence match the source")
    plausibility: int = Field(ge=1, le=10)
    originality: int = Field(ge=1, le=10)
    hook: int = Field(ge=1, le=10, description="Would a viewer stop scrolling?")
    canon_issues: list[str] = Field(default_factory=list, max_length=5)
    verdict: str = Field(max_length=300)

    @property
    def overall(self) -> float:
        return round(0.35 * self.canon_fidelity + 0.25 * self.plausibility + 0.2 * self.originality + 0.2 * self.hook, 2)


class CriticReport(BaseModel):
    critiques: list[Critique] = Field(min_length=1)
    recommended_id: str


class Scene(BaseModel):
    on_screen_text: str = Field(min_length=1, max_length=70)
    narration: str = Field(min_length=3, max_length=320)
    duration_s: float = Field(ge=2.5, le=10)
    mood: Mood
    # Optional: generic visual description for the image tool, and 2-4 stock-photo keywords.
    image_prompt: str = Field(default="", max_length=300)
    image_query: str = Field(default="", max_length=60)

    @field_validator("on_screen_text")
    @classmethod
    def short_text(cls, v: str) -> str:
        if len(v.split()) > 9:
            raise ValueError("on_screen_text must be 9 words or fewer")
        return v


class Script(BaseModel):
    title: str = Field(min_length=3, max_length=80)
    scenes: list[Scene] = Field(min_length=5, max_length=8)
    # Publishing kit, written with the script (optional so hand-edited scripts still validate).
    youtube_title: str = Field(default="", max_length=100)
    youtube_description: str = Field(default="", max_length=1000)
    hashtags: list[str] = Field(default_factory=list, max_length=12)

    @property
    def total_duration(self) -> float:
        return round(sum(s.duration_s for s in self.scenes), 1)

    @model_validator(mode="after")
    def length_in_range(self):
        t = self.total_duration
        if not (MIN_TOTAL_S <= t <= MAX_TOTAL_S):
            raise ValueError(f"scene durations add up to {t}s; they must total {MIN_TOTAL_S}-{MAX_TOTAL_S}s")
        return self


def fit_durations(script: dict, target: float = 38.0) -> dict:
    """Rescale scene durations so a hand-edited script lands inside 30-45s (each scene 3-10s)."""
    scenes = script.get("scenes") or []
    total = sum(float(s.get("duration_s") or 0) for s in scenes)
    if not scenes or MIN_TOTAL_S <= total <= MAX_TOTAL_S:
        return script
    goal = min(max(target, len(scenes) * 3.0), MAX_TOTAL_S)
    factor = goal / total if total else 1
    for s in scenes:
        words = len(str(s.get("narration", "")).split())
        d = max(float(s.get("duration_s") or 4) * factor, words / 3.0, 3.0)
        s["duration_s"] = round(min(d, 10.0), 1)
    return script


def explain(e: Exception) -> list[str]:
    """Turn a pydantic error into short, human sentences ("Scene 2 narration: ...")."""
    from pydantic import ValidationError

    if not isinstance(e, ValidationError):
        return [str(e)]
    out = []
    for err in e.errors():
        loc = list(err.get("loc", []))
        where = ""
        if len(loc) >= 2 and loc[0] == "scenes" and isinstance(loc[1], int):
            where = f"Scene {loc[1] + 1}" + (f" {loc[2].replace('_', ' ')}" if len(loc) > 2 else "")
        elif loc:
            where = str(loc[0]).replace("_", " ")
        msg = err.get("msg", "").replace("Value error, ", "")
        out.append(f"{where}: {msg}" if where else msg)
    return out
