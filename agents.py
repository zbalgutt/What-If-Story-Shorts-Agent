"""The agents.

1. Scenario generators (parallel fan-out): three generators run at the same time, each with a
   different "lens", so the user gets genuinely different what-ifs.
2. Critic (generator/critic): scores every scenario for canon fidelity, plausibility,
   originality and hook. Any scenario that scores low on canon goes back to its generator once
   with the critic's notes, and the revision is re-scored.
3. (Human-in-the-loop happens in app.py: nothing below runs until the user approves a scenario.)
4. Script agent (structured output): turns the approved scenario into 5-8 timed scenes, validated
   by schemas.Script plus the guardrails, with up to two self-repair retries on failure.
"""

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor

from pydantic import ValidationError

import guardrails
import llm
from schemas import CriticReport, Script, Scenario

log = logging.getLogger("agents")

LENSES = {
    "choice": "A main character makes a DIFFERENT CHOICE at a key moment.",
    "world": "One RULE OF THE WORLD or one key piece of the setting works differently.",
    "chance": "A key EVENT turns out differently by luck or timing (someone arrives late, a plan succeeds, a secret leaks early).",
}
CANON_REVISE_BELOW = 6
JSON: dict = {}  # plain text JSON (prompted), parsed below; no JSON-mode param

GUARD = (
    "Copyright rules: write everything in your own words. Never quote dialogue, lines, lyrics or "
    "passages from the source. Character and place names are fine. Keep it PG-13."
)


def _strip_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s


def _parse(s: str) -> dict:
    s = _strip_fences(s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a == -1 or b <= a:
            raise
        return json.loads(s[a : b + 1])


# ---------------------------------------------------------------- scenario generators

def _scenario_prompt(story: str, premise: str, lens_key: str) -> list[dict]:
    system = (
        "ROLE: SCENARIO\n"
        "You write alternate-timeline 'what if' scenarios for famous stories, for 30-45 second vertical videos.\n"
        f"Your lens: {LENSES[lens_key]}\n"
        "Everything BEFORE the divergence point must match the original story exactly. After it, follow the "
        "consequences logically from who the characters are.\n"
        f"{GUARD}\n"
        "Reply with JSON only: {\"title\": str, \"what_if\": \"What if ...?\", \"divergence_point\": str, "
        "\"summary\": str (2-3 sentences), \"consequences\": [3 short strings], "
        "\"tone\": one of tense|hopeful|dark|epic|bittersweet|mysterious}"
    )
    user = f"Story: {story}"
    if premise:
        user += f"\nThe user's what-if idea (build on it, through your lens): {premise}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_one(story: str, premise: str, lens_key: str, usage: llm.Usage, feedback: str = "", prior: dict | None = None) -> dict:
    messages = _scenario_prompt(story, premise, lens_key)
    if feedback and prior:
        messages[0]["content"] = messages[0]["content"].replace("ROLE: SCENARIO", "ROLE: REVISE")
        messages.append({"role": "assistant", "content": json.dumps({k: prior[k] for k in prior if k not in ("id", "lens")})})
        messages.append({"role": "user", "content": f"A canon critic found these problems. Fix them and keep the same lens:\n{feedback}"})
    last_err = ""
    for _ in range(2):
        raw = llm.complete(messages, usage, **JSON)
        try:
            sc = Scenario.model_validate(_parse(raw))
            problems = guardrails.check_scenario(sc.model_dump())
            if problems:
                raise ValueError("; ".join(problems))
            sc.id, sc.lens = lens_key, lens_key
            return sc.model_dump()
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            last_err = str(e)[:500]
            messages = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": f"That reply was rejected: {last_err}\nReply again with valid JSON only."}]
    raise RuntimeError(f"Scenario generator ({lens_key}) failed: {last_err}")


def fan_out(story: str, premise: str, usage: llm.Usage) -> list[dict]:
    """Run the three generators in parallel. A failed generator is dropped, not fatal."""
    with ThreadPoolExecutor(max_workers=len(LENSES)) as pool:
        futures = {k: pool.submit(generate_one, story, premise, k, usage) for k in LENSES}
    out, errors = [], []
    for k, f in futures.items():
        try:
            out.append(f.result())
        except Exception as e:
            errors.append(f"[{k}] {llm.describe_error(e)}")
            log.exception("generator %s failed", k)
    if not out:
        raise RuntimeError("All scenario generators failed. First error: " + errors[0])
    return out


# ---------------------------------------------------------------- critic

def critique(story: str, scenarios: list[dict], usage: llm.Usage) -> CriticReport:
    system = (
        "ROLE: CRITIC\n"
        "You are a strict canon expert and short-form video editor. For each scenario, check every fact stated "
        "about events BEFORE the divergence point against the original story. Wrong names, wrong order of events, "
        "or characters acting against their established nature lower canon_fidelity. List each concrete canon error "
        "in canon_issues. Score 1-10 for canon_fidelity, plausibility, originality and hook.\n"
        "Reply with JSON only: {\"critiques\": [{\"scenario_id\": str, \"canon_fidelity\": int, \"plausibility\": int, "
        "\"originality\": int, \"hook\": int, \"canon_issues\": [str], \"verdict\": str}], \"recommended_id\": str}"
    )
    user = f"Story: {story}\nScenarios:\n" + json.dumps(scenarios, indent=1)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ids = {s["id"] for s in scenarios}
    last_err = ""
    for _ in range(2):
        raw = llm.complete(messages, usage, **JSON)
        try:
            rep = CriticReport.model_validate(_parse(raw))
            got = {c.scenario_id for c in rep.critiques}
            if not ids <= got:
                raise ValueError(f"critiques missing for {sorted(ids - got)}")
            rep.critiques = [c for c in rep.critiques if c.scenario_id in ids]
            if rep.recommended_id not in ids:
                rep.recommended_id = max(rep.critiques, key=lambda c: c.overall).scenario_id
            return rep
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            last_err = str(e)[:500]
            messages = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Rejected: {last_err}\nReply again with valid JSON only."}]
    raise RuntimeError(f"Critic failed: {last_err}")


def generate_and_critique(story: str, premise: str = "") -> dict:
    usage = llm.Usage()
    trace = []
    t = time.time()
    scenarios = fan_out(story, premise, usage)
    trace.append({"step": "fan_out", "generators": len(LENSES), "ok": len(scenarios), "s": round(time.time() - t, 2)})

    t = time.time()
    report = critique(story, scenarios, usage)
    trace.append({"step": "critic", "s": round(time.time() - t, 2)})

    # Generator/critic loop: one revision for anything the critic flags on canon.
    weak = [c for c in report.critiques if c.canon_fidelity < CANON_REVISE_BELOW]
    if weak:
        t = time.time()
        by_id = {s["id"]: s for s in scenarios}
        by_id_orig = dict(by_id)
        with ThreadPoolExecutor(max_workers=len(weak)) as pool:
            futs = {
                c.scenario_id: pool.submit(generate_one, story, premise, c.scenario_id, usage,
                                           "\n".join(c.canon_issues) or c.verdict, by_id[c.scenario_id])
                for c in weak
            }
        revised = []
        for sid, f in futs.items():
            try:
                first = next(c for c in weak if c.scenario_id == sid)
                by_id[sid] = f.result()
                by_id[sid]["revised"] = True
                by_id[sid]["first_draft"] = {"what_if": by_id_orig[sid]["what_if"],
                                             "canon_fidelity": first.canon_fidelity, "canon_issues": first.canon_issues}
                revised.append(sid)
            except Exception as e:
                log.warning("revision %s failed: %s", sid, e)
        scenarios = [by_id[s["id"]] for s in scenarios]
        if revised:
            report2 = critique(story, [s for s in scenarios if s["id"] in revised], usage)
            keep = [c for c in report.critiques if c.scenario_id not in revised]
            report.critiques = keep + report2.critiques
            report.recommended_id = max(report.critiques, key=lambda c: c.overall).scenario_id
        trace.append({"step": "revise", "revised": revised, "s": round(time.time() - t, 2)})

    crit = {c.scenario_id: {**c.model_dump(), "overall": c.overall} for c in report.critiques}
    for s in scenarios:
        s["critique"] = crit.get(s["id"])
    scenarios.sort(key=lambda s: -(s["critique"] or {}).get("overall", 0))
    return {"story": story, "scenarios": scenarios, "recommended_id": report.recommended_id, "usage": usage.as_dict(), "trace": trace}


# ---------------------------------------------------------------- script agent

def _script_system() -> str:
    system = (
        "ROLE: SCRIPT\n"
        "You turn an approved what-if scenario into a narrated vertical short (TikTok/Reels/Shorts style).\n"
        "Rules:\n"
        "- 5 to 7 scenes. Scene durations (duration_s, 3-8 each) must add up to 32-42 seconds.\n"
        "- Narration pace: about 2.5 words per second of duration_s. Never more than 3 words per second.\n"
        "- Scene 1 is the hook: on_screen_text is the what-if question in 9 words or fewer.\n"
        "- The last scene ends on a twist or a question to the viewer.\n"
        "- on_screen_text: 9 words max, punchy. narration: spoken voice-over, plain sentences.\n"
        f"- {GUARD}\n"
        "- image_prompt: a GENERIC visual description of the scene for an image generator, 10-25 words. "
        "Never use character, actor, place or franchise names; describe them instead (e.g. 'a young archer "
        "in a dark forest at dusk'). No text in the image.\n"
        "- image_query: 2-4 plain keywords for a stock photo search (e.g. 'forest dusk silhouette').\n"
        "- youtube_title (max 90 chars), youtube_description (2-3 sentences, say it is a fan-made what-if), "
        "hashtags (5-8, each starting with #).\n"
        "Reply with JSON only: {\"title\": str, \"scenes\": [{\"on_screen_text\": str, \"narration\": str, "
        "\"duration_s\": number, \"mood\": one of tense|hopeful|dark|epic|bittersweet|mysterious, "
        "\"image_prompt\": str, \"image_query\": str}], \"youtube_title\": str, \"youtube_description\": str, "
        "\"hashtags\": [str]}"
    )
    return system


def _scenario_brief(scenario: dict) -> dict:
    return {k: scenario.get(k) for k in ("title", "what_if", "divergence_point", "summary", "consequences", "tone")}


def write_script(story: str, scenario: dict) -> dict:
    messages = [{"role": "system", "content": _script_system()},
                {"role": "user", "content": f"Story: {story}\nApproved scenario:\n{json.dumps(_scenario_brief(scenario), indent=1)}"}]
    return _script_loop(messages)


def revise_script(story: str, scenario: dict, script: dict, suggestion: str) -> dict:
    """Generator takes the human's free-text note and the current (maybe hand-edited) script."""
    system = _script_system().replace("ROLE: SCRIPT", "ROLE: SCRIPT_REVISE") + (
        "\nYou are revising an existing script. Apply the creator's note, keep everything else that already works, "
        "and keep all the rules above.")
    current = {k: script.get(k) for k in ("title", "scenes", "youtube_title", "youtube_description", "hashtags")}
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Story: {story}\nApproved scenario:\n{json.dumps(_scenario_brief(scenario), indent=1)}\n"
                                            f"Current script:\n{json.dumps(current, indent=1)}\nCreator's note: {suggestion}"}]
    return _script_loop(messages)


def _script_loop(messages: list[dict]) -> dict:
    usage = llm.Usage()
    attempts = []
    for _ in range(3):
        raw = llm.complete(messages, usage, **JSON)
        try:
            script = Script.model_validate(_parse(raw))
            problems = guardrails.check_script(script.model_dump())
            if problems:
                raise ValueError("; ".join(problems))
            out = script.model_dump()
            out["total_duration"] = script.total_duration
            return {"script": out, "usage": usage.as_dict(), "attempts": len(attempts) + 1, "repairs": attempts}
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            err = str(e)[:600]
            attempts.append(err)
            messages = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Rejected by the validator: {err}\nFix it and reply with the full JSON only."}]
    raise RuntimeError("Script agent could not produce a valid script: " + attempts[-1])
