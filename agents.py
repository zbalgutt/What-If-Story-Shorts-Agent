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
# "Ask anything" explainer mode: same pipeline, different lenses and prompts.
EXPLAIN_LENSES = {
    "backstory": "BACKSTORY: who they are / what happened, told as a tight origin story with the key canon facts.",
    "motive": "MOTIVE: the WHY. The psychology, pressures and choices behind it, grounded in what the story shows.",
    "impact": "IMPACT: why it matters. How it shapes the plot, other characters or the ending, plus one detail fans often miss.",
}
MODES = ("whatif", "explain")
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


def _explain_prompt(story: str, question: str, lens_key: str) -> list[dict]:
    system = (
        "ROLE: EXPLAIN\n"
        "You write accurate, punchy explainer angles about famous stories, for 30-45 second vertical videos.\n"
        f"Your angle: {EXPLAIN_LENSES[lens_key]}\n"
        "Two kinds of questions:\n"
        "1. CANON questions (who is X, why did Y happen): only state what the original story establishes. "
        "Label fan theories as theories.\n"
        "2. SPECULATIVE in-universe questions about things the story never shows (e.g. 'What was the 56th Hunger Games "
        "like?'): build a plausible answer from the world's established rules, history and characters, never contradict "
        "canon, and make clear it is imagined (e.g. 'The books never show it, but based on how the Games work...').\n"
        "Set answer_type to canon, speculative, or mixed.\n"
        f"{GUARD}\n"
        "Reply with JSON only: {\"title\": str, \"what_if\": the viewer-facing hook question (e.g. \"Why was ... "
        "obsessed with ...?\"), \"divergence_point\": the key canon facts this answer rests on, \"summary\": the answer "
        "in 2-3 sentences, \"consequences\": [3 short key points], \"tone\": one of tense|hopeful|dark|epic|bittersweet|mysterious, "
        "\"answer_type\": canon|speculative|mixed}"
    )
    user = f"Story: {story}\nThe viewer's question: {question or 'Explain the most interesting thing about this story.'}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_one(story: str, premise: str, lens_key: str, usage: llm.Usage, feedback: str = "", prior: dict | None = None, mode: str = "whatif") -> dict:
    messages = _explain_prompt(story, premise, lens_key) if mode == "explain" else _scenario_prompt(story, premise, lens_key)
    if feedback and prior:
        messages[0]["content"] = messages[0]["content"].replace("ROLE: SCENARIO", "ROLE: REVISE").replace("ROLE: EXPLAIN", "ROLE: EXPLAIN_REVISE")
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
            out = sc.model_dump()
            out["mode"] = mode
            return out
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            last_err = str(e)[:500]
            messages = messages + [{"role": "assistant", "content": raw}, {"role": "user", "content": f"That reply was rejected: {last_err}\nReply again with valid JSON only."}]
    raise RuntimeError(f"Scenario generator ({lens_key}) failed: {last_err}")


def fan_out(story: str, premise: str, usage: llm.Usage, mode: str = "whatif") -> list[dict]:
    """Run the three generators in parallel. A failed generator is dropped, not fatal."""
    lenses = EXPLAIN_LENSES if mode == "explain" else LENSES
    with ThreadPoolExecutor(max_workers=len(lenses)) as pool:
        futures = {k: pool.submit(generate_one, story, premise, k, usage, "", None, mode) for k in lenses}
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

FACTCHECK_SYSTEM = (
    "ROLE: FACTCHECK\n"
    "You are a strict canon fact-checker and short-form video editor. For each explainer angle, check every claim "
    "against the original story. Invented events, wrong names, wrong order, or fan theory stated as fact lower "
    "canon_fidelity (= factual accuracy). For answer_type speculative or mixed, imagined events are allowed ONLY if "
    "they are clearly labeled as imagined and fit the world's established rules; score canon_fidelity on that "
    "consistency, and flag any invention presented as fact. List each concrete error in canon_issues. Score 1-10 for canon_fidelity, "
    "plausibility (= clarity: would a newcomer understand it), originality (= fresh angle) and hook.\n"
    "Reply with JSON only: {\"critiques\": [{\"scenario_id\": str, \"canon_fidelity\": int, \"plausibility\": int, "
    "\"originality\": int, \"hook\": int, \"canon_issues\": [str], \"verdict\": str}], \"recommended_id\": str}"
)


def critique(story: str, scenarios: list[dict], usage: llm.Usage, mode: str = "whatif") -> CriticReport:
    system = (
        "ROLE: CRITIC\n"
        "You are a strict canon expert and short-form video editor. For each scenario, check every fact stated "
        "about events BEFORE the divergence point against the original story. Wrong names, wrong order of events, "
        "or characters acting against their established nature lower canon_fidelity. List each concrete canon error "
        "in canon_issues. Score 1-10 for canon_fidelity, plausibility, originality and hook.\n"
        "Reply with JSON only: {\"critiques\": [{\"scenario_id\": str, \"canon_fidelity\": int, \"plausibility\": int, "
        "\"originality\": int, \"hook\": int, \"canon_issues\": [str], \"verdict\": str}], \"recommended_id\": str}"
    )
    if mode == "explain":
        system = FACTCHECK_SYSTEM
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


def generate_and_critique(story: str, premise: str = "", mode: str = "whatif") -> dict:
    mode = mode if mode in MODES else "whatif"
    usage = llm.Usage()
    trace = []
    t = time.time()
    scenarios = fan_out(story, premise, usage, mode)
    trace.append({"step": "fan_out", "generators": 3, "ok": len(scenarios), "s": round(time.time() - t, 2)})

    t = time.time()
    report = critique(story, scenarios, usage, mode)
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
                                           "\n".join(c.canon_issues) or c.verdict, by_id[c.scenario_id], mode)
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
            report2 = critique(story, [s for s in scenarios if s["id"] in revised], usage, mode)
            keep = [c for c in report.critiques if c.scenario_id not in revised]
            report.critiques = keep + report2.critiques
            report.recommended_id = max(report.critiques, key=lambda c: c.overall).scenario_id
        trace.append({"step": "revise", "revised": revised, "s": round(time.time() - t, 2)})

    crit = {c.scenario_id: {**c.model_dump(), "overall": c.overall} for c in report.critiques}
    for s in scenarios:
        s["critique"] = crit.get(s["id"])
    scenarios.sort(key=lambda s: -(s["critique"] or {}).get("overall", 0))
    return {"story": story, "mode": mode, "scenarios": scenarios, "recommended_id": report.recommended_id, "usage": usage.as_dict(), "trace": trace}


# ---------------------------------------------------------------- script agent

def _script_system(mode: str = "whatif") -> str:
    if mode == "explain":
        return _explain_script_system()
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


def _explain_script_system() -> str:
    base = _script_system("whatif")
    return (base
            .replace("You turn an approved what-if scenario into a narrated vertical short",
                     "You turn an approved explainer angle into an accurate, narrated vertical explainer short")
            .replace("- Scene 1 is the hook: on_screen_text is the what-if question in 9 words or fewer.",
                     "- Scene 1 is the hook: on_screen_text is the viewer's question in 9 words or fewer.\n"
                     "- Only state what the story establishes; label fan theories as theories.\n"
                     "- If the approved angle's answer_type is speculative or mixed, say within the first two scenes "
                     "that the story never shows this and this is imagined from its rules (e.g. 'The books never show "
                     "it, but...'). Never present imagined events as canon.")
            .replace("- The last scene ends on a twist or a question to the viewer.",
                     "- The last scene lands the answer in one line and asks viewers what they think.")
            .replace("say it is a fan-made what-if", "say it is a fan-made explainer"))


def _scenario_brief(scenario: dict) -> dict:
    keys = ("title", "what_if", "divergence_point", "summary", "consequences", "tone")
    if scenario.get("mode") == "explain":
        keys += ("answer_type",)
    return {k: scenario.get(k) for k in keys}



def write_script(story: str, scenario: dict) -> dict:
    messages = [{"role": "system", "content": _script_system(scenario.get("mode") or "whatif")},
                {"role": "user", "content": f"Story: {story}\nApproved scenario:\n{json.dumps(_scenario_brief(scenario), indent=1)}"}]
    return _script_loop(messages)


def revise_script(story: str, scenario: dict, script: dict, suggestion: str) -> dict:
    """Generator takes the human's free-text note and the current (maybe hand-edited) script."""
    system = _script_system(scenario.get("mode") or "whatif").replace("ROLE: SCRIPT", "ROLE: SCRIPT_REVISE") + (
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
