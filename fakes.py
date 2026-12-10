"""Deterministic fake model for tests, evals and offline demos (FAKE_LLM=1).

It reads the ROLE line in the system prompt and returns a plausible JSON reply. The "world"
lens deliberately gets a low canon score on its first draft, so the generator/critic revision
loop runs in every fake run.
"""

import json
import re
from types import SimpleNamespace


def _resp(content: str, messages) -> SimpleNamespace:
    prompt_chars = sum(len(m.get("content") or "") for m in messages)
    usage = SimpleNamespace(prompt_tokens=prompt_chars // 4, completion_tokens=len(content) // 4)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage)


def _story(messages) -> str:
    for m in messages:
        if m["role"] == "user":
            g = re.search(r"Story: (.+)", m["content"])
            if g:
                return g.group(1).strip()
    return "the story"


def _lens(system: str) -> str:
    if "DIFFERENT CHOICE" in system:
        return "choice"
    if "RULE OF THE WORLD" in system:
        return "world"
    return "chance"


def scenario(story: str, lens: str, revised: bool) -> dict:
    hero = "the hero"
    texts = {
        "choice": (f"The Road Not Taken in {story}", f"What if {hero} of {story} refused the call?",
                   "The moment the main character must decide whether to act."),
        "world": (f"{story}: Broken Rules", f"What if the central rule of {story}'s world never existed?",
                  "The founding rule of the setting is never established."),
        "chance": (f"{story}: Five Minutes Late", f"What if the key plan in {story} succeeded by pure luck?",
                   "A single moment of timing goes the other way."),
    }
    title, what_if, div = texts[lens]
    summary = (f"In this version of {story}, everything matches the original up to the turning point. "
               f"Then one change ripples outward and the familiar ending never happens.")
    if revised:
        summary += " This draft was canon-checked and corrected."
    return {
        "title": title, "what_if": what_if, "divergence_point": div, "summary": summary,
        "consequences": ["Allies become rivals", "A minor character steps up", "The finale happens somewhere new"],
        "tone": {"choice": "bittersweet", "world": "mysterious", "chance": "tense"}[lens],
    }


def explain(story: str, system: str, user: str) -> dict:
    q = user.split("The viewer's question: ", 1)[-1].strip()
    lens = "backstory" if "BACKSTORY" in system else "motive" if "MOTIVE:" in system else "impact"
    hook = q if q.endswith("?") and len(q) >= 10 else f"What is the real story behind {story}?"
    spec = bool(re.search(r"\b(\d+(st|nd|rd|th)|what (was|is|were) .* like|imagine)\b", q, re.I))
    return {
        "answer_type": "speculative" if spec else "canon",
        "title": f"{story}: the {lens} explained",
        "what_if": hook[:200],
        "divergence_point": f"Key facts from {story} that the answer rests on.",
        "summary": {
            "backstory": "Their origin is set up early: a childhood shaped by family, training and one public failure.",
            "motive": "Shame and a hunger for a parent's approval push every reckless decision they make.",
            "impact": "That choice reshapes alliances near the finale, and one small early scene quietly foreshadows it.",
        }[lens],
        "consequences": ["What the story shows directly", "Why it drives later events", "A detail fans often miss"],
        "tone": "mysterious",
    }


def critic(user: str) -> dict:
    data = json.loads(user.split("Scenarios:\n", 1)[1])
    crits = []
    for s in data:
        weak = s["id"] == "world" and "canon-checked" not in s["summary"]
        crits.append({
            "scenario_id": s["id"],
            "canon_fidelity": 4 if weak else 8,
            "plausibility": 7, "originality": 8 if s["id"] == "world" else 6,
            "hook": 9 if s["id"] == "choice" else 7,
            "canon_issues": ["States the rule was never founded, but it is central to chapter one's events."] if weak else [],
            "verdict": "Needs a canon fix." if weak else "Solid and true to the source up to the divergence.",
        })
    best = max(crits, key=lambda c: 0.35 * c["canon_fidelity"] + 0.25 * c["plausibility"] + 0.2 * c["originality"] + 0.2 * c["hook"])
    return {"critiques": crits, "recommended_id": best["scenario_id"]}


def script(story: str, user: str) -> dict:
    sc = json.loads(user.split("Approved scenario:\n", 1)[1])
    lines = [
        (sc["what_if"][:60].rsplit(" ", 1)[0] if len(sc["what_if"].split()) > 9 else sc["what_if"], f"{sc['what_if']} Let's find out.", 5),
        ("Everything starts the same", f"Up to one moment, {story} plays out exactly the way you remember it.", 6),
        ("Then it all changes", "But one decision goes the other way, and nothing after it stays the same.", 6),
        ("The ripple spreads", f"{sc['consequences'][0]}. Old plans collapse, and new ones form overnight.", 6),
        ("New heroes rise", f"{sc['consequences'][1]}, and the balance of power shifts for good.", 6),
        ("Would you watch it?", "So is this timeline better, or worse? Tell me in the comments.", 6),
    ]
    out = []
    for t, n, d in lines:
        t = " ".join(t.split()[:9])
        out.append({"on_screen_text": t, "narration": n, "duration_s": d, "mood": sc.get("tone", "epic"),
                    "image_prompt": "A lone figure on a hill at dusk, wind in the grass, dramatic sky",
                    "image_query": "silhouette hill dusk"})
    return {"title": sc["title"], "scenes": out, "youtube_title": f"What if? {sc['title']}"[:90],
            "youtube_description": f"A fan-made what-if about {story}. {sc['what_if']}",
            "hashtags": ["#whatif", "#fantheory", "#shorts", "#booktok"]}


def script_revise(story: str, user: str) -> dict:
    cur = json.loads(user.split("Current script:\n", 1)[1].split("\nCreator's note:", 1)[0])
    note = user.rsplit("Creator's note: ", 1)[1].strip()
    cur["scenes"][0]["on_screen_text"] = " ".join(("Revised: " + cur["scenes"][0]["on_screen_text"]).split()[:9])
    cur["youtube_description"] = (cur.get("youtube_description") or "") + f" (revised: {note[:60]})"
    return cur


def fake_completion(messages, **kwargs):
    system = messages[0]["content"]
    m = re.search(r"ROLE: (\w+)", system)
    if not m:
        return _resp("OK", messages)
    role = m.group(1)
    story = _story(messages)
    if role in ("EXPLAIN", "EXPLAIN_REVISE"):
        body = explain(story, system, messages[1]["content"])
    elif role == "FACTCHECK":
        body = critic(messages[1]["content"])
    elif role == "SCENARIO":
        body = scenario(story, _lens(system), revised=False)
    elif role == "REVISE":
        body = scenario(story, _lens(system), revised=True)
    elif role == "CRITIC":
        body = critic(messages[1]["content"])
    elif role == "SCRIPT" and '"answer_type": "speculative"' in messages[1]["content"]:
        body = script(story, messages[1]["content"])
        body["scenes"][1]["narration"] = "The books never show it, but based on how the Games work, here is how it likely went."
    elif role == "SCRIPT_REVISE":
        body = script_revise(story, messages[1]["content"])
    elif role == "SCRIPT":
        body = script(story, messages[1]["content"])
    else:
        body = {}
    return _resp(json.dumps(body), messages)
