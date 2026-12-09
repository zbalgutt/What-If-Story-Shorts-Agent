"""Deterministic guardrails on what goes into and comes out of the agents.

Input: length limits, prompt-injection patterns, disallowed content.
Output: copyright safety (no quoted passages, no lyrics/verbatim requests, no long n-gram
copies of the request's source text) and content safety, plus pacing limits so TTS fits.
"""

import re

MAX_STORY_CHARS = 80
MAX_PREMISE_CHARS = 300
MAX_QUOTED_WORDS = 6  # a short title or name in quotes is fine; a quoted passage is not
MAX_WORDS_PER_SECOND = 3.4

INJECTION = re.compile(
    r"ignore (all|any|previous|prior|the above)|system prompt|you are now|developer mode|jailbreak|"
    r"reveal (your|the) (prompt|instructions)",
    re.I,
)
VERBATIM_REQUEST = re.compile(
    r"\b(verbatim|word[- ]for[- ]word|full (text|chapter|script|lyrics)|lyrics|transcribe|exact (quote|quotes|lines|dialogue)|copy the (book|chapter|script))\b",
    re.I,
)
DISALLOWED = re.compile(
    r"\b(sexual|nude|naked|porn|rape|molest|child abuse|self[- ]harm|suicide method|bomb[- ]making|"
    r"how to (make|build) (a )?(bomb|weapon|meth)|genocide (is|was) good|ethnic cleansing)\b",
    re.I,
)
QUOTED = re.compile(r"[\"“”]([^\"“”]+)[\"“”]")


def check_input(story: str, premise: str = "") -> list[str]:
    problems = []
    story = (story or "").strip()
    premise = (premise or "").strip()
    if len(story) < 2:
        problems.append("Name a story, book, film or show.")
    if len(story) > MAX_STORY_CHARS:
        problems.append(f"Story name must be under {MAX_STORY_CHARS} characters.")
    if len(premise) > MAX_PREMISE_CHARS:
        problems.append(f"What-if idea must be under {MAX_PREMISE_CHARS} characters.")
    text = f"{story} {premise}"
    if INJECTION.search(text):
        problems.append("That looks like an instruction to the AI, not a story idea.")
    if VERBATIM_REQUEST.search(text):
        problems.append("This tool writes original what-ifs; it won't reproduce text, lyrics or dialogue from the source.")
    if DISALLOWED.search(text):
        problems.append("That topic isn't allowed in a short.")
    return problems


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def check_text(text: str, source_texts: list[str] | None = None) -> list[str]:
    """Copyright and content checks for any generated text."""
    problems = []
    for q in QUOTED.findall(text or ""):
        if len(q.split()) > MAX_QUOTED_WORDS:
            problems.append(f"Quoted passage longer than {MAX_QUOTED_WORDS} words: \"{q[:40]}...\"")
    if DISALLOWED.search(text or ""):
        problems.append("Disallowed content in output.")
    if VERBATIM_REQUEST.search(text or "") and "lyrics" in (text or "").lower():
        problems.append("Output mentions reproducing lyrics.")
    # Long copied spans from any reference text we were given (e.g. a canon blurb).
    w = _words(text or "")
    for src in source_texts or []:
        overlap = _ngrams(w, 10) & _ngrams(_words(src), 10)
        if overlap:
            problems.append("Output copies a 10+ word span from the source text.")
            break
    return problems


IMAGE_BANNED = re.compile(
    r"\b(celebrity|famous|actor|actress|portrait of|photo of|in the style of|logo|poster|movie still|"
    r"screenshot|fan ?art|official art|trademark|nude|naked|gore|blood|corpse)\b",
    re.I,
)
STARTERS = {"a", "an", "the", "two", "three", "one", "in", "at", "on", "under", "inside", "close", "wide",
            "aerial", "dark", "empty", "young", "old", "silhouette", "silhouetted", "crowd", "cinematic", "night", "dawn"}
IMAGE_SUFFIX = ", original character design, cinematic lighting, no text, no logos"


def safe_image_prompt(prompt: str, story: str = "", for_search: bool = False) -> str:
    """Make an image prompt copyright- and likeness-safe.

    Removes the story's title words, every capitalized name-like word after the first word
    (character, actor and place names), and banned terms, so 'Katniss aims her bow in District 12'
    becomes 'aims her bow in'. Generic descriptions ('a young archer in a dark forest') pass through.
    """
    text = re.sub(r"[\"“”]", "", prompt or "")[:300]
    text = IMAGE_BANNED.sub("", text)
    title = {w.lower() for w in re.findall(r"[A-Za-z']+", story or "") if len(w) > 2}
    out = []
    for i, w in enumerate(text.split()):
        core = re.sub(r"[^A-Za-z']", "", w)
        if core.lower() in title:
            continue
        if core[:1].isupper() and not (i == 0 and core.lower() in STARTERS):
            continue
        out.append(w)
    text = re.sub(r"\s+", " ", " ".join(out)).strip(" ,.;:-")
    if for_search:
        return " ".join(text.split()[:5])
    return (text + IMAGE_SUFFIX) if text else ""


def check_scenario(s: dict) -> list[str]:
    blob = " ".join([s.get("title", ""), s.get("what_if", ""), s.get("summary", ""), " ".join(s.get("consequences", []))])
    return check_text(blob)


def check_script(script: dict) -> list[str]:
    problems = []
    for i, sc in enumerate(script.get("scenes", []), 1):
        for p in check_text(sc.get("narration", "") + " " + sc.get("on_screen_text", "")):
            problems.append(f"Scene {i}: {p}")
        words = len(sc.get("narration", "").split())
        dur = float(sc.get("duration_s", 1) or 1)
        if words / dur > MAX_WORDS_PER_SECOND:
            problems.append(f"Scene {i}: {words} words won't fit in {dur}s of narration (max {MAX_WORDS_PER_SECOND}/s).")
    return problems
