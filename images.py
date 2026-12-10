"""Scene image tool, optional and fail-safe.

For each scene, in parallel, try in order:
  1. Imagen on Vertex AI via google-genai (same default credentials as Gemini), 9:16, adults only, no text.
     Tries several model IDs and regions and caches the first one the project can use.
  1b. Gemini native image generation (gemini-2.5-flash-image etc.) if the project has no Imagen access.
  Stock searches retry with simpler queries (full, last two words, last word, a mood scene).
  2. Pexels stock photo, only if PEXELS_API_KEY is set (free key from pexels.com/api)
  3. Openverse (openverse.org), CC-licensed photos, needs no key; the credit is drawn on the frame
  4. Wikimedia Commons, free-licensed photos, needs no key
  5. None -> the renderer keeps its gradient slide

Each scene has a hard time budget, and the whole batch has a deadline, so a slow or broken
provider can never stall a render. Every result records where its image came from.
"""

import io
import re
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

import httpx
from PIL import Image

import guardrails

log = logging.getLogger("images")
# Imagen model IDs differ by project and region, so try a list and remember the first that works.
IMAGEN_MODELS = [m.strip() for m in os.environ.get(
    "IMAGEN_MODELS",
    os.environ.get("IMAGEN_MODEL", "") + ",imagen-4.0-fast-generate-001,imagen-4.0-generate-001,"
    "imagen-3.0-fast-generate-001,imagen-3.0-generate-002,imagen-3.0-generate-001").split(",") if m.strip()]
IMAGEN_MODEL = IMAGEN_MODELS[0]  # shown in /healthz
IMAGEN_LOCATIONS = [l.strip() for l in os.environ.get("IMAGEN_LOCATION", "us-central1,global").split(",") if l.strip()]
PEXELS_KEY = os.environ.get("PEXELS_API_KEY", "")
PROVIDERS = [p.strip() for p in os.environ.get("IMAGE_PROVIDERS", "gemini,imagen,pexels,openverse,wikimedia").split(",") if p.strip()]
AI_SOURCES = {"imagen", "gemini"}
PER_SCENE_S = 45
BATCH_DEADLINE_S = 75
# Wikimedia requires a descriptive User-Agent with a way to reach the operator, or it answers 403.
APP_URL = os.environ.get("APP_URL", "https://what-if-story-shorts-agent-git-707559739793.us-east1.run.app")
UA = {"User-Agent": f"WhatIfStoryShorts/1.7 ({APP_URL}; student class project)",
      "Api-User-Agent": f"WhatIfStoryShorts/1.7 ({APP_URL})"}

# Gemini native image generation: used when the project has no Imagen access.
GEMINI_IMAGE_MODELS = [m.strip() for m in os.environ.get(
    "GEMINI_IMAGE_MODELS", "gemini-2.5-flash-image,gemini-2.5-flash-image-preview,gemini-3-pro-image-preview").split(",") if m.strip()]
GEMINI_IMAGE_LOCATIONS = [l.strip() for l in os.environ.get("GEMINI_IMAGE_LOCATION", "global,us-central1").split(",") if l.strip()]

_lock = threading.Lock()
_ai = {
    "imagen": {"models": IMAGEN_MODELS, "locations": IMAGEN_LOCATIONS, "client": None, "model": None, "location": None, "error": None, "tried": []},
    "gemini": {"models": GEMINI_IMAGE_MODELS, "locations": GEMINI_IMAGE_LOCATIONS, "client": None, "model": None, "location": None, "error": None, "tried": []},
}
_imagen = _ai["imagen"]  # kept for tests / older callers


def _project():
    p = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("VERTEXAI_PROJECT")
    if p:
        return p
    try:
        import google.auth

        return google.auth.default()[1]
    except Exception:
        return None


def _status(kind: str = "imagen") -> dict:
    return {k: _ai[kind][k] for k in ("model", "location", "error", "tried")}


def ai_status(kind: str = "imagen", force: bool = False) -> dict:
    """Find a working (model, location) for Imagen or Gemini image once and cache it. Never raises."""
    st = _ai[kind]
    with _lock:
        # A project with no access (every model 404) won't gain it mid-run: remember that for an hour.
        ttl = 3600 if st["error"] and "404" in st["error"] else 300
        fresh_error = st["error"] and time.time() - st.get("at", 0) < ttl
        if (st["model"] or fresh_error) and not force:
            return _status(kind)
        st["at"] = time.time()
        st.update(client=None, model=None, location=None, error=None, tried=[])
        try:
            from google import genai
        except Exception as e:
            st["error"] = f"google-genai not installed: {e}"
            return _status(kind)
        project = _project()
        for loc in st["locations"]:
            try:
                client = genai.Client(vertexai=True, project=project, location=loc)
            except Exception as e:
                st["tried"].append(f"{loc}: client {type(e).__name__}: {str(e)[:150]}")
                continue
            for model in st["models"]:
                try:
                    client.models.get(model=model)
                    st.update(client=client, model=model, location=loc)
                    return _status(kind)
                except Exception as e:
                    msg = f"{type(e).__name__}: {str(e)[:150]}"
                    st["tried"].append(f"{model}@{loc}: {msg}")
                    if "404" not in msg and "NOT_FOUND" not in msg and "not found" not in msg.lower():
                        # Lookup refused for another reason (e.g. permissions); let generation decide.
                        st.update(client=client, model=model, location=loc)
                        return _status(kind)
        name = "Imagen" if kind == "imagen" else "Gemini image"
        st["error"] = (f"No {name} model available in project {project!r}. Tried: "
                       + " | ".join(st["tried"][:4])[:500])
        return _status(kind)


def imagen_status(force: bool = False) -> dict:
    return ai_status("imagen", force)


def _imagen_gen(prompt: str, queries):
    st = ai_status("imagen")
    if not st["model"]:
        raise RuntimeError(st["error"])
    from google.genai import types

    cfg = dict(number_of_images=1, aspect_ratio="9:16", person_generation="ALLOW_ADULT",
               negative_prompt="text, letters, captions, watermark, logo, celebrity, famous person")
    client = _ai["imagen"]["client"]
    try:
        resp = client.models.generate_images(model=st["model"], prompt=prompt, config=types.GenerateImagesConfig(**cfg))
    except Exception as e:
        if "negative" not in str(e).lower():
            raise
        cfg.pop("negative_prompt")  # newer Imagen versions reject negative_prompt
        resp = client.models.generate_images(model=st["model"], prompt=prompt, config=types.GenerateImagesConfig(**cfg))
    imgs = [g for g in (resp.generated_images or []) if g.image and g.image.image_bytes]
    if not imgs:
        raise RuntimeError("Imagen returned no image (likely safety-filtered)")
    return Image.open(io.BytesIO(imgs[0].image.image_bytes)), ""


_gemini_slots = threading.Semaphore(int(os.environ.get("GEMINI_IMAGE_CONCURRENCY", "2")))  # avoid 429 bursts
SOFTEN = re.compile(r"\b(blood\w*|kill\w*|dead|death|dying|corpse\w*|weapon\w*|sword\w*|gun\w*|bow|arrow\w*|fight\w*|"
                    r"battle\w*|war|violen\w*|attack\w*|wound\w*|knife|knives|murder\w*|tribute\w*|arena|child\w*|kid\w*|teen\w*|girl|boy)\b", re.I)


def soften_prompt(prompt: str) -> str:
    """A gentler, generic version for a retry when Gemini returns no image (usually a safety block)."""
    core = prompt.split(", original character design")[0]
    core = re.sub(r"\s+", " ", SOFTEN.sub("", core)).strip(" ,.;")
    return f"Illustrated cinematic digital painting of a calm, atmospheric scene: {core or 'a dramatic landscape'}. Wide shot, soft light, no people in close-up, no text"


def _gemini_once(prompt: str):
    from google.genai import types

    st = _ai["gemini"]
    text = (prompt + ". Vertical 9:16 portrait composition. No text, letters or logos. "
            "Do not depict any real or famous person.")
    try:
        cfg = types.GenerateContentConfig(response_modalities=["IMAGE"], image_config=types.ImageConfig(aspect_ratio="9:16"))
        resp = st["client"].models.generate_content(model=st["model"], contents=text, config=cfg)
    except Exception as e:
        if "aspect" not in str(e).lower() and "image_config" not in str(e).lower():
            raise
        cfg = types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"])
        resp = st["client"].models.generate_content(model=st["model"], contents=text, config=cfg)
    for cand in resp.candidates or []:
        for part in (cand.content.parts if cand.content else []) or []:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                return Image.open(io.BytesIO(part.inline_data.data))
    return None


def _gemini_gen(prompt: str, queries):
    """Gemini image with backoff on 429 (rate limit) and one softened retry on 'no image'."""
    st = ai_status("gemini")
    if not st["model"]:
        raise RuntimeError(st["error"])
    prompts, notes = [prompt, soften_prompt(prompt)], []
    for i, p in enumerate(prompts):
        for attempt in range(3):
            try:
                with _gemini_slots:
                    img = _gemini_once(p)
                if img is not None:
                    return img, ""
                notes.append("no image" + (" (softened prompt)" if i else ""))
                break  # try the softened prompt next
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    notes.append("429 rate limit")
                    time.sleep(2 * (attempt + 1) + random.random())
                    continue
                raise
    raise RuntimeError("Gemini returned no image after retries: " + ", ".join(notes))


TIMEOUT = httpx.Timeout(25.0, connect=8.0)  # Openverse can be slow


def _get(url: str, **kw) -> httpx.Response:
    """GET with one quick retry on timeouts and 5xx (free APIs are flaky)."""
    last = None
    for _ in range(2):
        try:
            r = httpx.get(url, timeout=TIMEOUT, follow_redirects=True, **kw)
            if r.status_code < 500:
                r.raise_for_status()
                return r
            last = RuntimeError(f"HTTP {r.status_code} from {url}")
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last = e
        time.sleep(0.5)
    raise last


def _fetch(url: str) -> Image.Image:
    r = _get(url, headers=UA)
    return Image.open(io.BytesIO(r.content))


class NoResults(RuntimeError):
    pass


MOOD_QUERIES = {"tense": "storm clouds", "hopeful": "sunrise landscape", "dark": "dark forest night",
                "epic": "mountain sunset", "bittersweet": "autumn leaves", "mysterious": "misty forest"}


def query_variants(query: str, mood: str = "") -> list[str]:
    """Specific to generic: full query, last two words, last word, then a mood scene that always has results."""
    words = [w for w in re.findall(r"[A-Za-z]+", query or "") if len(w) > 2]
    out = []
    for q in (" ".join(words), " ".join(words[-2:]), words[-1] if words else "", MOOD_QUERIES.get(mood, "cinematic landscape")):
        q = q.strip().lower()
        if q and q not in out:
            out.append(q)
    return out


def _each_query(search, queries):
    """Try a stock search with each query variant; only 'no results' moves on, real errors stop."""
    misses = []
    for q in queries if isinstance(queries, list) else [queries]:
        try:
            return search(q)
        except NoResults:
            misses.append(q)
    raise NoResults(f"no results for {misses}")


def _pexels(prompt: str, queries):
    if not PEXELS_KEY:
        raise RuntimeError("PEXELS_API_KEY not set")
    return _each_query(lambda q: _pexels_one(q), queries)


def _pexels_one(query: str):
    r = httpx.get("https://api.pexels.com/v1/search", params={"query": query, "orientation": "portrait", "per_page": 3},
                  headers={"Authorization": PEXELS_KEY, **UA}, timeout=8)
    r.raise_for_status()
    photos = r.json().get("photos") or []
    if not photos:
        raise NoResults(query)
    p = photos[0]
    return _fetch(p["src"]["portrait"]), f"Photo: {p.get('photographer', 'Pexels')} / Pexels"


def _openverse(prompt: str, queries):
    return _each_query(_openverse_one, queries)


def _openverse_one(query: str):
    r = _get("https://api.openverse.org/v1/images/",
             params={"q": query, "page_size": 5, "license_type": "commercial", "mature": "false"}, headers=UA)
    results = [x for x in (r.json().get("results") or []) if x.get("url")]
    if not results:
        raise NoResults(query)
    # Prefer portrait images.
    results.sort(key=lambda x: -((x.get("height") or 1) / (x.get("width") or 1)))
    x = results[0]
    lic = f"CC {(x.get('license') or '').upper()} {x.get('license_version') or ''}".strip()
    return _fetch(x["url"]), f"Photo: {(x.get('creator') or 'unknown')[:30]} / {lic} via Openverse"


def _wikimedia(prompt: str, queries):
    """Wikimedia Commons: free-licensed photos, no key needed."""
    return _each_query(_wikimedia_one, queries)


def _wikimedia_one(query: str):
    r = _get("https://commons.wikimedia.org/w/api.php", headers=UA, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 6,
        "gsrsearch": f"{query} filetype:bitmap", "prop": "imageinfo", "iiprop": "url|extmetadata|size", "iiurlwidth": 1080})
    pages = [p for p in ((r.json().get("query") or {}).get("pages") or {}).values() if p.get("imageinfo")]
    if not pages:
        raise NoResults(query)
    pages.sort(key=lambda p: -((p["imageinfo"][0].get("height") or 1) / (p["imageinfo"][0].get("width") or 1)))
    info = pages[0]["imageinfo"][0]
    meta = info.get("extmetadata") or {}
    artist = re.sub(r"<[^>]+>", "", (meta.get("Artist") or {}).get("value", "unknown"))[:30]
    lic = (meta.get("LicenseShortName") or {}).get("value", "free license")
    return _fetch(info.get("thumburl") or info["url"]), f"Photo: {artist} / {lic} via Wikimedia Commons"


FUNCS = {"imagen": _imagen_gen, "gemini": _gemini_gen, "pexels": _pexels, "openverse": _openverse, "wikimedia": _wikimedia}


def plan_sources(n: int, plan: str = "mix") -> list[str]:
    """Which kind of image each scene should get.

    "mix" (default) shows all three sources in one video: scenes 1-2 AI images (the hook gets the best
    visuals), scenes 3-4 free stock photos, the last scene a plain gradient (a clean outro behind the
    question to viewers). Any scenes in between use the best available source.
    "best" tries AI first for every scene.
    """
    if plan != "mix" or n < 5:
        return ["best"] * n
    return ["ai", "ai", "stock", "stock"] + ["best"] * (n - 5) + ["gradient"]


def _providers_for(kind: str) -> list[str]:
    if kind == "gradient":
        return []
    if kind == "stock":
        return [p for p in PROVIDERS if p not in AI_SOURCES]
    return list(PROVIDERS)  # "ai" and "best": AI first, then stock, then gradient


def _one(scene: dict, story: str, kind: str = "best") -> dict:
    prompt = guardrails.safe_image_prompt(scene.get("image_prompt") or scene.get("on_screen_text", ""), story)
    query = guardrails.safe_image_prompt(scene.get("image_query") or "", story, for_search=True)
    queries = query_variants(query, scene.get("mood", ""))
    tried, t0 = [], time.time()
    if kind == "gradient":
        return {"image": None, "source": "gradient", "credit": "", "prompt": prompt, "tried": [], "planned": kind}
    for name in _providers_for(kind):
        if name not in FUNCS or time.time() - t0 > PER_SCENE_S:
            continue
        if name == "pexels" and not PEXELS_KEY:
            continue  # optional source: skip silently without a key
        try:
            img, credit = FUNCS[name](prompt, queries)
            img = img.convert("RGB")
            img.thumbnail((1080, 1920))
            return {"image": img, "source": name, "credit": credit, "prompt": prompt, "tried": tried, "planned": kind}
        except Exception as e:
            tried.append(f"{name}: {type(e).__name__}: {str(e)[:400 if name in AI_SOURCES else 160]}")
            log.warning("image provider %s failed: %s", name, e)
    return {"image": None, "source": "gradient", "credit": "", "prompt": prompt, "tried": tried, "planned": kind}


def scene_images(scenes: list[dict], story: str, plan: str = "best") -> list[dict]:
    ai_status("gemini"), ai_status("imagen")  # discover once up front, not once per scene thread
    """One result per scene, never raises; anything past the deadline becomes a gradient."""
    kinds = plan_sources(len(scenes), plan)
    pool = ThreadPoolExecutor(max_workers=min(6, len(scenes)))
    futs = [pool.submit(_one, s, story, k) for s, k in zip(scenes, kinds)]
    wait(futs, timeout=BATCH_DEADLINE_S)
    out = []
    for f in futs:
        if f.done() and not f.exception():
            out.append(f.result())
        else:
            out.append({"image": None, "source": "gradient", "credit": "", "prompt": "", "tried": ["timeout"], "planned": kinds[len(out)]})
    pool.shutdown(wait=False, cancel_futures=True)
    return out
