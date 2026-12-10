"""Scene image tool, optional and fail-safe.

For each scene, in parallel, try in order:
  1. Imagen on Vertex AI via google-genai (same default credentials as Gemini), 9:16, adults only, no text.
     Tries several model IDs and regions and caches the first one the project can use.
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
PROVIDERS = [p.strip() for p in os.environ.get("IMAGE_PROVIDERS", "imagen,pexels,openverse,wikimedia").split(",") if p.strip()]
PER_SCENE_S = 30
BATCH_DEADLINE_S = 50
UA = {"User-Agent": "whatif-story-shorts/0.1 (class project)"}

_lock = threading.Lock()
_imagen = {"client": None, "model": None, "location": None, "error": None, "tried": []}


def _project():
    p = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("VERTEXAI_PROJECT")
    if p:
        return p
    try:
        import google.auth

        return google.auth.default()[1]
    except Exception:
        return None


def _status() -> dict:
    return {k: _imagen[k] for k in ("model", "location", "error", "tried")}


def imagen_status(force: bool = False) -> dict:
    """Find a working (model, location) once and cache it. Never raises."""
    with _lock:
        fresh_error = _imagen["error"] and time.time() - _imagen.get("at", 0) < 300
        if (_imagen["model"] or fresh_error) and not force:
            return _status()
        _imagen["at"] = time.time()
        _imagen.update(client=None, model=None, location=None, error=None, tried=[])
        try:
            from google import genai
        except Exception as e:
            _imagen["error"] = f"google-genai not installed: {e}"
            return _status()
        project = _project()
        for loc in IMAGEN_LOCATIONS:
            try:
                client = genai.Client(vertexai=True, project=project, location=loc)
            except Exception as e:
                _imagen["tried"].append(f"{loc}: client {type(e).__name__}: {str(e)[:120]}")
                continue
            for model in IMAGEN_MODELS:
                try:
                    client.models.get(model=model)
                    _imagen.update(client=client, model=model, location=loc)
                    return _status()
                except Exception as e:
                    msg = f"{type(e).__name__}: {str(e)[:120]}"
                    _imagen["tried"].append(f"{model}@{loc}: {msg}")
                    if "404" not in msg and "NOT_FOUND" not in msg and "not found" not in msg.lower():
                        # Lookup refused for another reason (e.g. permissions); let generation decide.
                        _imagen.update(client=client, model=model, location=loc)
                        return _status()
        _imagen["error"] = (f"No Imagen model available in project {project!r}. Enable the Vertex AI API, accept "
                            "Imagen terms in Vertex AI Studio if asked, or set IMAGEN_MODELS / IMAGEN_LOCATION.")
        return _status()


def _imagen_gen(prompt: str, query: str):
    st = imagen_status()
    if not st["model"]:
        raise RuntimeError(st["error"])
    from google.genai import types

    cfg = dict(number_of_images=1, aspect_ratio="9:16", person_generation="ALLOW_ADULT",
               negative_prompt="text, letters, captions, watermark, logo, celebrity, famous person")
    try:
        resp = _imagen["client"].models.generate_images(model=st["model"], prompt=prompt, config=types.GenerateImagesConfig(**cfg))
    except Exception as e:
        if "negative" not in str(e).lower():
            raise
        cfg.pop("negative_prompt")  # newer Imagen versions reject negative_prompt
        resp = _imagen["client"].models.generate_images(model=st["model"], prompt=prompt, config=types.GenerateImagesConfig(**cfg))
    imgs = [g for g in (resp.generated_images or []) if g.image and g.image.image_bytes]
    if not imgs:
        raise RuntimeError("Imagen returned no image (likely safety-filtered)")
    return Image.open(io.BytesIO(imgs[0].image.image_bytes)), ""


TIMEOUT = httpx.Timeout(12.0, connect=5.0)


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


def _pexels(prompt: str, query: str):
    if not PEXELS_KEY:
        raise RuntimeError("PEXELS_API_KEY not set")
    r = httpx.get("https://api.pexels.com/v1/search", params={"query": query, "orientation": "portrait", "per_page": 3},
                  headers={"Authorization": PEXELS_KEY, **UA}, timeout=8)
    r.raise_for_status()
    photos = r.json().get("photos") or []
    if not photos:
        raise RuntimeError(f"no Pexels results for {query!r}")
    p = photos[0]
    return _fetch(p["src"]["portrait"]), f"Photo: {p.get('photographer', 'Pexels')} / Pexels"


def _openverse(prompt: str, query: str):
    r = _get("https://api.openverse.org/v1/images/",
             params={"q": query, "page_size": 5, "license_type": "commercial", "mature": "false"}, headers=UA)
    results = [x for x in (r.json().get("results") or []) if x.get("url")]
    if not results:
        raise RuntimeError(f"no Openverse results for {query!r}")
    # Prefer portrait images.
    results.sort(key=lambda x: -((x.get("height") or 1) / (x.get("width") or 1)))
    x = results[0]
    lic = f"CC {(x.get('license') or '').upper()} {x.get('license_version') or ''}".strip()
    return _fetch(x["url"]), f"Photo: {(x.get('creator') or 'unknown')[:30]} / {lic} via Openverse"


def _wikimedia(prompt: str, query: str):
    """Wikimedia Commons: free-licensed photos, no key needed."""
    r = _get("https://commons.wikimedia.org/w/api.php", headers=UA, params={
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrlimit": 6,
        "gsrsearch": f"{query} filetype:bitmap", "prop": "imageinfo", "iiprop": "url|extmetadata|size", "iiurlwidth": 1080})
    pages = [p for p in ((r.json().get("query") or {}).get("pages") or {}).values() if p.get("imageinfo")]
    if not pages:
        raise RuntimeError(f"no Wikimedia results for {query!r}")
    pages.sort(key=lambda p: -((p["imageinfo"][0].get("height") or 1) / (p["imageinfo"][0].get("width") or 1)))
    info = pages[0]["imageinfo"][0]
    meta = info.get("extmetadata") or {}
    artist = re.sub(r"<[^>]+>", "", (meta.get("Artist") or {}).get("value", "unknown"))[:30]
    lic = (meta.get("LicenseShortName") or {}).get("value", "free license")
    return _fetch(info.get("thumburl") or info["url"]), f"Photo: {artist} / {lic} via Wikimedia Commons"


FUNCS = {"imagen": _imagen_gen, "pexels": _pexels, "openverse": _openverse, "wikimedia": _wikimedia}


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
        return [p for p in PROVIDERS if p != "imagen"]
    return list(PROVIDERS)  # "ai" and "best": AI first, then stock, then gradient


def _one(scene: dict, story: str, kind: str = "best") -> dict:
    prompt = guardrails.safe_image_prompt(scene.get("image_prompt") or scene.get("on_screen_text", ""), story)
    query = guardrails.safe_image_prompt(scene.get("image_query") or "", story, for_search=True) or "cinematic landscape"
    tried, t0 = [], time.time()
    if kind == "gradient":
        return {"image": None, "source": "gradient", "credit": "", "prompt": prompt, "tried": [], "planned": kind}
    for name in _providers_for(kind):
        if name not in FUNCS or time.time() - t0 > PER_SCENE_S:
            continue
        if name == "pexels" and not PEXELS_KEY:
            continue  # optional source: skip silently without a key
        try:
            img, credit = FUNCS[name](prompt, query)
            img = img.convert("RGB")
            img.thumbnail((1080, 1920))
            return {"image": img, "source": name, "credit": credit, "prompt": prompt, "tried": tried, "planned": kind}
        except Exception as e:
            tried.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
            log.warning("image provider %s failed: %s", name, e)
    return {"image": None, "source": "gradient", "credit": "", "prompt": prompt, "tried": tried, "planned": kind}


def scene_images(scenes: list[dict], story: str, plan: str = "best") -> list[dict]:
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
