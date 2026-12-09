"""Scene image tool, optional and fail-safe.

For each scene, in parallel, try in order:
  1. Imagen on Vertex AI (same default credentials as Gemini), 9:16, adults only, no text
  2. Pexels stock photo, only if PEXELS_API_KEY is set (free key from pexels.com/api)
  3. Openverse (openverse.org), CC-licensed photos, needs no key; the credit is drawn on the frame
  4. None -> the renderer keeps its gradient slide

Each scene has a hard time budget, and the whole batch has a deadline, so a slow or broken
provider can never stall a render. Every result records where its image came from.
"""

import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait

import httpx
from PIL import Image

import guardrails

log = logging.getLogger("images")
IMAGEN_MODEL = os.environ.get("IMAGEN_MODEL", "imagen-4.0-fast-generate-001")
IMAGEN_LOCATION = os.environ.get("IMAGEN_LOCATION", "us-central1")
PEXELS_KEY = os.environ.get("PEXELS_API_KEY", "")
PROVIDERS = [p.strip() for p in os.environ.get("IMAGE_PROVIDERS", "imagen,pexels,openverse").split(",") if p.strip()]
PER_SCENE_S = 25
BATCH_DEADLINE_S = 45
UA = {"User-Agent": "whatif-story-shorts/0.1 (class project)"}

_imagen_model = None


def _imagen(prompt: str, query: str):
    global _imagen_model
    if _imagen_model is None:
        import vertexai
        from vertexai.preview.vision_models import ImageGenerationModel

        vertexai.init(location=IMAGEN_LOCATION)  # project from default credentials
        _imagen_model = ImageGenerationModel.from_pretrained(IMAGEN_MODEL)
    resp = _imagen_model.generate_images(
        prompt=prompt,
        negative_prompt="text, letters, captions, watermark, logo, celebrity, famous person",
        number_of_images=1,
        aspect_ratio="9:16",
        safety_filter_level="block_some",
        person_generation="allow_adult",
    )
    imgs = list(resp.images) if hasattr(resp, "images") else list(resp)
    if not imgs:
        raise RuntimeError("Imagen returned no image (likely safety-filtered)")
    return Image.open(io.BytesIO(imgs[0]._image_bytes)), ""


def _fetch(url: str) -> Image.Image:
    r = httpx.get(url, headers=UA, timeout=10, follow_redirects=True)
    r.raise_for_status()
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
    r = httpx.get("https://api.openverse.org/v1/images/",
                  params={"q": query, "page_size": 5, "license_type": "commercial", "mature": "false"}, headers=UA, timeout=8)
    r.raise_for_status()
    results = [x for x in (r.json().get("results") or []) if x.get("url")]
    if not results:
        raise RuntimeError(f"no Openverse results for {query!r}")
    # Prefer portrait images.
    results.sort(key=lambda x: -((x.get("height") or 1) / (x.get("width") or 1)))
    x = results[0]
    lic = f"CC {(x.get('license') or '').upper()} {x.get('license_version') or ''}".strip()
    return _fetch(x["url"]), f"Photo: {(x.get('creator') or 'unknown')[:30]} / {lic} via Openverse"


FUNCS = {"imagen": _imagen, "pexels": _pexels, "openverse": _openverse}


def _one(scene: dict, story: str) -> dict:
    prompt = guardrails.safe_image_prompt(scene.get("image_prompt") or scene.get("on_screen_text", ""), story)
    query = guardrails.safe_image_prompt(scene.get("image_query") or "", story, for_search=True) or "cinematic landscape"
    tried, t0 = [], time.time()
    for name in PROVIDERS:
        if name not in FUNCS or time.time() - t0 > PER_SCENE_S:
            continue
        try:
            img, credit = FUNCS[name](prompt, query)
            img = img.convert("RGB")
            img.thumbnail((1080, 1920))
            return {"image": img, "source": name, "credit": credit, "prompt": prompt, "tried": tried}
        except Exception as e:
            tried.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
            log.warning("image provider %s failed: %s", name, e)
    return {"image": None, "source": "gradient", "credit": "", "prompt": prompt, "tried": tried}


def scene_images(scenes: list[dict], story: str) -> list[dict]:
    """One result per scene, never raises; anything past the deadline becomes a gradient."""
    pool = ThreadPoolExecutor(max_workers=min(6, len(scenes)))
    futs = [pool.submit(_one, s, story) for s in scenes]
    wait(futs, timeout=BATCH_DEADLINE_S)
    out = []
    for f in futs:
        if f.done() and not f.exception():
            out.append(f.result())
        else:
            out.append({"image": None, "source": "gradient", "credit": "", "prompt": "", "tried": ["timeout"]})
    pool.shutdown(wait=False, cancel_futures=True)
    return out
