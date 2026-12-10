"""Video agent: render a validated Script into a 9:16 MP4.

Per scene: a gradient slide with the on-screen text, narration audio from tts.py, and
captions that show 3-4 words at a time with the spoken word highlighted. Frames are JPEGs
with per-frame durations stitched by ffmpeg's concat demuxer, so a 40s short is ~100 images
and one fast x264 encode (well under a minute on 1 Cloud Run vCPU).
"""

import base64
import io
import logging
import os
import random
import struct
import subprocess
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFilter, ImageFont

import images
import media
import tts

log = logging.getLogger("video")
W, H = 720, 1280
FPS = 24
AUDIO_LEAD = 0.2
SCENE_TAIL = 0.35
WATERMARK = "Fan-made what-if · not affiliated with the original creators"

FONT_DIRS = [str(media.FONT_DIR), "/usr/share/fonts/truetype/dejavu"]
PALETTES = {
    "tense": ((120, 16, 24), (18, 8, 12)),
    "hopeful": ((255, 170, 80), (60, 40, 120)),
    "dark": ((40, 44, 70), (6, 6, 12)),
    "epic": ((210, 110, 20), (40, 12, 60)),
    "bittersweet": ((90, 110, 170), (40, 20, 50)),
    "mysterious": ((30, 110, 120), (10, 12, 40)),
}
HILITE = (255, 214, 10)


def _font(size: int, bold: bool = True):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


F_TITLE = _font(64)
F_CAP = _font(50)
F_SMALL = _font(24, bold=False)
F_TAG = _font(28)
F_WM = _font(19, bold=False)


def _wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for w in text.split():
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _background(mood: str, seed: int) -> Image.Image:
    top, bot = PALETTES.get(mood, PALETTES["epic"])
    grad = Image.new("RGB", (1, H))
    for y in range(H):
        t = y / (H - 1)
        grad.putpixel((0, y), tuple(int(top[i] * (1 - t) + bot[i] * t) for i in range(3)))
    img = grad.resize((W, H))
    # Soft bokeh shapes so slides aren't flat.
    rnd = random.Random(seed)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(9):
        r = rnd.randint(60, 220)
        x, y = rnd.randint(-80, W + 80), rnd.randint(-80, H + 80)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 255, 255, rnd.randint(10, 32)))
    layer = layer.filter(ImageFilter.GaussianBlur(30))
    img = Image.alpha_composite(img.convert("RGBA"), layer)
    return img


def _photo_background(photo: Image.Image, mood: str) -> Image.Image:
    """Cover-fit the scene image to 9:16, tint it with the mood colour and darken for legible text."""
    sw, sh = photo.size
    scale = max(W / sw, H / sh)
    photo = photo.resize((int(sw * scale) + 1, int(sh * scale) + 1), Image.LANCZOS)
    left, top = (photo.width - W) // 2, (photo.height - H) // 2
    img = photo.crop((left, top, left + W, top + H)).convert("RGBA")
    tint = Image.new("RGBA", (W, H), PALETTES.get(mood, PALETTES["epic"])[1] + (50,))
    img = Image.alpha_composite(img, tint)
    shade = Image.new("L", (1, H))
    for y in range(H):
        t = y / (H - 1)
        shade.putpixel((0, y), int(70 + 100 * abs(t - 0.5) * 2))  # darker at top and bottom
    black = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    black.putalpha(shade.resize((W, H)))
    return Image.alpha_composite(img, black)


def _scene_base(scene: dict, idx: int, n: int, story: str, photo=None, credit: str = "", tag: str = "WHAT IF?") -> Image.Image:
    img = _photo_background(photo, scene["mood"]) if photo is not None else _background(scene["mood"], idx * 7 + 3)
    d = ImageDraw.Draw(img)
    # Progress bar: one segment per scene.
    gap, seg = 8, (W - 60 - 8 * (n - 1)) / n
    for i in range(n):
        x0 = 30 + i * (seg + gap)
        d.rounded_rectangle((x0, 30, x0 + seg, 38), 4, fill=(255, 255, 255) if i <= idx else (150, 150, 160))
    # Tag + story name.
    tw = d.textlength(tag, font=F_TAG)
    d.rounded_rectangle((30, 64, 30 + tw + 32, 112), 22, fill=HILITE)
    d.text((46, 72), tag, font=F_TAG, fill=(20, 20, 20))
    d.text((30 + tw + 50, 76), story[:34], font=F_SMALL, fill=(240, 240, 240))
    # On-screen text, centered around 38% height.
    lines = _wrap(d, scene["on_screen_text"], F_TITLE, W - 100)
    lh = 78
    y = int(H * 0.38) - len(lines) * lh // 2
    for line in lines:
        lw = d.textlength(line, font=F_TITLE)
        d.text(((W - lw) / 2, y), line, font=F_TITLE, fill="white", stroke_width=4, stroke_fill=(0, 0, 0))
        y += lh
    # Watermark.
    ww = d.textlength(WATERMARK, font=F_WM)
    d.text(((W - ww) / 2, H - 60), WATERMARK, font=F_WM, fill=(200, 200, 205))
    if credit:
        cw = d.textlength(credit[:80], font=F_WM)
        d.text(((W - cw) / 2, H - 88), credit[:80], font=F_WM, fill=(200, 200, 205))
    return img


def _chunks(words: list[str], size: int = 4) -> list[list[int]]:
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if len(cur) == size or w[-1:] in ".!?":
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _caption_frame(base: Image.Image, words: list[str], chunk: list[int], active: int | None) -> Image.Image:
    img = base.copy()
    d = ImageDraw.Draw(img)
    space = d.textlength(" ", font=F_CAP)
    widths = [d.textlength(words[i], font=F_CAP) for i in chunk]
    # Up to two lines.
    lines, cur, cur_w = [], [], 0.0
    for i, wdt in zip(chunk, widths):
        if cur and cur_w + space + wdt > W - 80:
            lines.append(cur)
            cur, cur_w = [], 0.0
        cur.append((i, wdt))
        cur_w += (space if len(cur) > 1 else 0) + wdt
    lines.append(cur)
    y = int(H * 0.70)
    for line in lines:
        total = sum(w for _, w in line) + space * (len(line) - 1)
        x = (W - total) / 2
        for i, wdt in line:
            if i == active:
                d.rounded_rectangle((x - 10, y - 4, x + wdt + 10, y + 64), 14, fill=HILITE)
                d.text((x, y), words[i], font=F_CAP, fill=(15, 15, 15))
            else:
                d.text((x, y), words[i], font=F_CAP, fill="white", stroke_width=4, stroke_fill=(0, 0, 0))
            x += wdt + space
        y += 74
    return img.convert("RGB")


def _scene_frames(scene, idx, n, story, voice, workdir, pic=None, tag="WHAT IF?"):
    """Return [(jpg_path, seconds)] and the scene's total length."""
    pic = pic or {}
    base = _scene_base(scene, idx, n, story, pic.get("image"), pic.get("credit", ""), tag)
    words, times = voice["words"], voice["times"]
    length = max(scene["duration_s"], voice["duration"] + AUDIO_LEAD + SCENE_TAIL)
    frames = []
    t = 0.0
    k = 0

    def emit(img, until):
        nonlocal t, k
        dur = round(until - t, 3)
        if dur <= 0.01:
            return
        p = os.path.join(workdir, f"s{idx:02d}_{k:03d}.jpg")
        img.save(p, quality=88)
        frames.append((p, dur))
        t = until
        k += 1

    chunks = _chunks(words)
    for ci, chunk in enumerate(chunks):
        for j, wi in enumerate(chunk):
            start, end = times[wi][0] + AUDIO_LEAD, times[wi][1] + AUDIO_LEAD
            if ci == 0 and j == 0 and start > t:
                emit(_caption_frame(base, words, chunk, None), start)
            nxt = times[chunk[j + 1]][0] + AUDIO_LEAD if j + 1 < len(chunk) else (
                times[chunks[ci + 1][0]][0] + AUDIO_LEAD if ci + 1 < len(chunks) else length)
            emit(_caption_frame(base, words, chunk, wi), max(end, nxt) if ci + 1 == len(chunks) and j + 1 == len(chunk) else nxt)
    if t < length:
        emit(base.convert("RGB"), length)
    return frames, length


def _scene_audio(voice: dict, length: float) -> bytes:
    with wave.open(voice["wav"]) as w:
        pcm = w.readframes(w.getnframes())
    lead = b"\x00\x00" * int(AUDIO_LEAD * tts.SAMPLE_RATE)
    total = int(length * tts.SAMPLE_RATE) * 2
    data = (lead + pcm)[:total]
    return data + b"\x00" * (total - len(data))


def _thumb(path: str) -> str:
    """Small JPEG of a scene, base64, for the UI preview strip and the Word export."""
    im = Image.open(path)
    im.thumbnail((180, 320))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode()


def render(script: dict, story: str, out_path: str | None = None, use_images: bool = False, mode: str = "whatif", image_plan: str = "best") -> dict:
    tag = "EXPLAINED" if mode == "explain" else "WHAT IF?"
    t0 = time.time()
    workdir = tempfile.mkdtemp(prefix="short_")
    scenes = script["scenes"]
    n = len(scenes)
    # Images (optional) are fetched at the same time as the narration.
    img_pool = ThreadPoolExecutor(max_workers=1)
    img_future = img_pool.submit(images.scene_images, scenes, story, image_plan) if use_images else None
    with ThreadPoolExecutor(max_workers=min(4, n)) as pool:
        voices = list(pool.map(lambda a: tts.synthesize(a[1]["narration"], workdir, f"v{a[0]:02d}"), enumerate(scenes)))
    t_tts = time.time() - t0
    pics = [None] * n
    if img_future is not None:
        try:
            pics = img_future.result(timeout=images.BATCH_DEADLINE_S + 5)
        except Exception as e:
            log.warning("images skipped: %s", e)
    img_pool.shutdown(wait=False)
    for i, p in enumerate(pics):
        if p and p.get("tried"):  # provider errors go to the server log only, never to the page
            log.info("scene %d image: %s after %s", i + 1, p["source"], " | ".join(p["tried"]))
    t_img = time.time() - t0

    all_frames, audio, total, thumbs = [], bytearray(), 0.0, []
    for i, (sc, v) in enumerate(zip(scenes, voices)):
        frames, length = _scene_frames(sc, i, n, story, v, workdir, pics[i], tag)
        thumbs.append(_thumb(frames[min(1, len(frames) - 1)][0]))
        # Keep audio and video lengths identical per scene (frames are rounded to ms).
        length = sum(d for _, d in frames)
        all_frames += frames
        audio += _scene_audio(v, length)
        total += length

    wav_path = os.path.join(workdir, "narration.wav")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(tts.SAMPLE_RATE)
        w.writeframes(bytes(audio))

    lst = os.path.join(workdir, "frames.txt")
    with open(lst, "w") as f:
        for p, d in all_frames:
            f.write(f"file '{p}'\nduration {d}\n")
        f.write(f"file '{all_frames[-1][0]}'\n")  # concat demuxer needs the last frame repeated

    out_path = out_path or os.path.join(workdir, "short.mp4")
    cmd = [media.ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav_path,
           "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
           "-threads", "2", "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True, timeout=240)
    return {
        "path": out_path,
        "duration_s": round(total, 1),
        "frames": len(all_frames),
        "tts_providers": sorted({v["provider"] for v in voices}),
        "render_s": round(time.time() - t0, 1),
        "tts_s": round(t_tts, 1),
        "images": [{"scene": i + 1, "source": p["source"], "credit": p["credit"]} for i, p in enumerate(pics) if p] if use_images else "off",
        "images_s": round(t_img, 1) if use_images else 0,
        "image_plan": image_plan if use_images else "off",
        "thumbs": thumbs,
    }
