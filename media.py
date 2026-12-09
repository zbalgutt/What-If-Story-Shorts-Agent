"""Locate media tools without system packages, so a plain buildpack deploy works.

ffmpeg comes from the imageio-ffmpeg pip package (a static binary with libx264, aac and mp3),
falling back to a system ffmpeg if that package is missing. Fonts are bundled in ./fonts.
"""

import shutil
from functools import lru_cache
from pathlib import Path

FONT_DIR = Path(__file__).parent / "fonts"


@lru_cache(maxsize=1)
def ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        path = shutil.which("ffmpeg")
        if not path:
            raise RuntimeError("ffmpeg not found: install the imageio-ffmpeg package")
        return path
