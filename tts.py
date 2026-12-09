"""Narration with a fallback chain, so a TTS outage never breaks the video.

1. Google Cloud Text-to-Speech (v1beta1, with SSML marks so we get real per-word timings)
2. gTTS (free Google Translate voice, no word timings: we estimate them)
3. Silence of the right length (captions still play, video still renders)

Every provider returns a mono 24 kHz WAV path, its duration, and (start, end) per word.
"""

import html
import logging
import os
import subprocess
import wave

import media

log = logging.getLogger("tts")
SAMPLE_RATE = 24000
PROVIDER = os.environ.get("TTS_PROVIDER", "cloud")  # cloud | gtts | none
VOICE = os.environ.get("TTS_VOICE", "en-US-Neural2-J")
RATE = float(os.environ.get("TTS_RATE", "1.08"))
SILENT_WPS = 2.6


def _to_wav(src: str, dst: str) -> None:
    subprocess.run([media.ffmpeg(), "-y", "-loglevel", "error", "-i", src, "-ar", str(SAMPLE_RATE), "-ac", "1", dst], check=True)


def wav_duration(path: str) -> float:
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def write_silence(path: str, seconds: float) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b"\x00\x00" * int(seconds * SAMPLE_RATE))


def estimate_word_times(words: list[str], total: float, lead: float = 0.05) -> list[tuple[float, float]]:
    """Spread words over the clip in proportion to their length (plus a pause after punctuation)."""
    weights = [len(w) + 2 + (3 if w[-1:] in ".,!?;:" else 0) for w in words] or [1]
    span = max(total - lead * 2, 0.1)
    unit = span / sum(weights)
    out, t = [], lead
    for wt in weights:
        out.append((round(t, 3), round(t + wt * unit, 3)))
        t += wt * unit
    return out


def _cloud(text: str, words: list[str], mp3: str) -> list[tuple[float, float]] | None:
    from google.cloud import texttospeech_v1beta1 as tts

    client = tts.TextToSpeechClient()
    ssml = "<speak>" + " ".join(f'<mark name="w{i}"/>{html.escape(w)}' for i, w in enumerate(words)) + f'<mark name="w{len(words)}"/></speak>'
    resp = client.synthesize_speech(
        request=tts.SynthesizeSpeechRequest(
            input=tts.SynthesisInput(ssml=ssml),
            voice=tts.VoiceSelectionParams(language_code=VOICE[:5], name=VOICE),
            audio_config=tts.AudioConfig(audio_encoding=tts.AudioEncoding.MP3, speaking_rate=RATE),
            enable_time_pointing=[tts.SynthesizeSpeechRequest.TimepointType.SSML_MARK],
        ),
        timeout=20,
    )
    with open(mp3, "wb") as f:
        f.write(resp.audio_content)
    marks = {tp.mark_name: tp.time_seconds for tp in resp.timepoints}
    if len(marks) < len(words):
        return None
    starts = [marks[f"w{i}"] for i in range(len(words))]
    ends = starts[1:] + [marks.get(f"w{len(words)}", starts[-1] + 0.4)]
    return list(zip(starts, ends))


def _gtts(text: str, mp3: str) -> None:
    from gtts import gTTS

    gTTS(text=text, lang="en", tld="com", timeout=15).save(mp3)


def synthesize(text: str, out_dir: str, name: str) -> dict:
    words = text.split()
    wav = os.path.join(out_dir, f"{name}.wav")
    mp3 = os.path.join(out_dir, f"{name}.mp3")
    chain = {"cloud": ["cloud", "gtts", "none"], "gtts": ["gtts", "none"]}.get(PROVIDER, ["none"])
    for provider in chain:
        try:
            times = None
            if provider == "cloud":
                times = _cloud(text, words, mp3)
            elif provider == "gtts":
                _gtts(text, mp3)
            else:
                write_silence(wav, max(len(words) / SILENT_WPS, 1.5))
            if provider != "none":
                _to_wav(mp3, wav)
            dur = wav_duration(wav)
            return {"wav": wav, "duration": dur, "words": words,
                    "times": times or estimate_word_times(words, dur), "provider": provider}
        except Exception as e:
            log.warning("TTS provider %s failed: %s", provider, e)
    raise RuntimeError("Even silent narration failed")
