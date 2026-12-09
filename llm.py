"""One place to configure the model and count tokens.

Set FAKE_LLM=1 to use the deterministic fake model in fakes.py (tests, evals, offline demo).
"""

import os
import logging
import threading

log = logging.getLogger("llm")

MODEL = os.environ.get("MODEL", "vertex_ai/gemini-3.5-flash-lite")
LOCATION = os.environ.get("VERTEX_LOCATION", "global")


class Usage:
    """Per-request token counter, passed through the whole run (RunContext-style state)."""

    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self._lock = threading.Lock()  # the fan-out agents add to it from several threads

    def add(self, resp):
        u = getattr(resp, "usage", None)
        with self._lock:
            if u:
                self.prompt_tokens += getattr(u, "prompt_tokens", 0) or 0
                self.completion_tokens += getattr(u, "completion_tokens", 0) or 0
            self.calls += 1

    def as_dict(self):
        return {
            "llm_calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


def fake_enabled() -> bool:
    return os.environ.get("FAKE_LLM", "") == "1"


def describe_error(e: Exception, limit: int = 600) -> str:
    return f"{type(e).__name__}: {str(e)[:limit]}"


def complete(messages, usage: Usage | None = None, **kwargs) -> str:
    """Return the text of one chat completion."""
    if fake_enabled():
        import fakes

        resp = fakes.fake_completion(messages, **kwargs)
    else:
        import litellm

        # Same call shape as the class example: model + vertex_location only, project comes
        # from the default credentials. Extra params are tried first and dropped if rejected.
        try:
            resp = litellm.completion(model=MODEL, vertex_location=LOCATION, messages=messages, **kwargs)
        except Exception as e:
            if not kwargs:
                raise
            log.warning("model call with %s failed (%s: %s); retrying plain", list(kwargs), type(e).__name__, str(e)[:300])
            resp = litellm.completion(model=MODEL, vertex_location=LOCATION, messages=messages)
    if usage is not None:
        usage.add(resp)
    return resp.choices[0].message.content or ""
