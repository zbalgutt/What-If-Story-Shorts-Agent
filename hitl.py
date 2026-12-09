"""Human-in-the-loop approval tokens.

The server is stateless (Cloud Run can send each request to a different instance), so each
stage hands the browser an HMAC-signed token over exactly what it produced. The next stage
only runs if the request carries that token, the human's explicit approval, and content that
matches the signature byte for byte. A client can't skip the approval step, or swap in an
unreviewed scenario or a hand-edited script that never went through the guardrails.
"""

import base64
import hashlib
import hmac
import json
import os
import time

# Fixed default so tokens work across Cloud Run instances and restarts with no env vars.
# Set APP_SECRET in production to make tokens unforgeable.
SECRET = os.environ.get("APP_SECRET") or "whatif-shorts-default-approval-secret"
TTL_S = 60 * 60 * 6


class ApprovalError(Exception):
    pass


def _norm(x):
    # Browsers turn 5.0 into 5 when they round-trip JSON, so compare all numbers as floats.
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    return x


def _canon(obj) -> bytes:
    return json.dumps(_norm(obj), sort_keys=True, separators=(",", ":")).encode()


def sign(kind: str, obj) -> str:
    exp = int(time.time()) + TTL_S
    digest = hashlib.sha256(_canon(obj)).hexdigest()
    msg = f"{kind}.{exp}.{digest}"
    mac = hmac.new(SECRET.encode(), msg.encode(), hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{msg}.{mac}".encode()).decode()


def verify(kind: str, obj, token: str) -> None:
    try:
        k, exp, digest, mac = base64.urlsafe_b64decode(token.encode()).decode().split(".")
    except Exception:
        raise ApprovalError("Malformed approval token.")
    good = hmac.new(SECRET.encode(), f"{k}.{exp}.{digest}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac, good) or k != kind:
        raise ApprovalError("Approval token is invalid. Start again from step 1.")
    if int(exp) < time.time():
        raise ApprovalError("Approval token expired. Start again from step 1.")
    if digest != hashlib.sha256(_canon(obj)).hexdigest():
        raise ApprovalError("This content was changed after it was reviewed.")
