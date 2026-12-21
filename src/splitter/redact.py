"""Strip secrets out of any text before it is shown on screen or printed.

Why: `requests` puts the full URL, query string included, into HTTPError messages.
Last.fm takes its key as `api_key=...` in the query string, so a 4xx from Last.fm
would otherwise print the key.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

MASK = "[redacted]"

# Query-string or form parameters whose value is a credential.
_PARAM_RE = re.compile(
    r"(?i)\b(api_key|apikey|key|token|access_token|refresh_token|client_secret|code|code_verifier)=([^&\s\"']+)"
)
# "Bearer <token>" in a header dump.
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]+=*")
# Common provider key shapes, as a backstop for keys the process doesn't know about.
_KEY_SHAPES_RE = re.compile(r"\b(gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_\-]{20,})\b")


def redact(text: object, secrets: Iterable[str] = ()) -> str:
    out = str(text)
    # Longest first, so a secret that contains another is masked whole.
    for secret in sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True):
        out = out.replace(secret, MASK)
    out = _PARAM_RE.sub(lambda m: f"{m.group(1)}={MASK}", out)
    out = _BEARER_RE.sub(f"Bearer {MASK}", out)
    out = _KEY_SHAPES_RE.sub(MASK, out)
    return out
