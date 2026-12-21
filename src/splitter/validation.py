"""Checks on everything a person types into the app, before anything runs."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlparse

MAX_THEMES = 10
TITLE_MAX = 80
DESCRIPTION_MAX = 300
BASE_NAME_MAX = 40

# Spotify IDs are 22 characters of base62.
_ID_RE = re.compile(r"^[A-Za-z0-9]{22}$")
_URI_RE = re.compile(r"^spotify:playlist:([A-Za-z0-9]{22})$")


class ValidationError(ValueError):
    """Raised with a message that is safe and useful to show the person."""


def parse_playlist_id(text: str) -> str:
    """Accept a playlist link, a spotify:playlist: URI or a bare ID; return the ID."""
    value = (text or "").strip()
    if not value:
        raise ValidationError("Paste a playlist link or pick a playlist.")
    if len(value) > 300:
        raise ValidationError("That's too long to be a Spotify playlist link.")
    if _ID_RE.match(value):
        return value
    m = _URI_RE.match(value)
    if m:
        return m.group(1)
    parsed = urlparse(value)
    if parsed.scheme == "https" and parsed.hostname == "open.spotify.com":
        parts = [p for p in parsed.path.split("/") if p]
        # Links can carry a locale segment, e.g. /intl-de/playlist/<id>.
        if parts and parts[0].startswith("intl-"):
            parts = parts[1:]
        if len(parts) == 2 and parts[0] == "playlist" and _ID_RE.match(parts[1]):
            return parts[1]
    raise ValidationError(
        "That doesn't look like a Spotify playlist. Use a link like "
        "https://open.spotify.com/playlist/<id>, a spotify:playlist:<id> URI, or the 22-character ID."
    )


def clean_text(value: object, limit: int) -> str:
    """Trim, drop control and format characters, collapse whitespace, and cap the length."""
    text = "" if value is None else str(value)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in " \t\n")
    text = " ".join(text.split())
    return text[:limit] if len(text) > limit else text


@dataclass(frozen=True)
class Theme:
    title: str
    description: str

    @property
    def prompt_text(self) -> str:
        return f"{self.title}: {self.description}" if self.description else self.title


def validate_themes(rows: list[dict]) -> tuple[list[Theme], list[str]]:
    """Turn raw table rows into themes. Returns (themes, errors); errors is empty when valid.

    Blank rows are skipped. Titles must be unique (case-insensitive), because each
    theme becomes a playlist name.
    """
    themes: list[Theme] = []
    errors: list[str] = []
    seen: set[str] = set()
    for n, row in enumerate(rows, 1):
        raw_title = row.get("title") if isinstance(row, dict) else None
        raw_desc = row.get("description") if isinstance(row, dict) else None
        title_in = "" if raw_title is None else str(raw_title)
        desc_in = "" if raw_desc is None else str(raw_desc)
        title = clean_text(title_in, 10_000)
        desc = clean_text(desc_in, 10_000)
        if not title and not desc:
            continue
        if not title:
            errors.append(f"Row {n}: add a title (it becomes the playlist name).")
            continue
        if len(title) > TITLE_MAX:
            errors.append(f"Row {n}: keep the title under {TITLE_MAX} characters.")
            continue
        if len(desc) > DESCRIPTION_MAX:
            errors.append(f"Row {n}: keep the description under {DESCRIPTION_MAX} characters.")
            continue
        key = title.casefold()
        if key in seen:
            errors.append(f"Row {n}: '{title}' is already used. Each theme needs its own title.")
            continue
        seen.add(key)
        themes.append(Theme(title=title, description=desc))
    if not themes and not errors:
        errors.append("Add at least one theme.")
    if len(themes) > MAX_THEMES:
        errors.append(f"Use at most {MAX_THEMES} themes (you have {len(themes)}).")
    return themes, errors


def clean_base_name(value: str) -> str:
    return clean_text(value, BASE_NAME_MAX)
