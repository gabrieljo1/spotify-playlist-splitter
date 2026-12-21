"""Demo mode: invented tracks and offline stand-ins, so the app can be shown and tested
with no keys and no network. Every name below is made up; none is a real song or artist.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from .core import Reporter, Track
from .validation import Theme

DEMO_PLAYLIST_NAME = "Demo library (invented tracks)"

# (title, artist, energy, valence, tags)
_DEMO_ROWS = [
    ("Neon Harbour", "The Paper Satellites", 0.45, 0.30, ["night", "drive", "synth", "melancholy"]),
    ("Glass Motorway", "Vela Static", 0.55, 0.35, ["night", "drive", "synth", "retro"]),
    ("Low Orbit Lullaby", "Lantern Weather", 0.20, 0.40, ["ambient", "calm", "night", "sleep"]),
    ("Sodium Lights", "The Paper Satellites", 0.50, 0.25, ["night", "synth", "moody", "drive"]),
    ("Afterhours in Leeds", "Copper Kites", 0.40, 0.30, ["night", "indie", "melancholy"]),
    ("Pulse Theory", "Hexagon Choir", 0.92, 0.65, ["workout", "electronic", "energetic", "dance"]),
    ("Concrete Sprint", "Brakefield", 0.95, 0.55, ["workout", "rock", "energetic", "aggressive"]),
    ("Red Line Runner", "Hexagon Choir", 0.88, 0.70, ["workout", "electronic", "upbeat", "running"]),
    ("Heavy Lifting", "Brakefield", 0.90, 0.40, ["workout", "rock", "aggressive", "gym"]),
    ("Kinetic", "Juno Park", 0.85, 0.80, ["workout", "pop", "upbeat", "dance"]),
    ("Sunday Porridge", "The Quiet Allotment", 0.15, 0.75, ["acoustic", "calm", "morning", "folk"]),
    ("Kettle Song", "The Quiet Allotment", 0.20, 0.80, ["acoustic", "morning", "happy", "folk"]),
    ("Window Seat", "Small Hours Club", 0.25, 0.60, ["acoustic", "chill", "rain", "study"]),
    ("Library Hours", "Lantern Weather", 0.15, 0.55, ["ambient", "study", "calm", "focus"]),
    ("Footnotes", "Small Hours Club", 0.20, 0.50, ["piano", "study", "focus", "calm"]),
    ("Confetti Weather", "Juno Park", 0.80, 0.95, ["pop", "happy", "party", "summer"]),
    ("Rooftop Fireworks", "Copper Kites", 0.78, 0.90, ["indie", "party", "summer", "upbeat"]),
    ("Disco Biscuit Tin", "Hexagon Choir", 0.82, 0.88, ["dance", "party", "fun", "disco"]),
    ("Grey Tuesday", "Vela Static", 0.30, 0.15, ["sad", "rain", "synth", "melancholy"]),
    ("Unsent Letters", "Copper Kites", 0.28, 0.12, ["sad", "indie", "melancholy", "acoustic"]),
    ("Static on the Line", "Brakefield", 0.60, 0.20, ["rock", "dark", "moody"]),
    ("Tidal Clock", "Lantern Weather", 0.18, 0.45, ["ambient", "sleep", "calm", "ocean"]),
    ("Paper Planes Home", "Juno Park", 0.60, 0.85, ["pop", "happy", "summer", "road trip"]),
    ("Motorway Services at 3am", "The Paper Satellites", 0.35, 0.35, ["night", "drive", "lofi"]),
]

DEMO_THEMES = [
    {"title": "Late-night drive", "description": "synth, night, melancholy, driving after midnight"},
    {"title": "Gym", "description": "energetic workout, aggressive, running, gym"},
    {"title": "Study focus", "description": "calm study music, piano, ambient, focus"},
]


def demo_tracks() -> list[Track]:
    tracks = []
    for n, (name, artist, energy, valence, tags) in enumerate(_DEMO_ROWS):
        tid = f"demo{n:018d}"  # 22 characters, clearly not a real Spotify ID
        tracks.append(
            Track(
                uri=f"spotify:track:{tid}",
                id=tid,
                name=name,
                artist_names=[artist],
                duration_ms=180_000 + 7_000 * n,
                energy=energy,
                valence=valence,
                tags=list(tags),
            )
        )
    return tracks


_WORD_RE = re.compile(r"[a-z]+")


class HashEmbedder:
    """Bag-of-words vectors from hashed words: deterministic, offline, good enough to
    show the shortlist step working on the demo data. Not a real embedding model."""

    cache_key = None
    dims = 256

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims))
        for i, text in enumerate(texts):
            for word in _WORD_RE.findall(text.lower()):
                h = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big")
                out[i, h % self.dims] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class DemoClassifier:
    """Stands in for the LLM: keeps a candidate if one of its tags appears in the theme."""

    def classify(self, theme: Theme, candidates: list[Track], reporter: Reporter) -> list[Track]:
        words = set(_WORD_RE.findall(theme.prompt_text.lower()))
        return [t for t in candidates if words & set(" ".join(t.tags).split())]


class DemoWriter:
    """Pretends to create playlists. Nothing leaves the machine."""

    def __init__(self):
        self.created: list[tuple[str, list[str]]] = []

    def create_private_playlist(self, name: str) -> dict:
        pid = f"demo-playlist-{len(self.created) + 1}"
        self.created.append((name, []))
        return {"id": pid, "external_urls": {}}

    def add_tracks(self, playlist_id: str, uris: list[str]) -> None:
        self.created[-1][1].extend(uris)
