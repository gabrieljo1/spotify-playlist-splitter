"""Settings, read from environment variables (and a git-ignored .env file).

Secrets are never hard-coded here. The GUI only ever shows whether a key is set,
never its value.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Project root: the folder that holds src/. Caches and the Spotify token cache live
# here (or in SPLITTER_DATA_DIR), so the working directory doesn't matter.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

# Spotify only allows plain HTTP redirects on loopback IP literals, not "localhost".
REDIRECT_URI = "http://127.0.0.1:8080/callback"

# Least privilege: read the user's playlists, write private playlists only.
SCOPES = "playlist-read-private playlist-read-collaborative playlist-modify-private"

# Keys the app knows about, with what each one is for.
KEY_NAMES = {
    "SPOTIFY_CLIENT_ID": "Spotify login (required for real runs)",
    "GROQ_API_KEY": "LLM yes/no check (required for real runs)",
    "LASTFM_API_KEY": "Last.fm tag fallback (optional)",
    "FREQBLOG_API_KEY": "FreqBlog audio-feature fallback (optional)",
    "OPENAI_API_KEY": "OpenAI embeddings (optional, paid; local is the default)",
}


def _is_real(value: str) -> bool:
    """A key counts as set only if it's non-empty and not the .env.example placeholder."""
    value = value.strip()
    return bool(value) and not value.upper().startswith("YOUR_")


def _env(name: str) -> str:
    value = os.getenv(name, "")
    return value.strip() if _is_real(value) else ""


@dataclass(frozen=True)
class Settings:
    spotify_client_id: str = ""
    groq_api_key: str = ""
    lastfm_api_key: str = ""
    freqblog_api_key: str = ""
    openai_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    embedding_backend: str = "local"  # "local" or "openai"
    local_embed_model: str = "all-MiniLM-L6-v2"
    sigma_multiplier: float = 0.75
    min_candidates_per_theme: int = 15
    data_dir: Path = field(default=PROJECT_ROOT)

    @property
    def feature_cache_path(self) -> Path:
        return self.data_dir / "feature_cache.json"

    @property
    def embed_cache_path(self) -> Path:
        return self.data_dir / "embedding_cache.json"

    @property
    def token_cache_path(self) -> Path:
        return self.data_dir / ".spotify_cache"

    def secret_values(self) -> list[str]:
        """Every secret this process holds, for the redactor."""
        values = [
            self.spotify_client_id,
            self.groq_api_key,
            self.lastfm_api_key,
            self.freqblog_api_key,
            self.openai_api_key,
        ]
        return [v for v in values if v]


def load_settings() -> Settings:
    data_dir = Path(os.getenv("SPLITTER_DATA_DIR") or PROJECT_ROOT)
    return Settings(
        spotify_client_id=_env("SPOTIFY_CLIENT_ID"),
        groq_api_key=_env("GROQ_API_KEY"),
        lastfm_api_key=_env("LASTFM_API_KEY"),
        freqblog_api_key=_env("FREQBLOG_API_KEY"),
        openai_api_key=_env("OPENAI_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b",
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "local").strip() or "local",
        data_dir=data_dir,
    )


def key_status() -> dict[str, bool]:
    """{key name: is it set}. Values are never returned."""
    return {name: bool(_env(name)) for name in KEY_NAMES}
