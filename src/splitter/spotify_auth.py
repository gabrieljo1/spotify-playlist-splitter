"""Spotify login with the Authorization Code + PKCE flow.

PKCE needs only the client ID, so no client secret has to sit on disk. The login runs
in the system browser and Spotify redirects to a one-shot listener on 127.0.0.1:8080
(spotipy binds it to the loopback address only). The token cache is a git-ignored file
in the project folder.
"""

from __future__ import annotations

import secrets

import spotipy
from spotipy.cache_handler import CacheFileHandler
from spotipy.oauth2 import SpotifyPKCE

from .config import REDIRECT_URI, SCOPES, Settings


def make_client(settings: Settings, open_browser: bool = True) -> spotipy.Spotify:
    if not settings.spotify_client_id:
        raise ValueError("Set SPOTIFY_CLIENT_ID in .env first (see .env.example).")
    auth = SpotifyPKCE(
        client_id=settings.spotify_client_id,
        redirect_uri=REDIRECT_URI,
        scope=SCOPES,
        state=secrets.token_urlsafe(16),  # checked on the way back, against forged redirects
        cache_handler=CacheFileHandler(cache_path=str(settings.token_cache_path)),
        open_browser=open_browser,
        requests_timeout=15,
    )
    return spotipy.Spotify(auth_manager=auth, requests_timeout=15, retries=3)


def has_cached_login(settings: Settings) -> bool:
    return settings.token_cache_path.exists()


def forget_login(settings: Settings) -> None:
    """Sign out locally by deleting the token cache."""
    try:
        settings.token_cache_path.unlink()
    except FileNotFoundError:
        pass
