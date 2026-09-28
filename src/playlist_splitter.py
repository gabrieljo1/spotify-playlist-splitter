"""
Spotify mega-playlist splitter — hybrid embedding + LLM edition.

Flow:
  1. Authenticate (OAuth Authorization Code flow)
  2. Pull every track from the source playlist (paginated)
  3. Get audio features (energy/valence) per track — cache -> ReccoBeats -> FreqBlog -> Last.fm
  4. Prompt the user for up to 10 playlist themes (title + free-text description)
  5. Embed every track once (local sentence-transformers OR OpenAI — configurable, cached)
  6. Per theme: compute cosine similarity to all tracks, adaptively threshold
     (mean + k*std of that theme's own similarity distribution) to get a candidate
     shortlist, then send ONLY the candidates to Groq for final yes/no confirmation.
  7. Create one playlist per non-empty theme and populate it

Requires: pip install spotipy requests numpy
          + EITHER: pip install sentence-transformers  (local backend)
          + OR: an OpenAI API key                       (openai backend)
"""

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import requests
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# 0. Credentials — copy .env.example to .env and fill in your keys
# ---------------------------------------------------------------------------
SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET", "")

FREQBLOG_API_KEY = os.getenv("FREQBLOG_API_KEY", "")   # freqblog.com — free tier, no card needed to start
LASTFM_API_KEY = os.getenv("LASTFM_API_KEY", "")       # last.fm/api — free, no login flow
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")           # console.groq.com — free tier available
GROQ_MODEL = "openai/gpt-oss-120b"       # Groq's current high-reasoning model (Aug 2026 lineup)

# Embedding backend — switch any time, each backend caches separately so switching
# doesn't lose the other's cached work.
EMBEDDING_BACKEND = "local"              # "local" or "openai"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")  # only needed if EMBEDDING_BACKEND = "openai"
LOCAL_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Pre-filter tuning — see conversation notes: adaptive per-theme threshold
# (mean + k*std of that theme's own similarity distribution), not a fixed number.
SIGMA_MULTIPLIER = 0.75      # higher = stricter shortlist, fewer candidates reach Groq
MIN_CANDIDATES_PER_THEME = 15  # floor so a narrow/unusual theme still gets checked

CACHE_PATH = "feature_cache.json"
EMBED_CACHE_PATH = "embedding_cache.json"

# ---------------------------------------------------------------------------
# 1. Auth
# ---------------------------------------------------------------------------
SCOPES = "playlist-read-private playlist-modify-private playlist-modify-public"

def get_client() -> spotipy.Spotify:
    auth_manager = SpotifyOAuth(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET,
        redirect_uri="http://127.0.0.1:8080/callback",
        scope=SCOPES,
        cache_path=".spotify_cache",
    )
    return spotipy.Spotify(auth_manager=auth_manager)


# ---------------------------------------------------------------------------
# 2. Fetch every track from the source playlist
# ---------------------------------------------------------------------------
@dataclass
class Track:
    uri: str
    id: str
    name: str
    artist_ids: list = field(default_factory=list)
    artist_names: list = field(default_factory=list)
    duration_ms: int = 0
    release_year: int | None = None
    is_local: bool = False
    energy: float | None = None
    valence: float | None = None


def fetch_playlist_tracks(sp: spotipy.Spotify, playlist_id: str) -> list[Track]:
    tracks: list[Track] = []
    results = sp.playlist_items(
        playlist_id,
        fields="items(item(id,uri,name,duration_ms,is_local,type,artists(id,name),album(release_date))),next",
        additional_types=["track"],
    )
    while results:
        for pitem in results["items"]:
            t = pitem.get("item")
            if not t or t.get("type") != "track":
                continue
            if t.get("is_local"):
                tracks.append(Track(uri="", id="", name=t["name"], is_local=True))
                continue
            year = None
            rd = (t.get("album") or {}).get("release_date")
            if rd:
                year = int(rd[:4])
            tracks.append(Track(
                uri=t["uri"],
                id=t["id"],
                name=t["name"],
                artist_ids=[a["id"] for a in t["artists"]],
                artist_names=[a["name"] for a in t["artists"]],
                duration_ms=t["duration_ms"],
                release_year=year,
            ))
        results = sp.next(results) if results.get("next") else None
    return tracks


# ---------------------------------------------------------------------------
# 3. Audio feature fetching (cache -> ReccoBeats -> FreqBlog -> Last.fm)
# ---------------------------------------------------------------------------

def load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f)


def fetch_reccobeats_batch(spotify_ids: list[str]) -> dict[str, dict]:
    out = {}
    try:
        resp = requests.get(
            "https://api.reccobeats.com/v1/track",
            params={"ids": ",".join(spotify_ids)},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        items = data.get("content", data) if isinstance(data, dict) else data
        recco_to_spotify = {}
        for track in items if isinstance(items, list) else items.get("content", []):
            recco_id = track.get("id")
            href = track.get("href", "")
            spotify_id = href.rstrip("/").split("/")[-1] if href else None
            if recco_id and spotify_id:
                recco_to_spotify[recco_id] = spotify_id

        if not recco_to_spotify:
            return {}

        feat_resp = requests.get(
            "https://api.reccobeats.com/v1/audio-features",
            params={"ids": ",".join(recco_to_spotify.keys())},
            timeout=15,
        )
        feat_resp.raise_for_status()
        feat_data = feat_resp.json()
        feat_items = feat_data.get("content", feat_data) if isinstance(feat_data, dict) else feat_data

        for feat in feat_items if isinstance(feat_items, list) else []:
            rid = feat.get("id")
            sid = recco_to_spotify.get(rid)
            if sid and feat.get("energy") is not None and feat.get("valence") is not None:
                out[sid] = {"energy": feat["energy"], "valence": feat["valence"], "tempo": feat.get("tempo")}
        return out
    except Exception as e:
        print(f"  [ReccoBeats batch failed: {e} — will fall back to FreqBlog for these]")
        return {}


def fetch_freqblog_features(spotify_id: str) -> dict | None:
    if not FREQBLOG_API_KEY or FREQBLOG_API_KEY == "YOUR_FREQBLOG_KEY":
        return None
    try:
        resp = requests.get(
            f"https://api.freqblog.com/v1/audio-features/{spotify_id}",
            headers={"X-Api-Key": FREQBLOG_API_KEY},
            timeout=15,
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        if data.get("energy") is not None and data.get("valence") is not None:
            return {"energy": data["energy"], "valence": data["valence"], "tempo": data.get("tempo")}
        return None
    except Exception as e:
        print(f"  [FreqBlog lookup failed for {spotify_id}: {e}]")
        return None


TAG_TO_VIBE = {
    "aggressive": (0.9, 0.2), "angry": (0.85, 0.15), "energetic": (0.85, 0.6),
    "happy": (0.6, 0.9), "upbeat": (0.75, 0.8), "party": (0.85, 0.75),
    "dance": (0.8, 0.7), "fun": (0.65, 0.8),
    "chill": (0.25, 0.6), "mellow": (0.2, 0.55), "relaxing": (0.15, 0.6),
    "calm": (0.15, 0.55), "sad": (0.3, 0.15), "melancholy": (0.25, 0.2),
    "dark": (0.4, 0.15), "moody": (0.35, 0.25), "romantic": (0.4, 0.7),
}


def fetch_lastfm_vibe(artist_name: str, track_name: str) -> dict | None:
    if not LASTFM_API_KEY or LASTFM_API_KEY == "YOUR_LASTFM_KEY":
        return None
    if not artist_name or not track_name:
        return None
    try:
        resp = requests.get(
            "http://ws.audioscrobbler.com/2.0/",
            params={
                "method": "track.gettoptags",
                "artist": artist_name,
                "track": track_name,
                "api_key": LASTFM_API_KEY,
                "format": "json",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        tags = [t["name"].lower() for t in data.get("toptags", {}).get("tag", [])]
        matched = [TAG_TO_VIBE[t] for t in tags if t in TAG_TO_VIBE]
        if not matched:
            return None
        avg_energy = sum(m[0] for m in matched) / len(matched)
        avg_valence = sum(m[1] for m in matched) / len(matched)
        return {"energy": avg_energy, "valence": avg_valence, "tempo": None}
    except Exception as e:
        print(f"  [Last.fm lookup failed for {artist_name} - {track_name}: {e}]")
        return None


def enrich_tracks_with_vibe(tracks: list[Track]):
    cache = load_cache()
    real_tracks = [t for t in tracks if not t.is_local]

    to_fetch = []
    for t in real_tracks:
        cached = cache.get(t.id)
        if cached and cached.get("energy") is not None and cached.get("valence") is not None:
            t.energy, t.valence = cached["energy"], cached["valence"]
        else:
            to_fetch.append(t)

    print(f"{len(real_tracks) - len(to_fetch)} tracks already cached, {len(to_fetch)} to fetch.")

    BATCH = 40
    for i in range(0, len(to_fetch), BATCH):
        batch = to_fetch[i:i + BATCH]
        results = fetch_reccobeats_batch([t.id for t in batch])
        for t in batch:
            if t.id in results:
                t.energy, t.valence = results[t.id]["energy"], results[t.id]["valence"]
                cache[t.id] = {"energy": t.energy, "valence": t.valence}
        print(f"  ReccoBeats: {i + len(batch)}/{len(to_fetch)} attempted")
        save_cache(cache)

    still_missing = [t for t in to_fetch if t.energy is None]

    for i, t in enumerate(still_missing, 1):
        result = fetch_freqblog_features(t.id)
        if result:
            t.energy, t.valence = result["energy"], result["valence"]
            cache[t.id] = {"energy": t.energy, "valence": t.valence}
        if i % 50 == 0:
            print(f"  FreqBlog fallback: {i}/{len(still_missing)}")
            save_cache(cache)
    save_cache(cache)

    still_missing = [t for t in still_missing if t.energy is None]

    for i, t in enumerate(still_missing, 1):
        artist = t.artist_names[0] if t.artist_names else ""
        result = fetch_lastfm_vibe(artist, t.name)
        if result:
            t.energy, t.valence = result["energy"], result["valence"]
            cache[t.id] = {"energy": t.energy, "valence": t.valence}
        if i % 50 == 0:
            print(f"  Last.fm fallback: {i}/{len(still_missing)}")
            save_cache(cache)
    save_cache(cache)

    final_missing = sum(1 for t in real_tracks if t.energy is None)
    print(f"Done fetching vibe data. {final_missing} tracks have no energy/valence "
          f"(still usable — the embedding text just omits those numbers).")


# ---------------------------------------------------------------------------
# 4. Embeddings — local (sentence-transformers) or OpenAI, cached, swappable
# ---------------------------------------------------------------------------

_local_model = None

def _get_local_model():
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        print(f"Loading local embedding model ({LOCAL_EMBED_MODEL_NAME})... "
              f"(first run downloads it, ~90MB)")
        _local_model = SentenceTransformer(LOCAL_EMBED_MODEL_NAME)
    return _local_model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Returns L2-normalized embedding vectors — normalized so a plain dot product
    IS the cosine similarity, for both backends."""
    if EMBEDDING_BACKEND == "local":
        model = _get_local_model()
        vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return [v.tolist() for v in vectors]
    elif EMBEDDING_BACKEND == "openai":
        if not OPENAI_API_KEY or OPENAI_API_KEY == "YOUR_OPENAI_KEY":
            raise ValueError("Set OPENAI_API_KEY to use the openai embedding backend.")
        all_vectors = []
        for i in range(0, len(texts), 100):
            batch = texts[i:i + 100]
            resp = requests.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
                json={"model": "text-embedding-3-small", "input": batch},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            all_vectors.extend([d["embedding"] for d in data])
        arr = np.array(all_vectors)
        arr = arr / np.linalg.norm(arr, axis=1, keepdims=True)
        return arr.tolist()
    else:
        raise ValueError(f"Unknown EMBEDDING_BACKEND: {EMBEDDING_BACKEND}")


def track_embedding_text(t: Track) -> str:
    artists = ", ".join(t.artist_names) or "Unknown artist"
    energy = f"{t.energy:.2f}" if t.energy is not None else "unknown"
    valence = f"{t.valence:.2f}" if t.valence is not None else "unknown"
    return f'"{t.name}" by {artists}. Energy: {energy}, valence: {valence}.'


def load_embed_cache() -> dict:
    if os.path.exists(EMBED_CACHE_PATH):
        with open(EMBED_CACHE_PATH, "r") as f:
            return json.load(f)
    return {}


def save_embed_cache(cache: dict):
    with open(EMBED_CACHE_PATH, "w") as f:
        json.dump(cache, f)


def get_track_embeddings(tracks: list[Track]) -> dict[str, list[float]]:
    """Returns {track_id: embedding_vector}. Cached per-backend, so switching
    EMBEDDING_BACKEND doesn't lose or corrupt the other backend's cached work."""
    cache = load_embed_cache()
    backend_cache = cache.setdefault(EMBEDDING_BACKEND, {})
    real_tracks = [t for t in tracks if not t.is_local]

    to_embed = [t for t in real_tracks if t.id not in backend_cache]
    print(f"Embeddings ({EMBEDDING_BACKEND}): {len(real_tracks) - len(to_embed)} cached, "
          f"{len(to_embed)} to compute.")

    BATCH = 200
    for i in range(0, len(to_embed), BATCH):
        batch = to_embed[i:i + BATCH]
        texts = [track_embedding_text(t) for t in batch]
        vectors = embed_texts(texts)
        for t, v in zip(batch, vectors):
            backend_cache[t.id] = v
        save_embed_cache(cache)
        print(f"  ...{min(i + BATCH, len(to_embed))}/{len(to_embed)} embedded")

    return {t.id: backend_cache[t.id] for t in real_tracks}


# ---------------------------------------------------------------------------
# 5. Custom themes: collect from user, pre-filter by similarity, confirm via Groq
# ---------------------------------------------------------------------------

def collect_themes() -> list[dict]:
    print("\nEnter up to 10 playlist themes. For each, give a title and a short description")
    print("(genre, mood, activity — whatever defines it for you).")
    print("Press Enter with a blank title when you're done (minimum 1 theme).\n")
    themes = []
    while len(themes) < 10:
        title = input(f"Theme {len(themes) + 1} title (blank to finish): ").strip()
        if not title:
            break
        description = input(f"  Description for '{title}': ").strip()
        themes.append({"title": title, "description": description})
    if not themes:
        raise ValueError("No themes entered — need at least one.")
    return themes


def prefilter_candidates_by_theme(
    tracks: list[Track], themes: list[dict], track_embeds: dict[str, list[float]]
) -> dict[int, list[Track]]:
    """For each theme, adaptively threshold at mean + SIGMA_MULTIPLIER*std of THAT
    theme's own similarity distribution — not a fixed absolute cosine number, since
    that varies by embedding model and doesn't transfer between themes."""
    real_tracks = [t for t in tracks if not t.is_local and t.id in track_embeds]
    matrix = np.array([track_embeds[t.id] for t in real_tracks])  # already L2-normalized

    theme_texts = [f"{t['title']}: {t['description']}" for t in themes]
    theme_vectors = np.array(embed_texts(theme_texts))

    print("\nPre-filtering candidates per theme (adaptive threshold):")
    candidates: dict[int, list[Track]] = {}
    for ti, theme_vec in enumerate(theme_vectors):
        sims = matrix @ theme_vec  # cosine similarity, both sides normalized
        mu, sigma = float(sims.mean()), float(sims.std())
        threshold = mu + SIGMA_MULTIPLIER * sigma
        idx_above = np.where(sims >= threshold)[0]
        if len(idx_above) < MIN_CANDIDATES_PER_THEME:
            idx_above = np.argsort(sims)[::-1][:MIN_CANDIDATES_PER_THEME]
        candidates[ti] = [real_tracks[i] for i in idx_above]
        print(f"  '{themes[ti]['title']}': threshold={threshold:.3f} "
              f"(mean={mu:.3f}, std={sigma:.3f}) -> {len(candidates[ti])} candidates")
    return candidates


def classify_candidates_for_theme(theme: dict, candidates: list[Track], batch_size: int = 25) -> list[Track]:
    """Sends only the pre-filtered shortlist to Groq for a final yes/no per track."""
    confirmed = []
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        track_lines = []
        for j, t in enumerate(batch, 1):
            artists = ", ".join(t.artist_names) or "Unknown artist"
            energy = f"{t.energy:.2f}" if t.energy is not None else "unknown"
            valence = f"{t.valence:.2f}" if t.valence is not None else "unknown"
            track_lines.append(f'{j}. "{t.name}" by {artists} (energy={energy}, valence={valence})')
        tracks_block = "\n".join(track_lines)

        system_prompt = (
            "You are checking which songs genuinely fit ONE specific playlist theme. These tracks "
            "were pre-selected as plausible candidates by a similarity search, but some will be false "
            "positives — your job is to confirm or reject each one. Use your own knowledge of the "
            "artist/song plus the energy/valence numbers (0-1 scale; higher energy = more intense, "
            "higher valence = more positive mood; 'unknown' = no data). "
            'Respond with ONLY a JSON array of the track numbers that genuinely fit, e.g. [1,3,4,7]. '
            "Leave out anything that doesn't really fit — don't force matches. No other text."
        )
        user_prompt = f"THEME: {theme['title']}: {theme['description']}\n\nCANDIDATE TRACKS:\n{tracks_block}"

        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
            },
            timeout=60,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.lower().startswith("json"):
                content = content[4:]
        try:
            fit_indices = json.loads(content)
        except json.JSONDecodeError:
            print(f"  [Warning: couldn't parse response for '{theme['title']}' batch — skipping it]")
            continue
        for idx in fit_indices:
            try:
                j = int(idx) - 1
            except (ValueError, TypeError):
                continue
            if 0 <= j < len(batch):
                confirmed.append(batch[j])
    return confirmed


def group_by_themes(
    tracks: list[Track], themes: list[dict], track_embeds: dict[str, list[float]]
) -> dict[str, list[Track]]:
    candidates_by_theme = prefilter_candidates_by_theme(tracks, themes, track_embeds)
    real_track_count = len([t for t in tracks if not t.is_local])
    total_checks = sum(len(v) for v in candidates_by_theme.values())
    exhaustive_checks = len(themes) * real_track_count
    print(f"\nGroq will do {total_checks} theme-track checks "
          f"(vs {exhaustive_checks} for a full exhaustive pass — "
          f"{100 * (1 - total_checks / exhaustive_checks):.0f}% fewer).")

    buckets: dict[str, list[Track]] = {}
    for ti, theme in enumerate(themes):
        candidates = candidates_by_theme[ti]
        confirmed = classify_candidates_for_theme(theme, candidates)
        buckets[theme["title"]] = confirmed
        print(f"  '{theme['title']}': {len(confirmed)}/{len(candidates)} candidates confirmed")

    return {k: v for k, v in buckets.items() if v}


# ---------------------------------------------------------------------------
# 6. Create the resulting playlists
# ---------------------------------------------------------------------------
# spotipy's built-in user_playlist_create()/playlist_add_items() may still target
# endpoints Spotify removed in the Feb 2026 migration. We call the confirmed-current
# endpoints directly instead.

def _bearer_headers(sp: spotipy.Spotify) -> dict:
    try:
        token = sp.auth_manager.get_access_token(as_dict=False)
    except TypeError:
        token_info = sp.auth_manager.get_access_token()
        token = token_info["access_token"] if isinstance(token_info, dict) else token_info
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def create_playlist_direct(sp: spotipy.Spotify, name: str, public: bool = False) -> dict:
    resp = requests.post(
        "https://api.spotify.com/v1/me/playlists",
        headers=_bearer_headers(sp),
        json={"name": name, "public": public},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def add_items_direct(sp: spotipy.Spotify, playlist_id: str, uris: list[str]):
    headers = _bearer_headers(sp)
    for i in range(0, len(uris), 100):
        resp = requests.post(
            f"https://api.spotify.com/v1/playlists/{playlist_id}/items",
            headers=headers,
            json={"uris": uris[i:i + 100]},
            timeout=15,
        )
        resp.raise_for_status()


def create_playlists(sp: spotipy.Spotify, user_id: str, groups: dict[str, list[Track]], base_name: str | None = None):
    for name, group_tracks in groups.items():
        uris = [t.uri for t in group_tracks if not t.is_local and t.uri]
        if not uris:
            continue
        playlist_name = f"{base_name} — {name}" if base_name else name
        playlist = create_playlist_direct(sp, playlist_name, public=False)
        add_items_direct(sp, playlist["id"], uris)
        print(f"Created '{playlist_name}' with {len(uris)} tracks")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sp = get_client()
    me = sp.current_user()["id"]

    SOURCE_PLAYLIST_ID = "https://open.spotify.com/playlist/YOUR_PLAYLIST_ID_HERE"
    tracks = fetch_playlist_tracks(sp, SOURCE_PLAYLIST_ID)
    print(f"Fetched {len(tracks)} tracks "
          f"({sum(t.duration_ms for t in tracks) / 3600000:.1f} hours)")

    enrich_tracks_with_vibe(tracks)
    track_embeds = get_track_embeddings(tracks)

    themes = collect_themes()
    groups = group_by_themes(tracks, themes, track_embeds)

    for name, g in groups.items():
        hours = sum(t.duration_ms for t in g) / 3600000
        print(f"  {name}: {len(g)} tracks, {hours:.1f} hours")

    answer = input("\nBucket sizes look good? Type 'yes' to create these playlists, anything else to abort: ")
    if answer.strip().lower() != "yes":
        print("Aborted — no playlists were created.")
    else:
        create_playlists(sp, me, groups)