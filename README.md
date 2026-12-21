# Spotify Playlist Splitter

Splits a large Spotify playlist into themed sub-playlists using sentence embeddings and LLM confirmation — describe the vibe in plain English, get back a playlist.

## The problem

A single 1,000-track "liked songs" playlist is useless for anything other than shuffle. Manually curating sub-playlists takes hours. This tool asks you to describe up to 10 themes (e.g. "late-night drive, melancholy synth") and splits the source playlist into one playlist per theme automatically.

## How it works

```mermaid
flowchart TD
    A[Spotify playlist] --> B[Fetch all tracks]
    B --> C[Audio features per track]
    C --> D{Cache hit?}
    D -- yes --> E[Use cached energy/valence]
    D -- no --> F[ReccoBeats API batch]
    F -- miss --> G[FreqBlog API]
    G -- miss --> H[Last.fm tag → vibe mapping]
    H -- still missing --> I[Embed text only, no numbers]
    E & I --> J[Embed each track\nsentence-transformers / OpenAI]
    J --> K[User enters up to 10 themes]
    K --> L[Embed theme descriptions]
    L --> M[Cosine similarity:\nadaptive threshold per theme\nmean + k·std of that theme's dist.]
    M --> N[Groq LLM: yes/no per candidate]
    N --> O[Create playlists via Spotify API]
```

**Why adaptive threshold?** A fixed cosine cutoff transfers badly across embedding models and theme widths — a narrow theme like "ethereal post-rock" has a tighter similarity distribution than "workout bangers". Using `mean + k·std` of that theme's own distribution keeps the shortlist size stable regardless.

**Why two stages?** Asking the LLM about every track would mean checking the whole playlist for every theme. The embedding pre-filter keeps only the tracks that score above mean + `SIGMA_MULTIPLIER` × std for that theme (at least `MIN_CANDIDATES_PER_THEME`, default 15), and only that shortlist goes to Groq, 25 tracks per call. That needs far fewer LLM calls; the saving depends on the playlist and hasn't been measured yet.

## Tech stack

| Layer | Tool |
|-------|------|
| Spotify auth & playlist management | `spotipy` (OAuth Authorization Code flow) |
| Audio features (energy, valence) | ReccoBeats → FreqBlog → Last.fm tag mapping |
| Embeddings | `sentence-transformers` (local, default) or OpenAI `text-embedding-3-small` |
| LLM classifier | Groq (`openai/gpt-oss-120b`) |
| Language | Python 3.12+ |

## Engineering notes

### Spotify API breaking changes (Feb 2026 migration)
Spotipy's built-in `user_playlist_create()` and `playlist_add_items()` still target endpoints Spotify removed. The code calls `POST /v1/me/playlists` and `POST /v1/playlists/{id}/items` directly with a manually-refreshed Bearer token, bypassing spotipy's stale wrappers.

### Audio feature fallback chain
Spotify deprecated their own Audio Features endpoint in 2024. The code builds a three-tier fallback:
1. **ReccoBeats** — batch endpoint, free, returns energy + valence for most tracks
2. **FreqBlog** — per-track fallback for ReccoBeats misses
3. **Last.fm** — maps genre/mood tags (`energetic`, `melancholy`, etc.) to synthetic energy/valence values via a hand-tuned lookup table
Tracks with no data from any source still get embedded — just without the numeric features in their text.

### Groq rate-limit handling
Groq's free tier has per-minute token limits. The LLM classification loop sends candidates in batches of 25 tracks and the response is parsed as a JSON array of confirmed track indices. If a batch response fails to parse, that batch is skipped rather than crashing — partial results are always better than none.

### Embedding cache per backend
The embedding cache is keyed by backend (`local` or `openai`) so switching backends doesn't invalidate the other's cached work. The cache stores L2-normalised vectors so a plain dot product gives cosine similarity at query time.

## Setup

```bash
git clone https://github.com/gabrieljo1/spotify-playlist-splitter
cd spotify-playlist-splitter
python -m venv venv && venv\Scripts\activate   # Windows
pip install -r requirements.txt

cp .env.example .env
# Edit .env — add your Spotify, Groq, Last.fm and FreqBlog keys
```

Register a Spotify app at [developer.spotify.com/dashboard](https://developer.spotify.com/dashboard) and set the redirect URI to `http://127.0.0.1:8080/callback`.

Then edit the `SOURCE_PLAYLIST_ID` at the bottom of `src/playlist_splitter.py` to point at your playlist, and run:

```bash
python src/playlist_splitter.py
```

The first run opens a browser for Spotify OAuth. After that it's fully CLI.

## Screenshots

_Add screenshots here once you've run the tool._

| Prompt | Output |
|--------|--------|
| ![theme entry](screenshots/theme-entry.png) | ![created playlists](screenshots/playlists-created.png) |

## Known issues

- **Local embedding model** downloads ~90 MB on first run (`all-MiniLM-L6-v2` via sentence-transformers).
- **FreqBlog / ReccoBeats coverage** isn't 100% — niche or very new tracks may have no audio features and will be classified by title/artist text alone.
- **Groq model name** may need updating as Groq's lineup changes; edit `GROQ_MODEL` in the script.
- **Caches are not committed** (see `.gitignore`) — re-running after a `git clone` re-fetches features for any tracks not in your local cache.
