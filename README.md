# Spotify Playlist Splitter

[![CI](https://github.com/gabrieljo1/spotify-playlist-splitter/actions/workflows/ci.yml/badge.svg)](https://github.com/gabrieljo1/spotify-playlist-splitter/actions/workflows/ci.yml)

Describe a few themes in plain English ("late-night drive, melancholy synth") and split one big Spotify playlist into themed private playlists. A sentence-embedding search shortlists tracks for each theme, then an LLM confirms each one. It comes with a local GUI and a CLI.

## Demo

These screenshots come from the GUI's **demo mode**. It uses 24 invented tracks by invented artists, a word-hash stand-in for the embedding model and a tag match in place of the LLM, so it runs offline with no keys. It shows how the app works, not how well real runs match.

| Load, describe themes, shortlist | Review, untick, create |
|---|---|
| ![Setup and shortlist](docs/screenshots/gui-setup-and-shortlist.png) | ![Review and create](docs/screenshots/gui-review-and-create.png) |

Try it yourself with `streamlit run src/app.py` and pick "Demo".

## The problem

A single 1,000-track "liked songs" playlist is only good for shuffle, and curating sub-playlists by hand takes hours. This tool takes up to 10 theme descriptions and splits the source playlist into one private playlist per theme. You review every track before anything is written to your account.

## How it works

```mermaid
flowchart TD
    A[Spotify playlist] --> B[Fetch all tracks]
    B --> C{Energy/valence cached?}
    C -- yes --> E[Use cached values]
    C -- no --> F[ReccoBeats batch]
    F -- miss --> G[FreqBlog]
    G -- miss --> H[Last.fm tags → vibe table]
    H -- still missing --> I[Title + artist only]
    E & I --> J[Embed each track once\nsentence-transformers, cached]
    K[You describe up to 10 themes] --> L[Embed the themes]
    J & L --> M[Cosine similarity per theme\nadaptive threshold: mean + k·std]
    M --> N[Groq LLM: yes/no on the shortlist only]
    N --> O[You review and untick in the GUI]
    O --> P[Confirm → create private playlists]
```

**Why an adaptive threshold?** A fixed cosine cut-off transfers badly between embedding models and between theme widths: a narrow theme like "ethereal post-rock" has a tighter similarity distribution than "workout bangers". Using `mean + k·std` of each theme's own distribution keeps the shortlist size sensible either way, with a floor (`min candidates`, default 15) so an unusual theme still gets checked.

**Why two stages?** Asking the LLM about every track would mean checking the whole playlist for every theme. Only the shortlist goes to Groq, 25 tracks per request. The GUI shows how many requests the check will make before you run it. The saving depends on the playlist and hasn't been measured on a real run yet.

**The GUI** (`src/app.py`, Streamlit) runs the same core as the CLI in four steps: source, themes, check, then review and create. The look is deliberately plain: white and grey, self-hosted IBM Plex, one accent colour and no decoration (see [docs/design.md](docs/design.md)). It stays local and asks before writing anything:

- It listens on `127.0.0.1` only, with Streamlit's usage statistics off (`.streamlit/config.toml`).
- Spotify login uses **Authorization Code with PKCE**, so only the client ID is needed and no client secret sits on disk. The token cache is a git-ignored file in the project folder.
- It asks for the least access it needs: read your playlists, write private ones. It never creates public playlists.
- Every message shown on screen or in the terminal passes through a redactor first. This matters because `requests` puts the full URL in its error messages, and Last.fm takes its key in the query string.
- Input is checked before anything runs. Playlist links must be `open.spotify.com` links, `spotify:playlist:` URIs or bare IDs. Themes have length limits, and duplicate titles are rejected (each becomes a playlist name).
- Track names are shown as plain table cells, never rendered as Markdown or HTML.
- Nothing is written until you tick a confirm box. The create button is then disabled for that exact set of playlists, so a double click can't make duplicates.

## Results and evaluation

- **Tests:** 78 tests, all offline: input checks, redaction, atomic cache writes, the adaptive threshold, LLM reply parsing, Groq retry/backoff, the feature fallback chain (fake HTTP), the Spotify writer, and headless smoke tests of the GUI through Streamlit's `AppTest`. Run them with `pytest`.
- **Matching quality:** not measured. There's no labelled data yet, so I make no accuracy claim. The demo-mode output above is a stand-in and says nothing about real matching quality.

## Tech stack

| Layer | Tool |
|---|---|
| GUI | Streamlit (local only), IBM Plex Sans and Mono (self-hosted) |
| Spotify auth and playlists | `spotipy` (PKCE flow) plus direct calls to the current playlist endpoints |
| Audio features (energy, valence) | ReccoBeats → FreqBlog → Last.fm tag mapping |
| Embeddings | `sentence-transformers` `all-MiniLM-L6-v2` (local, default) or OpenAI `text-embedding-3-small` (optional, paid) |
| LLM check | Groq free tier (`openai/gpt-oss-120b` by default, set `GROQ_MODEL` to change) |
| Tests and CI | pytest, ruff, GitHub Actions, gitleaks |
| Language | Python 3.12+ |

## Setup and run

```bash
git clone https://github.com/gabrieljo1/spotify-playlist-splitter
cd spotify-playlist-splitter
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env            # then fill in your own keys
```

1. Create an app at [developer.spotify.com/dashboard](https://developer.spotify.com/dashboard) and add `http://127.0.0.1:8080/callback` as a redirect URI. Spotify doesn't accept `localhost` here. Put the client ID in `.env`. No client secret is needed.
2. Get a free Groq key at [console.groq.com](https://console.groq.com) and put it in `.env`. The Last.fm and FreqBlog keys are optional fallbacks.

**GUI:**

```bash
streamlit run src/app.py        # opens http://127.0.0.1:8501
```

Pressing **Connect Spotify** opens Spotify's sign-in page in your browser. The app waits until you approve.

**CLI:**

```bash
python src/playlist_splitter.py --playlist https://open.spotify.com/playlist/<id>
python src/playlist_splitter.py --demo      # invented tracks, offline
```

**Tests and lint** (these don't need `sentence-transformers` or torch):

```bash
pip install -r requirements-dev.txt
pytest
ruff check . && ruff format --check .
```

## Engineering notes

### Spotify API changes (February 2026)
spotipy's `user_playlist_create()` and `playlist_add_items()` still target endpoints Spotify removed. The code calls `POST /v1/me/playlists` and `POST /v1/playlists/{id}/items` directly with the current access token.

### Audio-feature fallback chain
Spotify deprecated its own Audio Features endpoint in 2024, so the code uses three free sources in turn: ReccoBeats (batch), FreqBlog (per track), then Last.fm mood tags mapped to rough energy/valence values by a hand-made table. Tracks with no data from any source are still embedded, just without the numbers. A provider being down only means fewer features, never a crashed run.

### Groq rate limits
Groq's free tier has per-minute limits. Requests that get a 429 or 5xx back off (honouring `Retry-After`) up to three times. A batch whose reply can't be parsed as a JSON array is skipped, and a theme that fails outright is marked as failed while the other themes keep their results.

### Caches
Features and embeddings are cached in `feature_cache.json` and `embedding_cache.json` in the project folder, whatever the working directory. Embeddings are cached separately per backend. Writes go to a temp file and are then swapped in with `os.replace`, so closing the app mid-run can't leave a half-written cache.

## Limitations and caveats

- **Prototype.** It's built for one person's library. Under Spotify's Personal tier (formerly Development Mode), the app owner needs Spotify Premium and at most five users can authorise an app.
- **Matching quality is unmeasured** (see above). The LLM can be wrong about songs it doesn't know, and the shortlist can drop a fitting track before the LLM sees it.
- **Last.fm values are guesses** from tags, stored in the same cache as measured values.
- **Cached embeddings don't track the model or the text template.** If you change `all-MiniLM-L6-v2` or `track_embedding_text`, delete `embedding_cache.json`.
- **Connecting blocks the app** until you finish the Spotify sign-in in the browser. If you abandon it, restart the app.
- **The local model** downloads about 90 MB on first use.
- **Partial creation:** if adding tracks fails after a playlist is created, the app says which playlist it was so you can delete it in Spotify before retrying.

## Roadmap

- Measure matching quality on a small hand-labelled sample, and measure the real LLM-call saving.
- Show rejected candidates so they can be added back by hand.
- Store the model name and text template version in the embedding cache and invalidate on change.

## Licence

MIT, see [LICENSE](LICENSE). The bundled IBM Plex fonts (`src/static/fonts`) are © IBM Corp. and are under the SIL Open Font License 1.1; the licence texts sit next to the font files. Built with help from Claude Code.
