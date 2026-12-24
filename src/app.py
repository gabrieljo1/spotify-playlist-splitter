"""Streamlit GUI for the playlist splitter.

    streamlit run src/app.py

Runs on http://127.0.0.1:8501 only (see .streamlit/config.toml). Nothing is written to
Spotify until you tick the confirm box and press the create button. Design notes are
in docs/design.md.
"""

from __future__ import annotations

import hashlib
import re

import pandas as pd
import streamlit as st

from splitter import core, demo
from splitter.config import KEY_NAMES, key_status, load_settings
from splitter.validation import (
    DESCRIPTION_MAX,
    MAX_THEMES,
    TITLE_MAX,
    ValidationError,
    clean_base_name,
    parse_playlist_id,
    validate_themes,
)

DEMO = "Demo data"
REAL = "My Spotify"
REQUIRED_KEYS = ("SPOTIFY_CLIENT_ID", "GROQ_API_KEY")
STEPS = ("Source", "Themes", "Check", "Create")

st.set_page_config(page_title="Playlist splitter", page_icon=":material/queue_music:", layout="centered")

# Static CSS only: no user or Spotify text ever goes through st.html.
st.html(
    """
<style>
:root { --ink: #16181D; --muted: #5B616E; --line: rgb(22 24 29 / 0.12); --accent: #C4320A; }
h1, h2, h3 { text-wrap: balance; letter-spacing: -0.01em; }
h1 { padding-bottom: 0.25rem !important; }
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], [data-testid="stText"] {
  font-variant-numeric: tabular-nums;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: var(--muted) !important; opacity: 1 !important;
}
.stButton button, .stLinkButton a {
  transition: transform 160ms cubic-bezier(.22, 1, .36, 1), background-color 160ms ease-out;
}
.stButton button:active, .stLinkButton a:active { transform: scale(.97); }
@media (prefers-reduced-motion: reduce) {
  .stButton button, .stLinkButton a { transition: none; }
  .stButton button:active, .stLinkButton a:active { transform: none; }
}
ol.steps {
  display: flex; gap: 1.75rem; list-style: none; margin: 0 0 0.5rem; padding: 0;
  border-bottom: 1px solid var(--line); font-size: 0.875rem;
}
ol.steps li { padding: 0.5rem 0; margin-bottom: -1px; color: var(--muted); border-bottom: 2px solid transparent; }
ol.steps li.done { color: var(--ink); }
ol.steps li[aria-current="step"] { color: var(--ink); font-weight: 600; border-bottom-color: var(--accent); }
p.note {
  margin: 0 0 1.25rem; padding: 0.625rem 0.875rem; font-size: 0.875rem; line-height: 1.5;
  background: #F3F4F6; border: 1px solid var(--line); border-radius: 6px; color: var(--ink);
}
</style>
"""
)

settings = load_settings()
keys = key_status()
ss = st.session_state


def md_escape(text: str) -> str:
    """Escape Markdown so user text in labels renders as typed."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~<])", r"\\\1", text)


def reset(*names: str) -> None:
    for name in names:
        ss.pop(name, None)


DOWNSTREAM_OF_TRACKS = ("results", "created", "created_sig")


def make_reporter(container, bar=None) -> core.Reporter:
    def log(message: str) -> None:
        ss.setdefault("log", []).append(message)
        container.text(message)

    def progress(stage: str, done: int, total: int) -> None:
        if bar is not None and total:
            bar.progress(min(1.0, done / total), text=f"{stage}: {done}/{total}")

    return core.Reporter(log=log, progress=progress, secrets=settings.secret_values())


def show_error(e: Exception) -> None:
    st.error(core.Reporter(secrets=settings.secret_values()).safe(e))


def current_step() -> int:
    if "tracks" not in ss:
        return 0
    if "results" not in ss:
        return 1
    if not any(r.checked for r in ss.results):
        return 2
    return 4 if ss.get("created") else 3


def step_bar(current: int) -> None:
    items = []
    for i, name in enumerate(STEPS):
        if i < current:
            items.append(f'<li class="done">✓ {name}</li>')
        elif i == current:
            items.append(f'<li aria-current="step">{name}</li>')
        else:
            items.append(f"<li>{name}</li>")
    st.html(f'<ol class="steps" aria-label="Progress">{"".join(items)}</ol>')


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# --- Header -----------------------------------------------------------------
head, switch = st.columns([3, 2], vertical_alignment="center")
with head:
    st.title("Playlist splitter")
with switch:
    default_mode = REAL if all(keys[k] for k in REQUIRED_KEYS) else DEMO
    mode = st.segmented_control(
        "Tracks from",
        [DEMO, REAL],
        default=default_mode,
        required=True,
        key="mode",
        label_visibility="collapsed",
        on_change=lambda: reset("tracks", "track_embeds", "source_label", *DOWNSTREAM_OF_TRACKS),
    )
is_demo = mode == DEMO

st.caption(
    "Splits one big playlist into private playlists by theme. An embedding search picks candidates for each "
    "theme, an LLM checks them, and you approve every track before anything is written."
)

if is_demo:
    st.html(
        '<p class="note">Demo data: 24 invented tracks by invented artists. Nothing leaves this machine. '
        "A word-hash stands in for the embedding model and a tag match for the LLM, so the results only "
        "show how the app works.</p>"
    )

step_bar(current_step())

# --- Connect (real mode only) -------------------------------------------------
if not is_demo:
    st.subheader("Spotify account")
    rows = "\n".join(
        f"| `{name}` | {purpose} | {'set' if keys[name] else '**missing**'} |" for name, purpose in KEY_NAMES.items()
    )
    st.markdown("| Key | Used for | Status |\n|---|---|---|\n" + rows)
    st.caption("Read from your local .env file or environment. Values are never shown.")
    missing = [k for k in REQUIRED_KEYS if not keys[k]]
    if missing:
        st.warning(
            f"Add {' and '.join(missing)} to .env (copy .env.example), then restart the app. "
            "Until then, switch to Demo data."
        )
    elif "sp" not in ss:
        st.write(
            "Connecting opens Spotify's sign-in page in your browser. The app asks to read your playlists "
            "and to create private ones, and nothing else."
        )
        if st.button("Connect Spotify", type="primary"):
            from splitter.spotify_auth import make_client

            with st.spinner("Waiting for you to approve access in the browser tab Spotify opened..."):
                try:
                    sp = make_client(settings)
                    me = sp.current_user()
                    ss.sp = sp
                    ss.me = me.get("display_name") or me.get("id")
                    ss.playlists = core.list_user_playlists(sp)
                    st.rerun()
                except Exception as e:
                    show_error(e)
    else:
        col1, col2 = st.columns([4, 1], vertical_alignment="center")
        col1.text(f"Connected as {ss.me}")
        if col2.button("Sign out"):
            from splitter.spotify_auth import forget_login

            forget_login(settings)
            reset("sp", "me", "playlists", "tracks", "track_embeds", "source_label", *DOWNSTREAM_OF_TRACKS)
            st.rerun()

ready_for_source = is_demo or "sp" in ss

# --- Source -------------------------------------------------------------------
if ready_for_source:
    st.subheader("Source")
    playlist_id = None
    if is_demo:
        st.write(f"{demo.DEMO_PLAYLIST_NAME}: {len(demo.demo_tracks())} tracks.")
    else:
        options = ss.get("playlists", [])
        labels = ["Paste a link instead"] + [
            f"{p['name']} ({p['total']} tracks)" if p.get("total") is not None else p["name"] for p in options
        ]
        pick = st.selectbox("Your playlists", range(len(labels)), format_func=lambda i: labels[i])
        pasted = st.text_input(
            "Playlist link",
            placeholder="https://open.spotify.com/playlist/...",
            max_chars=300,
            disabled=pick != 0,
        )
        try:
            playlist_id = options[pick - 1]["id"] if pick else (parse_playlist_id(pasted) if pasted else None)
        except ValidationError as e:
            st.error(str(e))

    can_load = is_demo or playlist_id is not None
    if st.button("Load tracks", disabled=not can_load, type="secondary" if "tracks" in ss else "primary"):
        reset(*DOWNSTREAM_OF_TRACKS)
        with st.status("Loading tracks...", expanded=True) as status:
            bar = st.progress(0.0)
            reporter = make_reporter(st.container(), bar)
            try:
                if is_demo:
                    tracks = demo.demo_tracks()
                    embedder = demo.HashEmbedder()
                    embeds = core.get_track_embeddings(tracks, embedder, None, reporter)
                    label = "the demo library"
                else:
                    tracks = core.fetch_playlist_tracks(ss.sp, playlist_id, reporter)
                    sources = core.FeatureSources(settings.freqblog_api_key, settings.lastfm_api_key, reporter)
                    core.enrich_tracks_with_vibe(tracks, sources, settings.feature_cache_path, reporter)
                    if settings.embedding_backend == "openai":
                        embedder = core.OpenAIEmbedder(settings.openai_api_key)
                    else:
                        embedder = ss.get("local_embedder") or core.LocalEmbedder(settings.local_embed_model)
                        ss.local_embedder = embedder
                    embeds = core.get_track_embeddings(tracks, embedder, settings.embed_cache_path, reporter)
                    label = "your playlist"
                ss.tracks, ss.track_embeds, ss.source_label = tracks, embeds, label
                status.update(label=f"Loaded {len(tracks)} tracks.", state="complete", expanded=False)
                st.rerun()
            except Exception as e:
                status.update(label="Loading failed.", state="error")
                show_error(e)
    if "tracks" in ss:
        real = [t for t in ss.tracks if not t.is_local]
        hours = sum(t.duration_ms for t in real) / 3_600_000
        st.caption(f"Loaded {len(real)} tracks from {ss.source_label}, {hours:.1f} hours in total.")


def current_embedder():
    if is_demo:
        return demo.HashEmbedder()
    if settings.embedding_backend == "openai":
        return core.OpenAIEmbedder(settings.openai_api_key)
    return ss.get("local_embedder") or core.LocalEmbedder(settings.local_embed_model)


# --- Themes -------------------------------------------------------------------
if "tracks" in ss:
    st.subheader("Themes")
    st.write(
        f"Up to {MAX_THEMES}. The title becomes the playlist name, and the description says what belongs in it: "
        "genre, mood or activity."
    )
    start_rows = demo.DEMO_THEMES if is_demo else [{"title": "", "description": ""}]
    edited = st.data_editor(
        pd.DataFrame(start_rows, columns=["title", "description"]),
        num_rows="dynamic",
        hide_index=True,
        key=f"themes_{'demo' if is_demo else 'real'}",
        column_config={
            "title": st.column_config.TextColumn("Title", max_chars=TITLE_MAX, width="medium"),
            "description": st.column_config.TextColumn("Description", max_chars=DESCRIPTION_MAX, width="large"),
        },
    )
    rows = edited.astype(object).where(edited.notna(), None).to_dict("records")
    themes, errors = validate_themes(rows)
    for err in errors:
        st.error(err)

    with st.expander("Shortlist settings"):
        sigma = st.slider(
            "Strictness (k in mean + k × std)",
            0.0,
            2.0,
            settings.sigma_multiplier,
            0.05,
            help="Higher means fewer candidates per theme reach the LLM.",
        )
        min_cands = st.slider(
            "Minimum candidates per theme",
            1,
            50,
            5 if is_demo else min(settings.min_candidates_per_theme, 50),  # demo library is only 24 tracks
            help="A floor, so a narrow or unusual theme still gets checked.",
        )

    if st.button("Find candidates", disabled=bool(errors), type="primary" if "results" not in ss else "secondary"):
        reset(*DOWNSTREAM_OF_TRACKS)
        try:
            ss.results = core.shortlist_themes(ss.tracks, themes, ss.track_embeds, current_embedder(), sigma, min_cands)
            st.rerun()
        except Exception as e:
            show_error(e)

# --- Check --------------------------------------------------------------------
if "results" in ss:
    results: list[core.ThemeResult] = ss.results
    st.subheader("Check")
    calls = core.llm_calls_needed(results)
    summary = pd.DataFrame(
        [{"Theme": r.theme.title, "Candidates": len(r.candidates), "Threshold": round(r.threshold, 3)} for r in results]
    )
    st.dataframe(summary, hide_index=True)
    checker = "the tag-match stand-in" if is_demo else f"Groq ({settings.groq_model}, free tier)"
    st.write(f"The check sends {plural(calls, 'request')} to {checker}.")

    if not any(r.checked for r in results):
        if st.button("Run the LLM check", type="primary"):
            with st.status("Checking candidates...", expanded=True) as status:
                bar = st.progress(0.0)
                reporter = make_reporter(st.container(), bar)
                ok = False
                try:
                    classifier = (
                        demo.DemoClassifier()
                        if is_demo
                        else core.GroqClassifier(settings.groq_api_key, settings.groq_model)
                    )
                    core.check_themes(results, classifier, reporter)
                    ok = True
                    failed = [r for r in results if r.error]
                    status.update(
                        label=f"Check finished ({len(failed)} theme(s) failed)." if failed else "Check finished.",
                        state="error" if failed else "complete",
                        expanded=bool(failed),
                    )
                except Exception as e:
                    status.update(label="Check failed.", state="error")
                    show_error(e)
            if ok:
                st.rerun()

# --- Review and create --------------------------------------------------------
if "results" in ss and any(r.checked for r in ss.results):
    st.subheader("Review and create")
    st.write("Untick anything you don't want. Only ticked tracks go into the new playlists.")
    plans: list[tuple[str, list[core.Track]]] = []
    base = clean_base_name(st.text_input("Name prefix (optional)", max_chars=40, placeholder="e.g. Liked songs"))
    tab_labels = [
        md_escape(f"{r.theme.title} (failed)" if r.error else f"{r.theme.title} ({len(r.confirmed)})")
        for r in ss.results
    ]
    for n, (r, tab) in enumerate(zip(ss.results, st.tabs(tab_labels), strict=True)):
        with tab:
            if r.error:
                st.error(f"This theme failed: {r.error}")
                continue
            if not r.confirmed:
                st.write("No tracks confirmed for this theme, so it won't get a playlist.")
                continue
            st.caption(f"{len(r.confirmed)} of {len(r.candidates)} candidates confirmed.")
            table = pd.DataFrame(
                [
                    {"Keep": True, "Track": t.name, "Artist": t.artists, "Energy": t.energy, "Valence": t.valence}
                    for t in r.confirmed
                ]
            )
            kept = st.data_editor(
                table,
                hide_index=True,
                disabled=["Track", "Artist", "Energy", "Valence"],
                key=f"keep_{n}",
                column_config={
                    "Keep": st.column_config.CheckboxColumn("Keep", help="Untick to leave it out", width="small"),
                    "Energy": st.column_config.NumberColumn(format="%.2f", width="small"),
                    "Valence": st.column_config.NumberColumn(format="%.2f", width="small"),
                },
            )
            chosen = [t for t, keep in zip(r.confirmed, kept["Keep"].tolist(), strict=True) if keep]
            hours = sum(t.duration_ms for t in chosen) / 3_600_000
            st.caption(f"Keeping {len(chosen)}, {hours:.1f} hours.")
            if chosen:
                plans.append((core.playlist_name(base, r.theme.title), chosen))

    signature = hashlib.sha256(repr([(name, [t.uri for t in ts]) for name, ts in plans]).encode()).hexdigest()
    already = ss.get("created_sig") == signature
    total_tracks = sum(len(ts) for _, ts in plans)

    st.divider()
    if plans:
        st.write(f"{plural(len(plans), 'private playlist')}, {total_tracks} tracks in total:")
        st.dataframe(
            pd.DataFrame([{"New playlist": name, "Tracks": len(ts)} for name, ts in plans]),
            hide_index=True,
        )
        confirm_text = (
            "I understand this is a demo and nothing is sent to Spotify"
            if is_demo
            else f"Create these {len(plans)} playlists in my Spotify account (private, I can delete them later)"
        )
        confirmed = st.checkbox(confirm_text, key=f"confirm_{signature[:12]}", disabled=already)
        if st.button(
            f"Create {plural(len(plans), 'private playlist')}",
            type="primary",
            disabled=already or not confirmed,
            key="create",
        ):
            reporter = make_reporter(st.container())
            writer = demo.DemoWriter() if is_demo else core.SpotifyWriter(ss.sp)
            try:
                ss.created = core.create_playlists(writer, plans, reporter)
                ss.created_sig = signature
                st.rerun()
            except Exception as e:
                show_error(e)
    else:
        st.warning("Nothing is ticked, so there is nothing to create.")

    if ss.get("created") and already:
        st.success(
            f"Created {len(ss.created)} playlist(s)." + (" Demo: nothing was sent to Spotify." if is_demo else "")
        )
        for item in ss.created:
            url = item.get("url") or ""
            if url.startswith("https://open.spotify.com/"):
                st.link_button(f"Open {item['name']} ({item['tracks']} tracks)", url)
            else:
                st.text(f"{item['name']}: {item['tracks']} tracks")
        st.caption("The button stays disabled for this exact set. Change the ticks or the prefix to make another.")

if ss.get("log"):
    with st.expander("Run log"):
        st.code("\n".join(ss.log[-300:]), language=None)
