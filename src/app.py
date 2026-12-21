"""Streamlit GUI for the playlist splitter.

    streamlit run src/app.py

Runs on http://127.0.0.1:8501 only (see .streamlit/config.toml). Nothing is written to
Spotify until you tick the confirm box and press the create button.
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

DEMO = "Demo (invented tracks, offline)"
REAL = "My Spotify"
REQUIRED_KEYS = ("SPOTIFY_CLIENT_ID", "GROQ_API_KEY")

st.set_page_config(page_title="Playlist splitter", page_icon=":material/queue_music:", layout="centered")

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


# ---------------------------------------------------------------------------
st.title("Playlist splitter")
st.caption(
    "Describe a few themes in plain English and split one big playlist into themed private playlists. "
    "An embedding search makes a shortlist per theme, then an LLM confirms each track."
)

default_mode = REAL if all(keys[k] for k in REQUIRED_KEYS) else DEMO
mode = st.radio(
    "Mode",
    [DEMO, REAL],
    index=[DEMO, REAL].index(default_mode),
    horizontal=True,
    key="mode",
    on_change=lambda: reset("tracks", "track_embeds", "source_label", *DOWNSTREAM_OF_TRACKS),
)
is_demo = mode == DEMO

if is_demo:
    st.info(
        "Demo mode: 24 invented tracks by invented artists. Nothing is sent anywhere. "
        "The embeddings are a simple word-hash stand-in and the LLM check is a tag match, "
        "so the results only show how the app works.",
        icon=":material/science:",
    )

# --- 1. Connect ---------------------------------------------------------------
if not is_demo:
    st.header("1. Connect to Spotify")
    status_rows = [
        {"Key": name, "Used for": purpose, "Status": "Set" if keys[name] else "Missing"}
        for name, purpose in KEY_NAMES.items()
    ]
    st.dataframe(pd.DataFrame(status_rows), hide_index=True)
    st.caption("Keys are read from your local .env file. This page never shows their values.")
    missing = [k for k in REQUIRED_KEYS if not keys[k]]
    if missing:
        st.warning(
            f"Add {' and '.join(missing)} to .env (copy .env.example), then restart the app. Until then, try Demo mode."
        )
    elif "sp" not in ss:
        st.write(
            "Connecting opens Spotify's own sign-in page in your browser. "
            "The app asks to read your playlists and create private ones, nothing else."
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
        col1, col2 = st.columns([3, 1])
        col1.success(f"Connected as {ss.me}.")
        if col2.button("Sign out"):
            from splitter.spotify_auth import forget_login

            forget_login(settings)
            reset("sp", "me", "playlists", "tracks", "track_embeds", "source_label", *DOWNSTREAM_OF_TRACKS)
            st.rerun()

ready_for_source = is_demo or "sp" in ss

# --- 2. Source ----------------------------------------------------------------
if ready_for_source:
    st.header("1. Load the demo library" if is_demo else "2. Choose a playlist")
    playlist_id = None
    if is_demo:
        st.write(f"Source: {demo.DEMO_PLAYLIST_NAME}, {len(demo.demo_tracks())} tracks.")
    else:
        options = ss.get("playlists", [])
        labels = ["(paste a link instead)"] + [
            f"{p['name']} ({p['total']} tracks)" if p.get("total") is not None else p["name"] for p in options
        ]
        pick = st.selectbox("Your playlists", range(len(labels)), format_func=lambda i: labels[i])
        pasted = st.text_input(
            "Or paste a playlist link",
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
            except Exception as e:
                status.update(label="Loading failed.", state="error")
                show_error(e)
    if "tracks" in ss:
        real = [t for t in ss.tracks if not t.is_local]
        hours = sum(t.duration_ms for t in real) / 3_600_000
        st.write(f"Loaded {len(real)} tracks from {ss.source_label}, {hours:.1f} hours in total.")


def current_embedder():
    if is_demo:
        return demo.HashEmbedder()
    if settings.embedding_backend == "openai":
        return core.OpenAIEmbedder(settings.openai_api_key)
    return ss.get("local_embedder") or core.LocalEmbedder(settings.local_embed_model)


# --- 3. Themes ----------------------------------------------------------------
if "tracks" in ss:
    st.header("2. Describe your themes" if is_demo else "3. Describe your themes")
    st.write(
        f"Up to {MAX_THEMES} themes. The title becomes the playlist name; the description says what fits "
        "(genre, mood, activity)."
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
            "Strictness (k in mean + k·std)",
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

    if st.button("Find candidates", disabled=bool(errors), type="primary"):
        reset(*DOWNSTREAM_OF_TRACKS)
        try:
            ss.results = core.shortlist_themes(ss.tracks, themes, ss.track_embeds, current_embedder(), sigma, min_cands)
        except Exception as e:
            show_error(e)

# --- 4. LLM check and review --------------------------------------------------
if "results" in ss:
    results: list[core.ThemeResult] = ss.results
    calls = core.llm_calls_needed(results)
    summary = pd.DataFrame(
        [{"Theme": r.theme.title, "Candidates": len(r.candidates), "Threshold": round(r.threshold, 3)} for r in results]
    )
    st.dataframe(summary, hide_index=True)
    checker = "the tag-match stand-in" if is_demo else f"Groq ({settings.groq_model}, free tier)"
    st.write(f"The check needs {calls} request{'s' if calls != 1 else ''} to {checker}.")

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

if "results" in ss and any(r.checked for r in ss.results):
    st.header("3. Review and create" if is_demo else "4. Review and create")
    st.write("Untick anything you don't want. Only ticked tracks go into the new playlists.")
    plans: list[tuple[str, list[core.Track]]] = []
    base = clean_base_name(st.text_input("Optional name prefix", max_chars=40, placeholder="e.g. Liked songs"))
    for n, r in enumerate(ss.results):
        label = f"{r.theme.title}: {len(r.confirmed)} of {len(r.candidates)} candidates confirmed"
        with st.expander(md_escape(label), expanded=n == 0):
            if r.error:
                st.error(f"This theme failed: {r.error}")
                continue
            if not r.confirmed:
                st.write("No tracks confirmed for this theme, so no playlist will be made for it.")
                continue
            table = pd.DataFrame(
                [
                    {
                        "Keep": True,
                        "Track": t.name,
                        "Artist": t.artists,
                        "Energy": t.energy,
                        "Valence": t.valence,
                    }
                    for t in r.confirmed
                ]
            )
            kept = st.data_editor(
                table,
                hide_index=True,
                disabled=["Track", "Artist", "Energy", "Valence"],
                key=f"keep_{n}",
                column_config={
                    "Keep": st.column_config.CheckboxColumn("Keep", help="Untick to leave this track out"),
                    "Energy": st.column_config.NumberColumn(format="%.2f"),
                    "Valence": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            chosen = [t for t, keep in zip(r.confirmed, kept["Keep"].tolist(), strict=True) if keep]
            hours = sum(t.duration_ms for t in chosen) / 3_600_000
            st.caption(f"{len(chosen)} tracks kept, {hours:.1f} hours.")
            if chosen:
                plans.append((core.playlist_name(base, r.theme.title), chosen))

    signature = hashlib.sha256(repr([(name, [t.uri for t in ts]) for name, ts in plans]).encode()).hexdigest()
    already = ss.get("created_sig") == signature
    total_tracks = sum(len(ts) for _, ts in plans)

    if plans:
        st.write(f"Ready: {len(plans)} private playlist(s), {total_tracks} tracks in total.")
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
            f"Create {len(plans)} private playlist{'s' if len(plans) != 1 else ''}",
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
            f"Created {len(ss.created)} playlist(s)." + (" (Demo: nothing was sent to Spotify.)" if is_demo else "")
        )
        for item in ss.created:
            url = item.get("url") or ""
            if url.startswith("https://open.spotify.com/"):
                st.link_button(f"Open {item['name']} ({item['tracks']} tracks)", url)
            else:
                st.text(f"{item['name']}: {item['tracks']} tracks")
        st.caption("To make another set, change the ticks or the prefix; the button is disabled for this exact set.")

if ss.get("log"):
    with st.expander("Run log"):
        st.code("\n".join(ss.log[-300:]), language=None)
