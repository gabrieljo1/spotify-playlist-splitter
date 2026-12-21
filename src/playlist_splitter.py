"""Command-line version of the splitter. The GUI (src/app.py) uses the same core.

python src/playlist_splitter.py --playlist https://open.spotify.com/playlist/<id>
python src/playlist_splitter.py --demo        # invented tracks, no keys, no network
"""

from __future__ import annotations

import argparse
import sys

from splitter import core, demo
from splitter.config import load_settings
from splitter.validation import MAX_THEMES, ValidationError, parse_playlist_id, validate_themes


def collect_themes() -> list:
    print(f"\nEnter up to {MAX_THEMES} playlist themes: a title and a short description each.")
    print("Press Enter on a blank title when you're done.\n")
    rows = []
    while len(rows) < MAX_THEMES:
        title = input(f"Theme {len(rows) + 1} title (blank to finish): ").strip()
        if not title:
            break
        rows.append({"title": title, "description": input(f"  Description for '{title}': ").strip()})
    themes, errors = validate_themes(rows)
    if errors:
        raise ValidationError("\n".join(errors))
    return themes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--playlist", help="playlist link, spotify:playlist: URI or ID")
    group.add_argument("--demo", action="store_true", help="run on invented tracks, offline")
    parser.add_argument("--base-name", default="", help="optional prefix for the new playlist names")
    args = parser.parse_args(argv)

    settings = load_settings()
    reporter = core.Reporter(secrets=settings.secret_values())

    if args.demo:
        tracks = demo.demo_tracks()
        embedder, classifier, writer = demo.HashEmbedder(), demo.DemoClassifier(), demo.DemoWriter()
        embed_cache = None
    else:
        from splitter.spotify_auth import make_client

        playlist_id = parse_playlist_id(args.playlist)
        sp = make_client(settings)
        tracks = core.fetch_playlist_tracks(sp, playlist_id, reporter)
        sources = core.FeatureSources(settings.freqblog_api_key, settings.lastfm_api_key, reporter)
        core.enrich_tracks_with_vibe(tracks, sources, settings.feature_cache_path, reporter)
        if settings.embedding_backend == "openai":
            embedder = core.OpenAIEmbedder(settings.openai_api_key)
        else:
            embedder = core.LocalEmbedder(settings.local_embed_model)
        classifier = core.GroqClassifier(settings.groq_api_key, settings.groq_model)
        writer = core.SpotifyWriter(sp)
        embed_cache = settings.embed_cache_path

    track_embeds = core.get_track_embeddings(tracks, embedder, embed_cache, reporter)
    themes = collect_themes()
    results = core.shortlist_themes(
        tracks, themes, track_embeds, embedder, settings.sigma_multiplier, settings.min_candidates_per_theme
    )
    real = len([t for t in tracks if not t.is_local])
    checks = sum(len(r.candidates) for r in results)
    print(
        f"\nShortlist: {checks} theme-track checks instead of {real * len(themes)} for an exhaustive pass "
        f"({core.llm_calls_needed(results)} LLM requests)."
    )
    core.check_themes(results, classifier, reporter)

    plans = []
    for r in results:
        hours = sum(t.duration_ms for t in r.confirmed) / 3_600_000
        status = f"failed: {r.error}" if r.error else f"{len(r.confirmed)}/{len(r.candidates)} confirmed"
        print(f"  {r.theme.title}: {status}, {hours:.1f} hours")
        if r.confirmed:
            plans.append((core.playlist_name(args.base_name, r.theme.title), r.confirmed))
    if not plans:
        print("No theme matched any tracks, so there's nothing to create.")
        return 0
    answer = input(f"\nType 'yes' to create {len(plans)} private playlists, anything else to stop: ")
    if answer.strip().lower() != "yes":
        print("Stopped. No playlists were created.")
        return 0
    core.create_playlists(writer, plans, reporter)
    if args.demo:
        print("(Demo mode: nothing was sent to Spotify.)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValidationError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)
