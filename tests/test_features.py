import json

from fakes import FakeResponse
from splitter import core

LASTFM_KEY = "fake-lastfm-key-for-tests"


def _tracks():
    return [
        core.Track(uri="spotify:track:a", id="a", name="Alpha", artist_names=["Ann"]),
        core.Track(uri="spotify:track:b", id="b", name="Beta", artist_names=["Bob"]),
        core.Track(uri="spotify:track:c", id="c", name="Gamma", artist_names=["Cat"]),
        core.Track(uri="spotify:track:d", id="d", name="Delta", artist_names=["Dan"]),
        core.Track(uri="", id="", name="local.mp3", is_local=True),
    ]


class FakeHTTP:
    """ReccoBeats knows 'a', FreqBlog knows 'b', Last.fm has tags for 'c', nobody knows 'd'."""

    def __init__(self):
        self.calls = []

    def __call__(self, url, params=None, headers=None, timeout=None):
        self.calls.append(url)
        if url.endswith("/v1/track"):
            return FakeResponse(200, {"content": [{"id": "r-a", "href": "https://open.spotify.com/track/a"}]})
        if url.endswith("/v1/audio-features"):
            return FakeResponse(200, {"content": [{"id": "r-a", "energy": 0.9, "valence": 0.1}]})
        if "freqblog" in url:
            if url.endswith("/b"):
                return FakeResponse(200, {"energy": 0.5, "valence": 0.6})
            return FakeResponse(404)
        if "audioscrobbler" in url:
            assert url.startswith("https://")
            if params["track"] == "Gamma":
                return FakeResponse(200, {"toptags": {"tag": [{"name": "Chill"}, {"name": "sad"}, {"name": "rock"}]}})
            return FakeResponse(200, {"toptags": {"tag": []}})
        raise AssertionError(url)


def test_fallback_chain_fills_what_each_source_knows(tmp_path):
    tracks = _tracks()
    http = FakeHTTP()
    reporter = core.Reporter(log=lambda m: None)
    sources = core.FeatureSources("fb-key-123", LASTFM_KEY, reporter, http_get=http)
    cache_path = tmp_path / "features.json"
    core.enrich_tracks_with_vibe(tracks, sources, cache_path, reporter)
    by_id = {t.id: t for t in tracks}
    assert (by_id["a"].energy, by_id["a"].valence) == (0.9, 0.1)
    assert (by_id["b"].energy, by_id["b"].valence) == (0.5, 0.6)
    # Last.fm: mean of chill (0.25, 0.6) and sad (0.3, 0.15); "rock" isn't in the table
    assert by_id["c"].energy == 0.275 and by_id["c"].valence == 0.375
    assert by_id["d"].energy is None
    assert set(json.loads(cache_path.read_text())) == {"a", "b", "c"}


def test_cached_tracks_are_not_fetched_again(tmp_path):
    cache_path = tmp_path / "features.json"
    cache_path.write_text(json.dumps({k: {"energy": 0.1, "valence": 0.2} for k in "abcd"}))
    http = FakeHTTP()
    reporter = core.Reporter(log=lambda m: None)
    core.enrich_tracks_with_vibe(
        _tracks(), core.FeatureSources("k" * 8, LASTFM_KEY, reporter, http), cache_path, reporter
    )
    assert http.calls == []


def test_missing_optional_keys_skip_those_sources(tmp_path):
    http = FakeHTTP()
    reporter = core.Reporter(log=lambda m: None)
    core.enrich_tracks_with_vibe(_tracks(), core.FeatureSources("", "", reporter, http), tmp_path / "f.json", reporter)
    assert not any("freqblog" in u or "audioscrobbler" in u for u in http.calls)


def test_lastfm_error_message_never_shows_the_key():
    logs = []
    reporter = core.Reporter(log=logs.append, secrets=[LASTFM_KEY])

    def failing_get(url, params=None, **kw):
        q = "&".join(f"{k}={v}" for k, v in params.items())
        return FakeResponse(429, url=f"{url}?{q}")

    assert core.FeatureSources("", LASTFM_KEY, reporter, failing_get).lastfm("Ann", "Alpha") is None
    assert logs and all(LASTFM_KEY not in m for m in logs)


def test_provider_outage_is_not_fatal():
    def down(url, **kw):
        raise ConnectionError("network down")

    reporter = core.Reporter(log=lambda m: None)
    assert core.FeatureSources("x" * 8, "", reporter, down).reccobeats_batch(["a"]) == {}


def test_vibe_from_tags():
    assert core.vibe_from_tags(["HAPPY"]) == {"energy": 0.6, "valence": 0.9}
    assert core.vibe_from_tags(["polka"]) is None
