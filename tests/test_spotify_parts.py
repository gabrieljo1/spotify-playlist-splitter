import pytest

from fakes import FakeResponse, Recorder
from splitter import core, demo


def test_parse_playlist_page_handles_local_episodes_and_bad_dates():
    items = [
        {"item": {"type": "track", "id": "t1", "uri": "spotify:track:t1", "name": "One", "duration_ms": 1000,
                  "artists": [{"id": "a1", "name": "Art"}], "album": {"release_date": "1999-05-01"}}},
        {"item": {"type": "track", "is_local": True, "name": "local.mp3"}},
        {"item": {"type": "episode", "id": "e1", "uri": "spotify:episode:e1", "name": "Pod"}},
        {"item": None},
        {"track": {"type": "track", "id": "t2", "uri": "spotify:track:t2", "name": "Two",
                   "artists": [], "album": {"release_date": "unknown"}}},
    ]  # fmt: skip
    tracks = core.parse_playlist_page(items)
    assert [t.name for t in tracks] == ["One", "local.mp3", "Two"]
    assert tracks[0].release_year == 1999 and tracks[2].release_year is None
    assert tracks[1].is_local


class FakeSp:
    def __init__(self, pages):
        self.pages = pages

    def current_user_playlists(self, limit=50):
        return self.pages[0]

    def next(self, page):
        return self.pages[page["next"]]


def test_list_user_playlists_paginates_and_reads_either_count_field():
    sp = FakeSp([
        {"items": [{"id": "p1", "name": "Big", "tracks": {"total": 900}}, None], "next": 1},
        {"items": [{"id": "p2", "name": "", "items": {"total": 3}}], "next": None},
    ])  # fmt: skip
    assert core.list_user_playlists(sp) == [
        {"id": "p1", "name": "Big", "total": 900},
        {"id": "p2", "name": "(untitled)", "total": 3},
    ]


def test_spotify_writer_creates_private_playlists_and_adds_in_chunks_of_100():
    class Auth:
        def get_access_token(self):
            return "tok"

    class Sp:
        auth_manager = Auth()

    post = Recorder(FakeResponse(201, {"id": "pl1"}), FakeResponse(201), FakeResponse(201))
    w = core.SpotifyWriter(Sp(), http_post=post)
    assert w.create_private_playlist("Gym")["id"] == "pl1"
    w.add_tracks("pl1", [f"spotify:track:{i}" for i in range(150)])
    assert post.calls[0][0] == "https://api.spotify.com/v1/me/playlists"
    assert post.calls[0][1]["json"] == {"name": "Gym", "public": False}
    assert [len(c[1]["json"]["uris"]) for c in post.calls[1:]] == [100, 50]
    assert post.calls[1][1]["headers"]["Authorization"] == "Bearer tok"


def test_create_playlists_skips_empty_groups_and_reports_partial_failure():
    tracks = demo.demo_tracks()
    writer = demo.DemoWriter()
    reporter = core.Reporter(log=lambda m: None)
    created = core.create_playlists(writer, [("A", tracks[:2]), ("Empty", [])], reporter)
    assert [c["name"] for c in created] == ["A"] and created[0]["tracks"] == 2

    class Broken(demo.DemoWriter):
        def add_tracks(self, playlist_id, uris):
            raise RuntimeError("500")

    with pytest.raises(RuntimeError, match="Created 'B' but adding its tracks failed"):
        core.create_playlists(Broken(), [("B", tracks[:1])], reporter)


def test_playlist_name():
    assert core.playlist_name("", "Gym") == "Gym"
    assert core.playlist_name("Liked", "Gym") == "Liked — Gym"
