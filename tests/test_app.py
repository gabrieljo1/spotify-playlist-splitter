"""Smoke tests of the GUI in demo mode, using Streamlit's headless AppTest (no browser, no network)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "src" / "app.py")


@pytest.fixture
def at(monkeypatch):
    for name in ("SPOTIFY_CLIENT_ID", "GROQ_API_KEY", "LASTFM_API_KEY", "FREQBLOG_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "")
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    return app


def _button(at, label):
    matches = [b for b in at.button if b.label.startswith(label)]
    assert matches, f"no button starting {label!r}; have {[b.label for b in at.button]}"
    return matches[0]


def test_starts_in_demo_mode_without_keys(at):
    assert not at.exception
    assert at.segmented_control(key="mode").value == "Demo data"
    assert any("invented tracks" in h.proto.body for h in at.html)


def test_full_demo_flow_creates_once_and_only_after_confirming(at):
    _button(at, "Load tracks").click().run()
    assert any("Loaded 24 tracks" in c.value for c in at.caption)

    _button(at, "Find candidates").click().run()
    _button(at, "Run the LLM check").click().run()
    assert not at.exception
    assert len(at.tabs) == 3

    create = _button(at, "Create")
    assert create.disabled  # not before the confirm box is ticked
    at.checkbox[0].check().run()
    create = _button(at, "Create")
    assert not create.disabled
    create.click().run()
    assert not at.exception
    assert any("Created 3 playlist(s)" in s.value for s in at.success)
    assert _button(at, "Create").disabled  # double-click guard: same set can't be created twice


def test_real_mode_without_keys_explains_what_is_missing(at):
    at.segmented_control(key="mode").set_value("My Spotify").run()
    assert not at.exception
    assert any("SPOTIFY_CLIENT_ID" in w.value for w in at.warning)
    assert not [b for b in at.button if b.label == "Connect Spotify"]


def test_key_values_never_appear_on_the_page(monkeypatch):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client-id-should-not-show")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_shouldnotshowonthepage1234567")
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    app.segmented_control(key="mode").set_value("My Spotify").run()
    page = repr(app._tree)
    assert "client-id-should-not-show" not in page
    assert "gsk_shouldnotshow" not in page
