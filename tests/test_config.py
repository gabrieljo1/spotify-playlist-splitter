from splitter import config


def test_placeholders_and_blanks_do_not_count_as_set(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE")
    monkeypatch.setenv("LASTFM_API_KEY", "   ")
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "abc123def456")
    status = config.key_status()
    assert status["GROQ_API_KEY"] is False
    assert status["LASTFM_API_KEY"] is False
    assert status["SPOTIFY_CLIENT_ID"] is True


def test_key_status_never_returns_values(monkeypatch):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "abc123def456")
    assert "abc123def456" not in repr(config.key_status())


def test_data_files_are_anchored_to_the_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("SPLITTER_DATA_DIR", str(tmp_path))
    s = config.load_settings()
    assert s.token_cache_path == tmp_path / ".spotify_cache"
    assert s.embed_cache_path.parent == tmp_path


def test_scopes_are_least_privilege():
    assert "playlist-modify-public" not in config.SCOPES
    assert config.REDIRECT_URI.startswith("http://127.0.0.1:")
