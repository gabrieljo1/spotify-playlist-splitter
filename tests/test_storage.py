import json

import pytest

from splitter import storage
from splitter.storage import load_json, save_json_atomic


def test_round_trip(tmp_path):
    path = tmp_path / "cache.json"
    save_json_atomic(path, {"a": [1, 2]})
    assert load_json(path, {}) == {"a": [1, 2]}
    assert [p.name for p in tmp_path.iterdir()] == ["cache.json"]  # no temp files left


def test_missing_or_corrupt_file_returns_default(tmp_path):
    assert load_json(tmp_path / "nope.json", {"d": 1}) == {"d": 1}
    bad = tmp_path / "bad.json"
    bad.write_text('{"truncated": [1, 2', encoding="utf-8")
    assert load_json(bad, {}) == {}


def test_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    save_json_atomic(path, {"old": True})

    def boom(*args, **kwargs):
        raise KeyboardInterrupt  # e.g. Ctrl+C mid-write

    monkeypatch.setattr(storage.json, "dump", boom)
    with pytest.raises(KeyboardInterrupt):
        save_json_atomic(path, {"new": True})
    assert json.loads(path.read_text(encoding="utf-8")) == {"old": True}
    assert [p.name for p in tmp_path.iterdir()] == ["cache.json"]
