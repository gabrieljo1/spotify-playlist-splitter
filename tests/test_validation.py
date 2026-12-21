import pytest

from splitter.validation import (
    MAX_THEMES,
    ValidationError,
    clean_base_name,
    clean_text,
    parse_playlist_id,
    validate_themes,
)

PID = "37i9dQZF1DXcBWIGoYBM5M"


@pytest.mark.parametrize(
    "text",
    [
        PID,
        f"  {PID}  ",
        f"spotify:playlist:{PID}",
        f"https://open.spotify.com/playlist/{PID}",
        f"https://open.spotify.com/playlist/{PID}?si=abc123",
        f"https://open.spotify.com/intl-de/playlist/{PID}",
    ],
)
def test_parse_playlist_id_accepts_links_uris_and_ids(text):
    assert parse_playlist_id(text) == PID


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "not a playlist",
        f"http://open.spotify.com/playlist/{PID}",  # plain HTTP
        f"https://evil.example.com/playlist/{PID}",  # other host
        f"https://open.spotify.com.evil.example/playlist/{PID}",  # look-alike host
        f"https://open.spotify.com/track/{PID}",  # a track, not a playlist
        f"spotify:track:{PID}",
        "javascript:alert(1)",
        PID[:-1],  # 21 characters
        PID + "x",  # 23 characters
        "https://open.spotify.com/playlist/" + "a" * 400,
    ],
)
def test_parse_playlist_id_rejects_everything_else(text):
    with pytest.raises(ValidationError):
        parse_playlist_id(text)


def test_clean_text_strips_control_and_zero_width_characters():
    assert clean_text("  Late​-night\x00  drive\n ", 80) == "Late-night drive"
    assert clean_text(None, 10) == ""
    assert clean_text("x" * 50, 10) == "x" * 10


def test_validate_themes_skips_blank_rows_and_cleans_text():
    themes, errors = validate_themes(
        [
            {"title": " Gym ", "description": " heavy\tlifting "},
            {"title": "", "description": ""},
            {"title": None, "description": None},
        ]
    )
    assert errors == []
    assert [(t.title, t.description) for t in themes] == [("Gym", "heavy lifting")]


def test_validate_themes_rejects_duplicate_titles_case_insensitively():
    themes, errors = validate_themes([{"title": "Gym"}, {"title": "gym", "description": "again"}])
    assert len(themes) == 1
    assert errors and "already used" in errors[0]


def test_validate_themes_needs_a_title_and_limits_lengths():
    _, errors = validate_themes([{"title": "", "description": "only a description"}])
    assert "add a title" in errors[0]
    _, errors = validate_themes([{"title": "x" * 81}])
    assert "under 80" in errors[0]
    _, errors = validate_themes([{"title": "ok", "description": "y" * 301}])
    assert "under 300" in errors[0]


def test_validate_themes_requires_at_least_one_and_at_most_ten():
    _, errors = validate_themes([])
    assert errors == ["Add at least one theme."]
    rows = [{"title": f"Theme {i}"} for i in range(MAX_THEMES + 1)]
    _, errors = validate_themes(rows)
    assert any("at most" in e for e in errors)


def test_theme_prompt_text():
    themes, _ = validate_themes([{"title": "Gym", "description": "loud"}, {"title": "Calm"}])
    assert themes[0].prompt_text == "Gym: loud"
    assert themes[1].prompt_text == "Calm"


def test_clean_base_name_caps_length():
    assert clean_base_name("  Liked   songs ") == "Liked songs"
    assert len(clean_base_name("z" * 100)) == 40
