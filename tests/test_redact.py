from splitter.redact import MASK, redact


def test_known_secret_values_are_masked():
    out = redact("key is abcdef123456 here", ["abcdef123456"])
    assert "abcdef123456" not in out and MASK in out


def test_short_or_empty_secrets_are_ignored():
    assert redact("a b c", ["", "a"]) == "a b c"


def test_query_string_credentials_are_masked():
    msg = (
        "404 Client Error: Not Found for url: https://ws.audioscrobbler.com/2.0/"
        "?method=track.gettoptags&artist=X&api_key=0123456789abcdef&format=json"
    )
    out = redact(msg)
    assert "0123456789abcdef" not in out
    assert "api_key=[redacted]" in out
    assert "method=track.gettoptags" in out


def test_bearer_tokens_and_key_shapes_are_masked():
    out = redact("Authorization: Bearer BQD.some-token_value== and gsk_" + "A" * 30)
    assert "BQD.some-token_value" not in out
    assert "gsk_" not in out


def test_non_strings_are_accepted():
    assert redact(ValueError("boom")) == "boom"
