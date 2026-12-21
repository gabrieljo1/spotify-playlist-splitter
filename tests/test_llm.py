import pytest

from fakes import FakeResponse, Recorder
from splitter import core
from splitter.validation import Theme


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("[1, 3]", [0, 2]),
        ("```json\n[2]\n```", [1]),
        ("```\n[2, 1]\n```", [1, 0]),
        ('["3", 1]', [2, 0]),
        ("[1, 1, 2]", [0, 1]),  # duplicates dropped
        ("[0, 4, 99, -1]", []),  # out of range for a batch of 3
        ('[1, "x", null, true, 2.0]', [0, 1]),  # junk skipped, bools aren't numbers
        ("[]", []),
    ],
)
def test_parse_index_reply(reply, expected):
    assert core.parse_index_reply(reply, 3) == expected


@pytest.mark.parametrize("reply", ["3", '{"tracks": [1]}', "Sure! Tracks 1 and 2.", ""])
def test_parse_index_reply_rejects_non_arrays(reply):
    with pytest.raises(core.ReplyParseError):
        core.parse_index_reply(reply, 3)


def _tracks(n):
    return [core.Track(uri=f"spotify:track:{i}", id=str(i), name=f"Song {i}", artist_names=["A"]) for i in range(n)]


def _reply(content):
    return FakeResponse(200, {"choices": [{"message": {"content": content}}]})


def test_classify_sends_batches_of_25_and_maps_numbers_to_tracks():
    post = Recorder(_reply("[1, 25]"), _reply("[2]"))
    clf = core.GroqClassifier("gsk_test", "some-model", http_post=post, sleep=lambda s: None)
    tracks = _tracks(30)
    out = clf.classify(Theme("Gym", "loud"), tracks, core.Reporter(log=lambda m: None))
    assert [t.id for t in out] == ["0", "24", "26"]
    assert len(post.calls) == 2
    first_prompt = post.calls[0][1]["json"]["messages"][1]["content"]
    assert "THEME: Gym: loud" in first_prompt and "25. " in first_prompt and "26. " not in first_prompt


def test_classify_retries_on_429_then_succeeds():
    waits = []
    post = Recorder(FakeResponse(429, headers={"retry-after": "1.5"}), FakeResponse(503), _reply("[1]"))
    clf = core.GroqClassifier("k" * 10, "m", http_post=post, sleep=waits.append)
    out = clf.classify(Theme("t", ""), _tracks(1), core.Reporter(log=lambda m: None))
    assert len(out) == 1
    assert waits == [1.5, 4.0]


def test_classify_gives_up_after_max_retries():
    post = Recorder(*[FakeResponse(429)] * 5)
    clf = core.GroqClassifier("k" * 10, "m", http_post=post, sleep=lambda s: None, max_retries=2)
    with pytest.raises(Exception, match="429"):
        clf.classify(Theme("t", ""), _tracks(1), core.Reporter(log=lambda m: None))
    assert len(post.calls) == 3


def test_unreadable_batch_is_skipped_not_fatal():
    logs = []
    post = Recorder(_reply("I think 1 and 2"), _reply("[1]"))
    clf = core.GroqClassifier("k" * 10, "m", http_post=post, sleep=lambda s: None)
    out = clf.classify(Theme("t", ""), _tracks(26), core.Reporter(log=logs.append))
    assert [t.id for t in out] == ["25"]
    assert any("skipped" in m for m in logs)


def test_one_failing_theme_keeps_the_others():
    class Flaky:
        def classify(self, theme, candidates, reporter):
            if theme.title == "bad":
                raise RuntimeError("boom with secret gsk_" + "Z" * 30)
            return candidates[:1]

    results = [core.ThemeResult(Theme(name, ""), _tracks(2), 0, 0, 0) for name in ("good", "bad", "also good")]
    core.check_themes(results, Flaky(), core.Reporter(log=lambda m: None))
    assert [len(r.confirmed) for r in results] == [1, 0, 1]
    assert results[1].error and "gsk_" not in results[1].error
    assert all(r.checked for r in results)


def test_missing_key_is_a_clear_error():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        core.GroqClassifier("", "m")
