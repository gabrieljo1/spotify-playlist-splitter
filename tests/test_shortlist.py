import numpy as np
import pytest

from splitter import core, demo
from splitter.validation import Theme


def test_threshold_is_mean_plus_k_std_and_best_come_first():
    sims = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
    idx, threshold = core.adaptive_shortlist(sims, sigma_multiplier=0.5, min_candidates=1)
    assert threshold == pytest.approx(sims.mean() + 0.5 * sims.std())
    assert list(idx) == [1, 3, 5]  # 0.9, 0.8, 0.7 are above about 0.62


def test_floor_takes_the_top_n_when_too_few_pass():
    sims = np.array([0.1, 0.2, 0.95, 0.15, 0.12])
    idx, _ = core.adaptive_shortlist(sims, sigma_multiplier=1.5, min_candidates=3)
    assert list(idx) == [2, 1, 3]


def test_floor_larger_than_playlist_returns_everything():
    idx, _ = core.adaptive_shortlist(np.array([0.3, 0.1]), 0.75, 15)
    assert sorted(idx) == [0, 1]


def test_flat_similarities_keep_every_track():
    idx, _ = core.adaptive_shortlist(np.full(5, 0.4), 0.75, 1)
    assert len(idx) == 5


def test_empty_input():
    idx, threshold = core.adaptive_shortlist(np.array([]), 0.75, 15)
    assert idx.size == 0 and np.isnan(threshold)


def test_shortlist_themes_on_demo_data_finds_the_matching_tracks():
    tracks = demo.demo_tracks()
    embedder = demo.HashEmbedder()
    reporter = core.Reporter(log=lambda m: None)
    embeds = core.get_track_embeddings(tracks, embedder, None, reporter)
    themes = [Theme("Gym", "energetic workout, gym, running")]
    [result] = core.shortlist_themes(tracks, themes, embeds, embedder, 0.75, 3)
    top = {t.name for t in result.candidates[:3]}
    assert top <= {"Pulse Theory", "Concrete Sprint", "Red Line Runner", "Heavy Lifting", "Kinetic"}


def test_shortlist_themes_with_only_local_files_raises():
    tracks = [core.Track(uri="", id="", name="local.mp3", is_local=True)]
    with pytest.raises(ValueError):
        core.shortlist_themes(tracks, [Theme("x", "")], {}, demo.HashEmbedder(), 0.75, 1)


def test_llm_calls_needed_counts_batches_of_25():
    t = core.Track(uri="u", id="i", name="n")
    results = [
        core.ThemeResult(Theme("a", ""), [t] * 25, 0, 0, 0),
        core.ThemeResult(Theme("b", ""), [t] * 26, 0, 0, 0),
        core.ThemeResult(Theme("c", ""), [], 0, 0, 0),
    ]
    assert core.llm_calls_needed(results) == 3
