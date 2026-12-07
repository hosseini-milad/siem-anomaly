import numpy as np
import pytest

from refinement.uncovered_analysis import (
    complete_link_clusters,
    summarize_complete_link_clusters,
)


def test_complete_link_does_not_merge_transitive_similarity_chain():
    # A-B and B-C pass .85, but A-C does not. Complete-Link must reject {A,B,C}.
    similarity = np.array([
        [1.00, 0.90, 0.70],
        [0.90, 1.00, 0.90],
        [0.70, 0.90, 1.00],
    ])
    assert complete_link_clusters(similarity, threshold=0.85) == [(0, 1), (2,)]


def test_complete_link_uses_strict_threshold():
    similarity = np.array([
        [1.00, 0.85],
        [0.85, 1.00],
    ])
    assert complete_link_clusters(similarity, threshold=0.85) == [(0,), (1,)]


def test_complete_link_tie_breaking_is_deterministic():
    similarity = np.eye(4, dtype=float)
    similarity[0, 1] = similarity[1, 0] = 0.90
    similarity[2, 3] = similarity[3, 2] = 0.90
    assert complete_link_clusters(similarity, threshold=0.85) == [(0, 1), (2, 3)]


def test_cluster_summary_selects_an_existing_row_medoid():
    similarity = np.array([
        [1.00, 0.90, 0.80],
        [0.90, 1.00, 0.95],
        [0.80, 0.95, 1.00],
    ])
    clusters = complete_link_clusters(similarity, threshold=0.75)
    summary = summarize_complete_link_clusters(similarity, clusters)
    assert len(summary) == 1
    assert summary[0]["members"] == [0, 1, 2]
    assert summary[0]["medoid_index"] == 1
    assert summary[0]["minimum_pair_similarity"] == pytest.approx(0.80)
    assert summary[0]["mean_pair_similarity"] == pytest.approx((0.90 + 0.80 + 0.95) / 3)


def test_empty_similarity_returns_no_clusters():
    assert complete_link_clusters(np.empty((0, 0)), threshold=0.85) == []
    assert summarize_complete_link_clusters(np.empty((0, 0)), []) == []


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 0.9], [0.8, 1.0]]),
        np.array([[1.0, np.nan], [np.nan, 1.0]]),
        np.array([[1.0, 1.1], [1.1, 1.0]]),
    ],
)
def test_complete_link_rejects_invalid_similarity_matrices(matrix):
    with pytest.raises(ValueError):
        complete_link_clusters(matrix, threshold=0.85)
