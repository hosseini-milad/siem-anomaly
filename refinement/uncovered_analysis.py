"""Deterministic complete-link clustering for BRR-uncovered raw rows.

This module is diagnostic only: it does not modify structural or behavioral
mappings and does not add residual records to the production graph.
"""
from __future__ import annotations

import numpy as np


def complete_link_clusters(similarity, threshold=0.85):
    """Partition a symmetric pairwise-similarity matrix using strict complete-link.

    At each step, merge the pair of current clusters with the largest minimum
    cross-cluster similarity, provided that minimum is strictly greater than
    threshold. Lexicographic tie-breaking makes the result deterministic.
    """
    matrix = np.asarray(similarity, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("similarity must be a square matrix")
    if not -1.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be in [-1, 1]")
    if not np.isfinite(matrix).all():
        raise ValueError("similarity must contain only finite values")
    if np.any(matrix < -1.0 - 1e-8) or np.any(matrix > 1.0 + 1e-8):
        raise ValueError("similarity values must be in [-1, 1]")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-8):
        raise ValueError("similarity matrix must be symmetric")

    n = matrix.shape[0]
    clusters = [(i,) for i in range(n)]
    while len(clusters) > 1:
        best_key = None
        best_pair = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                cross_min = float(matrix[np.ix_(clusters[i], clusters[j])].min())
                if cross_min <= threshold:
                    continue
                key = (-cross_min, clusters[i], clusters[j])
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (i, j)
        if best_pair is None:
            break

        i, j = best_pair
        merged = tuple(sorted(clusters[i] + clusters[j]))
        clusters = [
            cluster for index, cluster in enumerate(clusters)
            if index not in (i, j)
        ]
        clusters.append(merged)
        clusters.sort(key=lambda members: (members[0], len(members), members))

    return clusters


def summarize_complete_link_clusters(similarity, clusters):
    """Summarize a complete partition and choose a real-row medoid per cluster."""
    matrix = np.asarray(similarity, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("similarity must be a square matrix")
    n = matrix.shape[0]
    normalized = [tuple(int(i) for i in cluster) for cluster in clusters]
    flattened = [i for cluster in normalized for i in cluster]
    if sorted(flattened) != list(range(n)) or len(flattened) != len(set(flattened)):
        raise ValueError("clusters must partition every matrix row exactly once")

    summaries = []
    for cluster_id, members in enumerate(normalized):
        ids = np.asarray(members, dtype=np.int64)
        if len(ids) == 1:
            minimum = None
            mean = None
            medoid = int(ids[0])
        else:
            block = matrix[np.ix_(ids, ids)]
            upper = block[np.triu_indices(len(ids), k=1)]
            minimum = float(upper.min())
            mean = float(upper.mean())
            average_to_others = (block.sum(axis=1) - np.diag(block)) / (len(ids) - 1)
            medoid = int(ids[int(np.argmax(average_to_others))])
        summaries.append({
            "cluster_id": int(cluster_id),
            "members": [int(i) for i in ids],
            "size": int(len(ids)),
            "medoid_index": medoid,
            "minimum_pair_similarity": minimum,
            "mean_pair_similarity": mean,
        })
    return summaries
