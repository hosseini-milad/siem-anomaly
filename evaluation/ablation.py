"""Read-only graph representation ablations for SCRAC partitions.

The weighted quotient is S.T @ A @ S. Its diagonal stores twice the internal
undirected edge weight. The induced-subgraph control keeps one feature medoid
per SCRAC group and retains only original edges between those medoids.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from graph.sc_fagc import mixed_similarity


def _validated_graph(graph):
    g = csr_matrix(graph, dtype=np.float64)
    g.sum_duplicates()
    g.eliminate_zeros()
    if not g.shape[0] or g.shape[0] != g.shape[1]:
        raise ValueError("graph must be non-empty and square")
    if not np.isfinite(g.data).all() or np.any(g.data < 0):
        raise ValueError("graph weights must be finite and nonnegative")
    delta = g - g.T
    if delta.nnz and np.max(np.abs(delta.data)) > 1e-10:
        raise ValueError("graph must be symmetric")
    if np.any(np.abs(g.diagonal()) > 1e-12):
        raise ValueError("input graph must not contain self-loops")
    return g


def _compact_labels(labels, n):
    values = np.asarray(labels, dtype=np.int64)
    if values.shape != (n,) or np.any(values < 0):
        raise ValueError("assignment must contain one nonnegative group ID per node")
    return np.unique(values, return_inverse=True)[1].astype(np.int64)


def quotient_graph(graph, assignment):
    """Build the symmetric weighted quotient, retaining internal weight on diagonal."""
    g = _validated_graph(graph)
    labels = _compact_labels(assignment, g.shape[0])
    n_groups = int(labels.max()) + 1
    coo = g.tocoo()
    q = csr_matrix(
        (coo.data, (labels[coo.row], labels[coo.col])),
        shape=(n_groups, n_groups),
        dtype=np.float64,
    )
    q.sum_duplicates()
    q.eliminate_zeros()
    return q


def graph_summary(graph):
    """Summarize a symmetric graph; diagonal entries count twice internal weight."""
    g = csr_matrix(graph, dtype=np.float64)
    g.sum_duplicates()
    if not g.shape[0] or g.shape[0] != g.shape[1]:
        raise ValueError("graph must be non-empty and square")
    if not np.isfinite(g.data).all() or np.any(g.data < 0):
        raise ValueError("graph weights must be finite and nonnegative")
    delta = g - g.T
    if delta.nnz and np.max(np.abs(delta.data)) > 1e-10:
        raise ValueError("graph must be symmetric")

    diagonal = g.diagonal()
    off = g.copy()
    off.setdiag(0.0)
    off.eliminate_zeros()
    coo = off.tocoo()
    total_weight = float(g.sum() / 2.0)
    internal_weight = float(diagonal.sum() / 2.0)
    external_weight = float(total_weight - internal_weight)
    components = int(connected_components(off, directed=False, return_labels=False))
    isolates = int(np.count_nonzero(np.diff(off.indptr) == 0))
    return {
        "nodes": int(g.shape[0]),
        "undirected_edges": int(np.count_nonzero(coo.row < coo.col)),
        "total_undirected_weight": total_weight,
        "internal_weight": internal_weight,
        "external_weight": external_weight,
        "degree_volume": float(g.sum()),
        "connected_components": components,
        "isolated_nodes": isolates,
    }


def medoid_induced_subgraph(graph, assignment, x, b, c, max_group_size=512):
    """Select one max-mean-similarity medoid per group and induce its subgraph."""
    g = _validated_graph(graph)
    labels = _compact_labels(assignment, g.shape[0])
    x, b, c = np.asarray(x), np.asarray(b), np.asarray(c)
    if not (len(x) == len(b) == len(c) == g.shape[0]):
        raise ValueError("feature arrays and graph are not aligned")
    if max_group_size < 1:
        raise ValueError("max_group_size must be positive")

    medoids = []
    for group_id in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == group_id)
        if len(members) > max_group_size:
            raise ValueError(
                f"group {group_id} has {len(members)} members; "
                f"medoid audit limit is {max_group_size}"
            )
        if len(members) == 1:
            medoids.append(int(members[0]))
            continue
        similarity = mixed_similarity(
            x[members], b[members], c[members],
            x[members], b[members], c[members],
        )
        np.fill_diagonal(similarity, -np.inf)
        mean_similarity = np.where(
            np.isfinite(similarity), similarity, 0.0
        ).sum(axis=1) / (len(members) - 1)
        medoids.append(int(members[int(np.argmax(mean_similarity))]))

    medoids = np.asarray(medoids, dtype=np.int64)
    induced = g[medoids][:, medoids].tocsr()
    induced.sum_duplicates()
    induced.eliminate_zeros()
    return induced, medoids


def evaluate_graph_ablations(graph, assignment, x, b, c, max_medoid_group_size=512):
    """Return quotient, no-diagonal and medoid-induced graph diagnostics."""
    g = _validated_graph(graph)
    q = quotient_graph(g, assignment)
    original = graph_summary(g)
    quotient = graph_summary(q)

    no_diagonal = q.copy()
    internal_weight = float(no_diagonal.diagonal().sum() / 2.0)
    no_diagonal.setdiag(0.0)
    no_diagonal.eliminate_zeros()
    no_diagonal_summary = graph_summary(no_diagonal)

    induced, medoids = medoid_induced_subgraph(
        g, assignment, x, b, c, max_group_size=max_medoid_group_size
    )
    induced_summary = graph_summary(induced)
    original_weight = original["total_undirected_weight"]

    quotient["weight_conservation_error"] = (
        quotient["total_undirected_weight"] - original_weight
    )
    no_diagonal_summary["lost_internal_weight"] = internal_weight
    no_diagonal_summary["weight_retention_fraction"] = (
        no_diagonal_summary["total_undirected_weight"] / original_weight
        if original_weight > 0 else None
    )
    induced_summary["weight_retention_fraction"] = (
        induced_summary["total_undirected_weight"] / original_weight
        if original_weight > 0 else None
    )
    induced_summary["medoid_nodes"] = medoids.tolist()

    return {
        "original_graph": original,
        "weighted_quotient": quotient,
        "without_diagonal": no_diagonal_summary,
        "induced_subgraph": induced_summary,
    }
