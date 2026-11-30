"""Quantitative topology-preservation metrics for weighted graph contraction.

The input is an undirected, nonnegative affinity graph and a node-to-supernode
assignment. The weighted quotient is H.T @ A @ H. Diagonal quotient entries
are accounting self-loops (twice the internal undirected edge weight); they are
excluded from connectivity, shortest-path, bridge and normalized-Laplacian
calculations.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


def validate_adjacency(adjacency: csr_matrix) -> csr_matrix:
    graph = csr_matrix(adjacency, dtype=np.float64)
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.sort_indices()
    if graph.ndim != 2 or graph.shape[0] == 0 or graph.shape[0] != graph.shape[1]:
        raise ValueError("adjacency must be a non-empty square matrix")
    if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
        raise ValueError("affinity weights must be finite and nonnegative")
    difference = graph - graph.T
    if difference.nnz and float(np.max(np.abs(difference.data))) > 1e-10:
        raise ValueError("adjacency must be symmetric")
    return graph


def normalize_assignment(assignment: np.ndarray, node_count: int) -> np.ndarray:
    raw = np.asarray(assignment)
    if raw.shape != (node_count,):
        raise ValueError("assignment must contain exactly one group ID per graph node")
    if not np.issubdtype(raw.dtype, np.integer):
        if not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
            raise ValueError("assignment IDs must be finite integers")
    raw = raw.astype(np.int64, copy=False)
    if np.any(raw < 0):
        raise ValueError("assignment IDs must be nonnegative")
    return np.unique(raw, return_inverse=True)[1].astype(np.int64)


def quotient_graph(graph: csr_matrix, labels: np.ndarray) -> csr_matrix:
    """Construct the weighted quotient Q = H.T A H, retaining its diagonal."""
    group_count = int(labels.max()) + 1
    coo = graph.tocoo()
    quotient = csr_matrix(
        (coo.data, (labels[coo.row], labels[coo.col])),
        shape=(group_count, group_count), dtype=np.float64,
    )
    quotient.sum_duplicates()
    quotient.eliminate_zeros()
    quotient.sort_indices()
    return quotient


def _without_diagonal(graph: csr_matrix) -> csr_matrix:
    result = graph.copy().tocsr()
    result.setdiag(0.0)
    result.eliminate_zeros()
    return result


def _choose2(values: np.ndarray) -> int:
    return sum(int(v) * (int(v) - 1) // 2 for v in np.asarray(values).ravel())


def _distribution(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"count": 0, "min": None, "median": None, "mean": None,
                "p95": None, "p99": None, "max": None}
    return {
        "count": int(values.size), "min": float(values.min()),
        "median": float(np.median(values)), "mean": float(values.mean()),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)), "max": float(values.max()),
    }


def _pairwise_component_counts(source_cc: np.ndarray,
                               projected_cc: np.ndarray) -> dict[str, int | float | None]:
    """Exact pair counts from contingency cells; no O(n^2) pair enumeration."""
    n = len(source_cc)
    total = n * (n - 1) // 2
    same_source = _choose2(np.bincount(source_cc))
    same_projected = _choose2(np.bincount(projected_cc))
    pairs = np.column_stack((source_cc, projected_cc))
    _, cell_counts = np.unique(pairs, axis=0, return_counts=True)
    true_positive = _choose2(cell_counts)
    false_negative = same_source - true_positive
    false_positive = same_projected - true_positive
    true_negative = total - true_positive - false_negative - false_positive

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = (true_positive / precision_denominator
                 if precision_denominator else None)
    recall = (true_positive / recall_denominator
              if recall_denominator else None)
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    rand = ((true_positive + true_negative) / total) if total else None
    return {
        "all_unordered_node_pairs": int(total),
        "true_positive_same_component_pairs": int(true_positive),
        "false_positive_artificially_connected_pairs": int(false_positive),
        "false_negative_disconnected_after_contraction_pairs": int(false_negative),
        "true_negative_separate_component_pairs": int(true_negative),
        "pairwise_precision": float(precision) if precision is not None else None,
        "pairwise_recall": float(recall) if recall is not None else None,
        "pairwise_f1": float(f1) if f1 is not None else None,
        "rand_index": float(rand) if rand is not None else None,
    }


def _find_bridges(graph: csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find all undirected graph bridges with iterative Tarjan DFS in O(V+E)."""
    graph = graph.tocsr()
    n = graph.shape[0]
    discovery = np.full(n, -1, dtype=np.int64)
    low = np.full(n, -1, dtype=np.int64)
    parent = np.full(n, -1, dtype=np.int64)
    parent_weight = np.zeros(n, dtype=np.float64)
    cursor = graph.indptr[:-1].copy()
    clock = 0
    bridge_u: list[int] = []
    bridge_v: list[int] = []
    bridge_w: list[float] = []

    for root in range(n):
        if discovery[root] >= 0:
            continue
        discovery[root] = low[root] = clock
        clock += 1
        stack = [root]
        while stack:
            node = stack[-1]
            if cursor[node] < graph.indptr[node + 1]:
                edge_pos = int(cursor[node])
                cursor[node] += 1
                neighbor = int(graph.indices[edge_pos])
                if neighbor == parent[node]:
                    continue
                if discovery[neighbor] < 0:
                    parent[neighbor] = node
                    parent_weight[neighbor] = float(graph.data[edge_pos])
                    discovery[neighbor] = low[neighbor] = clock
                    clock += 1
                    stack.append(neighbor)
                else:
                    low[node] = min(low[node], discovery[neighbor])
            else:
                stack.pop()
                ancestor = int(parent[node])
                if ancestor >= 0:
                    if low[node] > discovery[ancestor]:
                        bridge_u.append(ancestor)
                        bridge_v.append(node)
                        bridge_w.append(float(parent_weight[node]))
                    low[ancestor] = min(low[ancestor], low[node])

    return (np.asarray(bridge_u, dtype=np.int64),
            np.asarray(bridge_v, dtype=np.int64),
            np.asarray(bridge_w, dtype=np.float64))


def _sample_reachable_pairs(component_ids: np.ndarray, sample_pairs: int,
                            path_sources: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if sample_pairs < 1 or path_sources < 1:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    sizes = np.bincount(component_ids)
    eligible = np.flatnonzero(sizes[component_ids] > 1)
    if not eligible.size:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    source_count = min(path_sources, sample_pairs, len(eligible))
    sources = rng.choice(eligible, size=source_count, replace=False)
    per_source, remainder = divmod(sample_pairs, source_count)
    left: list[np.ndarray] = []
    right: list[np.ndarray] = []
    for index, source in enumerate(sources):
        candidates = np.flatnonzero(component_ids == component_ids[source])
        candidates = candidates[candidates != source]
        take = per_source + (1 if index < remainder else 0)
        if take == 0:
            continue
        targets = rng.choice(candidates, size=take, replace=take > len(candidates))
        left.append(np.full(take, source, dtype=np.int64))
        right.append(np.asarray(targets, dtype=np.int64))
    if not left:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(left), np.concatenate(right)


def _distance_graph(affinity_graph: csr_matrix) -> csr_matrix:
    distances = affinity_graph.copy().tocsr().astype(np.float64)
    distances.data = 1.0 / distances.data
    return distances


def _path_stretch(source_graph: csr_matrix, quotient: csr_matrix,
                  labels: np.ndarray, source_cc: np.ndarray, *,
                  sample_pairs: int, path_sources: int, seed: int) -> dict[str, Any]:
    pair_u, pair_v = _sample_reachable_pairs(source_cc, sample_pairs, path_sources, seed)
    if not len(pair_u):
        return {"status": "not_applicable", "reason": "no reachable distinct-node pairs",
                "sampled_pairs": 0, "distance_ratio": _distribution(np.array([]))}

    source_dist_graph = _distance_graph(source_graph)
    quotient_offdiag = _without_diagonal(quotient)
    quotient_dist_graph = _distance_graph(quotient_offdiag)

    source_nodes, source_inverse = np.unique(pair_u, return_inverse=True)
    source_distances = np.atleast_2d(dijkstra(
        source_dist_graph, directed=False, indices=source_nodes, return_predecessors=False
    ))
    quotient_source_nodes = labels[source_nodes]
    quotient_sources, quotient_inverse = np.unique(quotient_source_nodes, return_inverse=True)
    quotient_distances = np.atleast_2d(dijkstra(
        quotient_dist_graph, directed=False, indices=quotient_sources, return_predecessors=False
    ))

    reference_distance = source_distances[source_inverse, pair_v]
    compressed_distance = quotient_distances[quotient_inverse[source_inverse], labels[pair_v]]
    valid_reference = np.isfinite(reference_distance) & (reference_distance > 0)
    lost = valid_reference & ~np.isfinite(compressed_distance)
    finite = valid_reference & np.isfinite(compressed_distance)
    ratios = compressed_distance[finite] / reference_distance[finite]
    noncollapsed = finite & (compressed_distance > 0)
    noncollapsed_ratios = compressed_distance[noncollapsed] / reference_distance[noncollapsed]
    same_group = labels[pair_u] == labels[pair_v]

    return {
        "status": "completed" if np.any(finite) else "no_finite_quotient_paths",
        "sampling": {
            "requested_pairs": int(sample_pairs), "actual_pairs": int(len(pair_u)),
            "distinct_source_nodes": int(len(source_nodes)), "seed": int(seed),
            "sampling_with_replacement_for_targets_when_needed": True,
        },
        "edge_distance_transform": "distance = 1 / affinity_weight",
        "quotient_affinity_policy": "use the summed off-diagonal weighted-quotient affinity",
        "mapped_pairs_collapsed_to_same_supernode": int(np.count_nonzero(same_group)),
        "mapped_pair_collapse_fraction": float(np.mean(same_group)),
        "pairs_losing_reachability": int(np.count_nonzero(lost)),
        "pairs_with_finite_quotient_distance": int(np.count_nonzero(finite)),
        "distance_ratio": _distribution(ratios),
        "distance_ratio_excluding_same_supernode_pairs": _distribution(noncollapsed_ratios),
        "interpretation": (
            "This is a quotient-distance ratio, not a spanner stretch guarantee. "
            "Values below one can occur because contraction shortens paths; "
            "pairs mapped to one supernode have quotient distance zero."
        ),
    }


def _normalized_laplacian(graph: csr_matrix) -> csr_matrix:
    graph = _without_diagonal(graph).astype(np.float64)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    normalized_adjacency = diags(inv_sqrt) @ graph @ diags(inv_sqrt)
    degree_indicator = diags(positive.astype(np.float64))
    result = (degree_indicator - normalized_adjacency).tocsr()
    result.eliminate_zeros()
    return result


def _smallest_eigenvalues(graph: csr_matrix, k: int,
                          expected_zero_count: int) -> dict[str, Any]:
    """Return the first k positive eigenvalues via connected-component blocks.

    Solving each connected component separately isolates exactly one null mode
    per component. This avoids asking ARPACK to resolve a large, highly
    degenerate zero eigenspace in a disconnected graph.
    """
    n = graph.shape[0]
    if n < 2 or k < 1:
        return {
            "status": "skipped",
            "reason": "fewer than two nodes or spectral_k < 1",
            "eigenvalues": [],
            "zero_eigenvalue_count": int(expected_zero_count),
            "zero_modes_excluded_by_component_decomposition": int(expected_zero_count),
        }

    topology = _without_diagonal(graph)
    component_count, component_labels = connected_components(topology, directed=False)
    if int(component_count) != int(expected_zero_count):
        raise ValueError(
            "spectral nullity must equal the connected-component count "
            f"({component_count} != {expected_zero_count})"
        )

    counts = np.bincount(component_labels, minlength=component_count)
    order = np.argsort(component_labels, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(counts)))
    positive_candidates: list[np.ndarray] = []
    dense_components = 0
    sparse_components = 0
    partial_components = 0
    largest_component = int(counts.max()) if len(counts) else 0

    for component_id, component_size in enumerate(counts):
        component_size = int(component_size)
        if component_size <= 1:
            continue

        nodes = order[offsets[component_id]:offsets[component_id + 1]]
        component_graph = topology[nodes][:, nodes].tocsr()
        laplacian = _normalized_laplacian(component_graph)

        if component_size <= 512:
            dense_components += 1
            values = np.linalg.eigvalsh(laplacian.toarray())
        else:
            sparse_components += 1
            requested = min(int(k) + 1, component_size - 1)
            try:
                values = eigsh(
                    laplacian, k=requested, which="SM",
                    return_eigenvectors=False, tol=1e-6,
                    maxiter=max(5000, component_size * 2),
                )
            except ArpackNoConvergence as exc:
                partial_components += 1
                values = (np.asarray(exc.eigenvalues, dtype=np.float64)
                          if exc.eigenvalues is not None else np.array([], dtype=np.float64))

        values = np.sort(np.clip(np.real(values), 0.0, 2.0))
        # Each extracted block is connected, so exactly one eigenvalue is
        # the component's null mode. Drop that mode by position, not by an
        # absolute numerical threshold that could discard weak positive modes.
        component_positive = values[1:1 + int(k)]
        if component_positive.size:
            positive_candidates.append(component_positive)

    if positive_candidates:
        all_positive = np.sort(np.concatenate(positive_candidates))
        selected = all_positive[:int(k)]
    else:
        selected = np.array([], dtype=np.float64)

    available_positive = max(0, n - int(component_count))
    required = min(int(k), available_positive)
    complete = len(selected) >= required and partial_components == 0

    return {
        "status": "completed" if complete else "partial",
        "requested_positive_k": int(k),
        "computed_positive_eigenvalues": int(len(selected)),
        "available_positive_eigenvalues": int(available_positive),
        "eigenvalues": selected.tolist(),
        "zero_eigenvalue_count": int(component_count),
        "zero_modes_excluded_by_component_decomposition": int(component_count),
        "component_eigenproblems": int(component_count),
        "dense_component_eigenproblems": int(dense_components),
        "sparse_component_eigenproblems": int(sparse_components),
        "partial_component_eigenproblems": int(partial_components),
        "largest_component_nodes": int(largest_component),
        "dense_component_threshold_nodes": 512,
        "nullspace_handling": "one null eigenvalue removed positionally from each connected-component Laplacian",
    }


def _spectral_distortion(source_graph: csr_matrix, quotient: csr_matrix,
                         spectral_k: int, epsilon: float) -> dict[str, Any]:
    source_zero_modes = connected_components(
        _without_diagonal(source_graph), directed=False, return_labels=False
    )
    quotient_zero_modes = connected_components(
        _without_diagonal(quotient), directed=False, return_labels=False
    )
    source = _smallest_eigenvalues(source_graph, spectral_k, source_zero_modes)
    compressed = _smallest_eigenvalues(quotient, spectral_k, quotient_zero_modes)
    a = np.asarray(source.get("eigenvalues", []), dtype=np.float64)
    b = np.asarray(compressed.get("eigenvalues", []), dtype=np.float64)
    count = min(len(a), len(b), int(spectral_k))
    if count == 0:
        comparison = {
            "status": "not_comparable",
            "compared_eigenvalues": 0,
            "zero_modes_reference": int(source_zero_modes),
            "zero_modes_quotient": int(quotient_zero_modes),
            "reason": "no common positive eigenvalues were available",
        }
    else:
        a, b = a[:count], b[:count]
        absolute = np.abs(a - b)
        relative = absolute / np.maximum(np.abs(a), epsilon)
        comparison = {
            "status": "completed" if source["status"] == compressed["status"] == "completed" else "partial",
            "compared_eigenvalues": int(count),
            "compared_nonzero_eigenvalues": int(count),
            "mean_absolute_error": float(np.mean(absolute)),
            "max_absolute_error": float(np.max(absolute)),
            "mean_relative_error_compared_nonzero_modes": float(np.mean(relative)),
            "max_relative_error_compared_nonzero_modes": float(np.max(relative)),
            # Retained for compatibility; all compared modes are now positive modes.
            "mean_relative_error_all_modes": float(np.mean(relative)),
            "max_relative_error_all_modes": float(np.max(relative)),
            "mean_relative_error_nonzero_reference_modes": float(np.mean(relative)),
            "zero_modes_reference": int(source_zero_modes),
            "zero_modes_quotient": int(quotient_zero_modes),
            "relative_error_denominator_epsilon": float(epsilon),
            "reference_eigenvalues": a.tolist(),
            "quotient_eigenvalues": b.tolist(),
        }
    return {
        "reference_normalized_laplacian": source,
        "quotient_normalized_laplacian": compressed,
        "comparison": comparison,
        "interpretation": (
            "The first common k positive eigenvalues are compared after excluding "
            "the exact component-induced zero modes of each graph. The zero-mode "
            "multiplicities are reported separately. This is a diagnostic between "
            "different-size operators, not an isospectrality guarantee."
        ),
    }

def evaluate_topology_metrics(adjacency: csr_matrix, assignment: np.ndarray, *,
                              sample_pairs: int = 5000, path_sources: int = 64,
                              spectral_k: int = 20, seed: int = 42,
                              relative_epsilon: float = 1e-8
                              ) -> tuple[dict[str, Any], csr_matrix]:
    """Evaluate five requested topology metrics and return report + quotient."""
    if sample_pairs < 1 or path_sources < 1 or spectral_k < 1 or relative_epsilon <= 0:
        raise ValueError("sample_pairs, path_sources, spectral_k and relative_epsilon must be positive")
    started = time.perf_counter()
    graph = validate_adjacency(adjacency)
    labels = normalize_assignment(assignment, graph.shape[0])
    quotient = quotient_graph(graph, labels)
    source_topology = _without_diagonal(graph)
    quotient_topology = _without_diagonal(quotient)

    source_component_count, source_cc = connected_components(source_topology, directed=False)
    quotient_component_count, quotient_cc = connected_components(quotient_topology, directed=False)
    projected_cc = quotient_cc[labels]
    pairwise = _pairwise_component_counts(source_cc, projected_cc)

    source_component_sizes = np.bincount(source_cc, minlength=source_component_count)
    projected_component_sizes = np.bincount(projected_cc, minlength=quotient_component_count)
    group_component_pairs = np.unique(np.column_stack((labels, source_cc)), axis=0)
    group_mix_counts = np.bincount(group_component_pairs[:, 0], minlength=quotient.shape[0])
    projected_mix_pairs = np.unique(np.column_stack((projected_cc, source_cc)), axis=0)
    projected_mix_counts = np.bincount(projected_mix_pairs[:, 0], minlength=quotient_component_count)

    component_agreement = {
        "reference_connected_components": int(source_component_count),
        "quotient_connected_components": int(quotient_component_count),
        "component_count_absolute_difference": int(abs(source_component_count - quotient_component_count)),
        "reference_component_node_sizes": _distribution(source_component_sizes),
        "quotient_component_reference_node_mass": _distribution(projected_component_sizes),
        "supernodes_spanning_multiple_reference_components": int(np.count_nonzero(group_mix_counts > 1)),
        "quotient_components_mixing_reference_components": int(np.count_nonzero(projected_mix_counts > 1)),
        "pairwise_partition_agreement": pairwise,
        "exact_pair_counting": "all unordered source-node pairs counted analytically from component contingency cells; no pair enumeration or sampling",
    }

    reachable_pairs = pairwise["true_positive_same_component_pairs"] + pairwise["false_negative_disconnected_after_contraction_pairs"]
    predicted_reachable = pairwise["true_positive_same_component_pairs"] + pairwise["false_positive_artificially_connected_pairs"]
    reachability = {
        "evaluation": "exact for all unordered source-node pairs, derived from connected-component contingency counts",
        "reference_reachable_pairs": int(reachable_pairs),
        "reachable_pairs_preserved": int(pairwise["true_positive_same_component_pairs"]),
        "reachable_pair_preservation_rate": pairwise["pairwise_recall"],
        "artificially_reachable_pairs": int(pairwise["false_positive_artificially_connected_pairs"]),
        "false_reachability_rate": (
            float(pairwise["false_positive_artificially_connected_pairs"] /
                  (pairwise["false_positive_artificially_connected_pairs"] + pairwise["true_negative_separate_component_pairs"]))
            if (pairwise["false_positive_artificially_connected_pairs"] + pairwise["true_negative_separate_component_pairs"]) else None
        ),
        "quotient_reachable_pairs": int(predicted_reachable),
        "note": "For an undirected graph, reachability is exactly the same equivalence relation as connected-component membership; the two reports expose retention and false-merging interpretations of the same exact counts.",
    }

    coo = source_topology.tocoo()
    upper = coo.row < coo.col
    edge_u, edge_v, edge_w = coo.row[upper], coo.col[upper], coo.data[upper]
    external = labels[edge_u] != labels[edge_v]
    source_boundary_weight = float(edge_w[external].sum())
    qcoo = quotient_topology.tocoo()
    q_upper = qcoo.row < qcoo.col
    quotient_boundary_weight = float(qcoo.data[q_upper].sum())
    boundary_retention = (quotient_boundary_weight / source_boundary_weight
                          if source_boundary_weight > 0 else None)

    bridge_u, bridge_v, bridge_w = _find_bridges(source_topology)
    bridge_crosses_groups = (labels[bridge_u] != labels[bridge_v]) if len(bridge_w) else np.array([], dtype=bool)
    quotient_bridge_u, quotient_bridge_v, _ = _find_bridges(quotient_topology)
    quotient_bridge_pairs = {
        (min(int(u), int(v)), max(int(u), int(v)))
        for u, v in zip(quotient_bridge_u, quotient_bridge_v)
    }
    mapped_source_bridge_pairs = {
        (min(int(labels[u]), int(labels[v])), max(int(labels[u]), int(labels[v])))
        for u, v, crosses in zip(bridge_u, bridge_v, bridge_crosses_groups) if crosses
    }
    mapped_bridge_is_quotient_bridge = np.asarray([
        (min(int(labels[u]), int(labels[v])), max(int(labels[u]), int(labels[v]))) in quotient_bridge_pairs
        if crosses else False
        for u, v, crosses in zip(bridge_u, bridge_v, bridge_crosses_groups)
    ], dtype=bool)
    total_bridge_weight = float(bridge_w.sum())
    crossing_bridge_weight = float(bridge_w[bridge_crosses_groups].sum())
    retained_bridge_weight = float(bridge_w[mapped_bridge_is_quotient_bridge].sum())
    unique_retained_quotient_bridge_pairs = mapped_source_bridge_pairs.intersection(quotient_bridge_pairs)
    bridge_report = {
        "status": "completed" if len(bridge_w) else "no_bridges_in_reference_graph",
        "reference_bridge_count": int(len(bridge_w)),
        "source_bridges_represented_as_inter_supernode_edges": int(np.count_nonzero(bridge_crosses_groups)),
        "source_bridges_contracted_inside_supernodes": int(len(bridge_w) - np.count_nonzero(bridge_crosses_groups)),
        "source_bridges_still_bridges_in_quotient": int(np.count_nonzero(mapped_bridge_is_quotient_bridge)),
        "distinct_quotient_bridge_edges_supported_by_source_bridges": int(len(unique_retained_quotient_bridge_pairs)),
        "crossing_bridges_no_longer_bridges_in_quotient": int(np.count_nonzero(bridge_crosses_groups & ~mapped_bridge_is_quotient_bridge)),
        "quotient_graph_bridge_count": int(len(quotient_bridge_u)),
        "quotient_bridges_without_source_bridge_mapping": int(sum(
            (min(int(u), int(v)), max(int(u), int(v))) not in mapped_source_bridge_pairs
            for u, v in zip(quotient_bridge_u, quotient_bridge_v)
        )),
        "source_bridge_mapping_retention_rate": (float(np.mean(mapped_bridge_is_quotient_bridge)) if len(bridge_w) else None),
        "bridge_count_retention_rate": (float(len(unique_retained_quotient_bridge_pairs) / len(bridge_w)) if len(bridge_w) else None),
        "reference_bridge_weight": total_bridge_weight,
        "crossing_bridge_weight": crossing_bridge_weight,
        "retained_bridge_weight": retained_bridge_weight,
        "bridge_weight_retention_rate": (retained_bridge_weight / total_bridge_weight
                                          if total_bridge_weight > 0 else None),
        "definition": "An undirected bridge is an edge whose removal increases the number of connected components. It is counted as retained only if its endpoints remain in different supernodes AND the corresponding quotient edge is itself a bridge in the quotient graph.",
        "inter_community_boundary_weight": {
            "reference_cut_weight": source_boundary_weight,
            "quotient_off_diagonal_weight": quotient_boundary_weight,
            "retention_ratio": boundary_retention,
            "note": "The quotient construction sums all cross-supernode edge weights; this is an accounting check and is expected to equal one absent edge dropping. It is not the graph-theoretic bridge-retention rate.",
        },
    }

    path_report = _path_stretch(
        source_topology, quotient_topology, labels, source_cc,
        sample_pairs=sample_pairs, path_sources=path_sources, seed=seed,
    )
    spectral_report = _spectral_distortion(
        source_topology, quotient_topology, spectral_k, relative_epsilon,
    )

    total_weight = float(graph.sum() / 2.0)
    report = {
        "schema_version": 1,
        "status": "completed",
        "label_blind": True,
        "labels_read": False,
        "source_nodes": int(graph.shape[0]),
        "quotient_nodes": int(quotient.shape[0]),
        "source_undirected_edges": int(len(edge_w)),
        "source_total_weight_including_accounting_loops": total_weight,
        "source_accounting_self_loop_weight": float(graph.diagonal().sum() / 2.0),
        "quotient_diagonal_internal_weight": float(quotient.diagonal().sum() / 2.0),
        "connected_component_agreement": component_agreement,
        "reachability_preservation": reachability,
        "path_stretch": path_report,
        "spectral_distortion": spectral_report,
        "bridge_retention": bridge_report,
        "methodology": {
            "quotient": "Q = H.T @ A @ H; quotient diagonal retains internal edge weight for accounting",
            "topology": "Accounting self-loops are removed before connected-component, path, bridge and normalized-Laplacian calculations",
            "path_distance": "Affinity edge length is 1 / affinity; quotient paths use summed off-diagonal quotient affinity",
            "path_sampling": {"sample_pairs": int(sample_pairs), "path_sources": int(path_sources), "seed": int(seed)},
            "spectral": {"operator": "symmetric normalized Laplacian of off-diagonal adjacency",
                         "requested_k": int(spectral_k), "relative_epsilon": float(relative_epsilon),
                         "nullspace": "component-wise eigensolve; remove one null mode per connected component"},
            "bridge_algorithm": "iterative Tarjan depth-first search, O(V+E)",
        },
        "runtime_seconds": round(time.perf_counter() - started, 6),
        "limitations": [
            "Path-distance ratios are sampled and are not a spanner guarantee; values below one are possible after contraction.",
            "The path metric uses inverse affinity as edge length; report this convention with published results.",
            "Spectral comparison uses the first common k eigenvalues of different-size operators and is diagnostic, not an isospectrality proof.",
            "Bridge retention concerns graph-theoretic bridges; the separate inter-community boundary-weight check is not a substitute for bridge retention.",
        ],
    }
    return report, quotient
