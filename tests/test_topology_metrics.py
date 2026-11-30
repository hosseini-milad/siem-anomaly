import numpy as np
from scipy.sparse import csr_matrix

from evaluation.topology_metrics import (
    _find_bridges,
    evaluate_topology_metrics,
    quotient_graph,
)


def symmetric_graph(edges, n):
    rows, cols, values = [], [], []
    for u, v, w in edges:
        rows.extend((u, v))
        cols.extend((v, u))
        values.extend((w, w))
    return csr_matrix((values, (rows, cols)), shape=(n, n), dtype=float)


def test_component_agreement_and_reachability_are_exact_and_detect_false_merges():
    graph = symmetric_graph([(0, 1, 1.0), (2, 3, 1.0)], 4)
    # Merge node 0 and node 2, which belong to separate source components.
    report, quotient = evaluate_topology_metrics(
        graph, np.array([0, 1, 0, 2]), sample_pairs=100, path_sources=4, spectral_k=3
    )
    cc = report["connected_component_agreement"]
    reach = report["reachability_preservation"]
    assert cc["reference_connected_components"] == 2
    assert cc["quotient_connected_components"] == 1
    assert cc["supernodes_spanning_multiple_reference_components"] == 1
    assert cc["pairwise_partition_agreement"]["false_positive_artificially_connected_pairs"] == 4
    assert np.isclose(cc["pairwise_partition_agreement"]["pairwise_precision"], 1 / 3)
    assert reach["reachable_pair_preservation_rate"] == 1.0
    assert reach["artificially_reachable_pairs"] == 4
    assert quotient.shape == (3, 3)


def test_bridge_retention_reports_count_and_weight_after_contraction():
    graph = symmetric_graph([(0, 1, 2.0), (1, 2, 1.0), (2, 3, 3.0)], 4)
    report, quotient = evaluate_topology_metrics(
        graph, np.array([0, 0, 1, 2]), sample_pairs=100, path_sources=4, spectral_k=3
    )
    bridge = report["bridge_retention"]
    assert bridge["reference_bridge_count"] == 3
    assert bridge["source_bridges_represented_as_inter_supernode_edges"] == 2
    assert bridge["source_bridges_contracted_inside_supernodes"] == 1
    assert bridge["source_bridges_still_bridges_in_quotient"] == 2
    assert bridge["quotient_bridges_without_source_bridge_mapping"] == 0
    assert np.isclose(bridge["bridge_count_retention_rate"], 2 / 3)
    assert np.isclose(bridge["bridge_weight_retention_rate"], 4 / 6)
    assert np.isclose(bridge["inter_community_boundary_weight"]["retention_ratio"], 1.0)
    assert report["path_stretch"]["status"] == "completed"
    assert report["spectral_distortion"]["comparison"]["compared_eigenvalues"] > 0
    assert quotient[0, 0] == 4.0  # twice the internal undirected edge weight


def test_tarjan_bridge_finder_handles_cycles_tails_and_disconnected_nodes():
    graph = symmetric_graph(
        [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (2, 3, 4.0), (4, 5, 2.0)], 7
    )
    u, v, w = _find_bridges(graph)
    found = {tuple(sorted((int(a), int(b)))): float(weight) for a, b, weight in zip(u, v, w)}
    assert found == {(2, 3): 4.0, (4, 5): 2.0}


def test_no_bridge_graph_reports_not_applicable_not_zero_retention():
    graph = symmetric_graph([(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], 3)
    report, _ = evaluate_topology_metrics(
        graph, np.array([0, 1, 2]), sample_pairs=20, path_sources=3, spectral_k=2
    )
    assert report["bridge_retention"]["status"] == "no_bridges_in_reference_graph"
    assert report["bridge_retention"]["bridge_weight_retention_rate"] is None


def test_quotient_preserves_accounting_self_loops_and_accepts_existing_loops():
    graph = csr_matrix(np.array([[2.0, 1.0], [1.0, 0.0]]))
    labels = np.array([0, 1])
    quotient = quotient_graph(graph, labels)
    assert quotient[0, 0] == 2.0
    assert quotient[0, 1] == 1.0
    report, _ = evaluate_topology_metrics(
        graph, labels, sample_pairs=10, path_sources=2, spectral_k=2
    )
    assert report["source_accounting_self_loop_weight"] == 1.0
    assert report["connected_component_agreement"]["reference_connected_components"] == 1


def test_bridge_mapped_to_quotient_edge_is_not_counted_if_alternate_quotient_route_appears():
    graph = symmetric_graph([(0, 1, 5.0), (2, 3, 2.0), (3, 4, 3.0)], 5)
    # Contract endpoints across two disconnected source components so the
    # three source bridges form a triangle in the quotient.
    report, _ = evaluate_topology_metrics(
        graph, np.array([0, 1, 0, 2, 1]), sample_pairs=50, path_sources=5, spectral_k=3
    )
    bridge = report["bridge_retention"]
    assert bridge["reference_bridge_count"] == 3
    assert bridge["source_bridges_represented_as_inter_supernode_edges"] == 3
    assert bridge["source_bridges_still_bridges_in_quotient"] == 0
    assert bridge["crossing_bridges_no_longer_bridges_in_quotient"] == 3
    assert bridge["quotient_graph_bridge_count"] == 0
    assert bridge["bridge_count_retention_rate"] == 0.0

def test_multiple_source_bridges_aggregated_to_one_quotient_bridge_do_not_double_count():
    graph = symmetric_graph([(0, 1, 2.0), (2, 3, 3.0)], 4)
    report, _ = evaluate_topology_metrics(
        graph, np.array([0, 1, 0, 1]), sample_pairs=20, path_sources=4, spectral_k=2
    )
    bridge = report["bridge_retention"]
    assert bridge["reference_bridge_count"] == 2
    assert bridge["source_bridges_still_bridges_in_quotient"] == 2
    assert bridge["distinct_quotient_bridge_edges_supported_by_source_bridges"] == 1
    assert bridge["bridge_count_retention_rate"] == 0.5
    assert bridge["source_bridge_mapping_retention_rate"] == 1.0
    assert bridge["bridge_weight_retention_rate"] == 1.0

def test_spectral_comparison_excludes_component_zero_modes_before_alignment():
    edges = [(2 * i, 2 * i + 1, 1.0) for i in range(30)]
    graph = symmetric_graph(edges, 60)
    assignment = np.arange(60, dtype=np.int64)
    assignment[2] = 0  # Merge one endpoint from two otherwise separate components.

    report, _ = evaluate_topology_metrics(
        graph, assignment, sample_pairs=100, path_sources=10, spectral_k=5
    )
    spectral = report["spectral_distortion"]
    comparison = spectral["comparison"]

    assert comparison["status"] == "completed"
    assert comparison["zero_modes_reference"] == 30
    assert comparison["zero_modes_quotient"] == 29
    assert comparison["compared_nonzero_eigenvalues"] == 5
    assert np.all(np.asarray(comparison["reference_eigenvalues"]) > 1e-7)
    assert np.all(np.asarray(comparison["quotient_eigenvalues"]) > 1e-7)
    # The merged three-node path introduces a first positive eigenvalue of 1;
    # the source graph's first positive eigenvalues are all 2.
    assert np.isclose(comparison["reference_eigenvalues"][0], 2.0)
    assert np.isclose(comparison["quotient_eigenvalues"][0], 1.0)
    assert np.isclose(comparison["mean_absolute_error"], 0.2)

def test_componentwise_spectrum_recovers_positive_modes_with_many_disconnected_components():
    # One 600-node cycle forces the ARPACK/deflation path; twenty separate
    # two-node components create a 21-dimensional global zero eigenspace.
    n_cycle = 600
    rows = np.concatenate([np.arange(n_cycle), np.arange(n_cycle)])
    cols = np.concatenate([(np.arange(n_cycle) + 1) % n_cycle,
                           (np.arange(n_cycle) - 1) % n_cycle])
    values = np.ones(2 * n_cycle, dtype=float)
    graph = csr_matrix((values, (rows, cols)), shape=(640, 640))
    extra_edges = symmetric_graph(
        [(600 + 2 * i, 601 + 2 * i, 1.0) for i in range(20)], 640
    )
    graph = graph + extra_edges
    assignment = np.arange(640, dtype=np.int64)

    report, _ = evaluate_topology_metrics(
        graph, assignment, sample_pairs=100, path_sources=10, spectral_k=5
    )
    spectral = report["spectral_distortion"]
    comparison = spectral["comparison"]
    source = spectral["reference_normalized_laplacian"]

    expected = np.asarray([
        1.0 - np.cos(2.0 * np.pi / n_cycle),
        1.0 - np.cos(2.0 * np.pi / n_cycle),
        1.0 - np.cos(4.0 * np.pi / n_cycle),
        1.0 - np.cos(4.0 * np.pi / n_cycle),
        1.0 - np.cos(6.0 * np.pi / n_cycle),
    ])
    assert comparison["status"] == "completed"
    assert comparison["zero_modes_reference"] == 21
    assert comparison["zero_modes_quotient"] == 21
    assert source["componentwise_solver"]["large_components_rank_one_deflated"] == 1
    assert source["componentwise_solver"]["small_components_dense"] == 20
    assert source["componentwise_solver"]["arpack_partial_components"] == 0
    assert np.allclose(comparison["reference_eigenvalues"], expected, rtol=1e-5, atol=1e-10)
    assert np.allclose(comparison["quotient_eigenvalues"], expected, rtol=1e-5, atol=1e-10)


def test_componentwise_spectrum_does_not_discard_valid_tiny_positive_eigenvalues():
    # Two dense triangles connected by a very weak edge have one legitimate
    # positive eigenvalue far below the former 1e-7 zero-mode threshold.
    graph = symmetric_graph([
        (0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0),
        (3, 4, 1.0), (4, 5, 1.0), (5, 3, 1.0),
        (2, 3, 1e-10),
    ], 6)
    report, _ = evaluate_topology_metrics(
        graph, np.arange(6, dtype=np.int64),
        sample_pairs=20, path_sources=5, spectral_k=3,
    )
    values = np.asarray(
        report["spectral_distortion"]["comparison"]["reference_eigenvalues"]
    )
    assert values[0] > 0.0
    assert values[0] < 1e-7
    assert np.isclose(
        values[0],
        report["spectral_distortion"]["comparison"]["quotient_eigenvalues"][0],
        rtol=1e-8,
    )

