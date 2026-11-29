import numpy as np
from scipy.sparse import csr_matrix

from evaluation.ablation import (
    evaluate_graph_ablations,
    graph_summary,
    quotient_graph,
)


def fixture_graph():
    rows = np.array([0, 1, 1, 2, 2, 3])
    cols = np.array([1, 0, 2, 1, 3, 2])
    data = np.array([2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    return csr_matrix((data, (rows, cols)), shape=(4, 4))


def test_weighted_quotient_conserves_internal_and_external_weight():
    graph = fixture_graph()
    assignment = np.array([0, 0, 1, 1])
    quotient = quotient_graph(graph, assignment)
    summary = graph_summary(quotient)

    assert quotient.shape == (2, 2)
    np.testing.assert_allclose(quotient.diagonal(), [4.0, 8.0])
    assert summary["total_undirected_weight"] == 9.0
    assert summary["internal_weight"] == 6.0
    assert summary["external_weight"] == 3.0


def test_without_diagonal_reports_exact_internal_weight_loss():
    graph = fixture_graph()
    assignment = np.array([0, 0, 1, 1])
    x = np.array([[1.0, 0.0], [.9, .1], [0.0, 1.0], [.1, .9]])
    b = c = np.zeros((4, 1), dtype=int)

    report = evaluate_graph_ablations(graph, assignment, x, b, c)
    no_diagonal = report["without_diagonal"]
    assert no_diagonal["lost_internal_weight"] == 6.0
    assert no_diagonal["total_undirected_weight"] == 3.0
    assert no_diagonal["weight_retention_fraction"] == 1.0 / 3.0


def test_induced_subgraph_is_medoid_induced_not_weight_aggregated():
    graph = fixture_graph()
    assignment = np.array([0, 0, 1, 1])
    x = np.array([[1.0, 0.0], [.9, .1], [0.0, 1.0], [.1, .9]])
    b = c = np.zeros((4, 1), dtype=int)

    report = evaluate_graph_ablations(graph, assignment, x, b, c)
    induced = report["induced_subgraph"]
    assert induced["nodes"] == 2
    assert len(induced["medoid_nodes"]) == 2
    assert induced["total_undirected_weight"] <= report["original_graph"]["total_undirected_weight"]
