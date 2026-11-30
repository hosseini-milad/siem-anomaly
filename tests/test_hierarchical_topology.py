import json
import numpy as np
from scipy.sparse import csr_matrix, save_npz, load_npz

from scripts.evaluate_hierarchical_topology import (
    evaluate_daily_stage,
    evaluate_monthly_stage,
)


def sym_edge(n=2, weight=1.0):
    return csr_matrix(np.array([[0.0, weight], [weight, 0.0]]))


def test_daily_stage_reconstructs_and_cross_checks_existing_quotient(tmp_path):
    structural = tmp_path / "structural" / "2026-06-21"
    evaluation = tmp_path / "evaluation" / "2026-06-21"
    structural.mkdir(parents=True)
    evaluation.mkdir(parents=True)
    source = sym_edge(2, 2.0)
    save_npz(evaluation / "component_quotient.npz", source)
    save_npz(evaluation / "daily_quotient.npz", csr_matrix([[0.0, 2.0], [2.0, 0.0]]))
    (structural / "hierarchy.json").write_text(json.dumps({
        "levels": {"day": [
            {"child_component_indices": [0]},
            {"child_component_indices": [1]},
        ]}
    }), encoding="utf-8")
    report, quotient = evaluate_daily_stage(
        structural, evaluation, tmp_path / "daily.json",
        sample_pairs=10, path_sources=2, spectral_k=2, seed=7,
    )
    assert report["status"] == "completed"
    assert report["metrics"]["reachability_preservation"]["reachable_pair_preservation_rate"] == 1.0
    assert (quotient != load_npz(evaluation / "daily_quotient.npz")).nnz == 0


def test_monthly_stage_uses_block_diagonal_daily_graphs_and_real_child_mapping(tmp_path):
    evaluation_root = tmp_path / "evaluation"
    monthly_folder = tmp_path / "period_batch" / "monthly" / "2026-06"
    for day in ("2026-06-01", "2026-06-02"):
        folder = evaluation_root / day
        folder.mkdir(parents=True)
        save_npz(folder / "daily_quotient.npz", sym_edge(2, 1.0))
    monthly_folder.mkdir(parents=True)
    np.savez_compressed(
        monthly_folder / "monthly_components.npz",
        child_day=np.asarray(["2026-06-01", "2026-06-01", "2026-06-02", "2026-06-02"]),
        child_daily_representative=np.asarray([0, 1, 0, 1]),
        child_assignment=np.asarray([0, 1, 0, 1]),
    )
    report, quotient = evaluate_monthly_stage(
        evaluation_root, monthly_folder, tmp_path / "monthly.json",
        sample_pairs=20, path_sources=4, spectral_k=3, seed=42,
    )
    assert report["status"] == "completed"
    assert report["metrics"]["source_nodes"] == 4
    assert report["metrics"]["quotient_nodes"] == 2
    assert report["metrics"]["connected_component_agreement"]["reference_connected_components"] == 2
    assert report["metrics"]["connected_component_agreement"]["quotient_connected_components"] == 1
    assert quotient.shape == (2, 2)


def test_chunk_stage_reads_actual_scrac_npz_assignments(tmp_path):
    from scripts.evaluate_hierarchical_topology import evaluate_chunk_stage

    structural = tmp_path / "structural" / "2026-06-21"
    chunk = structural / "chunks" / "2026-06-21-c0000"
    chunk.mkdir(parents=True)
    save_npz(chunk / "adjacency.npz", sym_edge(2, 1.0))
    np.savez_compressed(chunk / "scrac.npz", assignment=np.asarray([0, 1]))
    (structural / "chunks.json").write_text(json.dumps({
        "chunks": [{"chunk_id": "2026-06-21-c0000"}]
    }), encoding="utf-8")
    output = tmp_path / "topology" / "chunk_topology.json"
    output.parent.mkdir()
    report = evaluate_chunk_stage(
        structural, output, sample_pairs=10, path_sources=2, spectral_k=2, seed=42
    )
    assert report["status"] == "completed"
    assert report["chunks_evaluated"] == 1
    assert report["totals"]["source_nodes"] == 2
    assert (output.parent / "chunk_topology_2026-06-21-c0000_quotient.npz").is_file()
