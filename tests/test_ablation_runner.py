from scripts.run_ablation_study import VARIANTS


def test_ablation_runner_exposes_all_requested_variants():
    assert [name for name, _ in VARIANTS] == [
        "full_model",
        "w/o_structural_score",
        "w/o_rarity_score",
        "w/o_diversity_score",
        "w/o_hard_capacity",
        "induced_subgraph",
        "without_diagonal",
    ]


def test_ablation_runner_writes_report_and_csv_on_synthetic_chunk(tmp_path, monkeypatch):
    import argparse
    import json
    import numpy as np

    import scripts.run_ablation_study as runner

    rng = np.random.default_rng(23)
    data = np.column_stack((
        rng.normal(size=(80, 11)),
        rng.integers(0, 3, size=(80, 11)),
        rng.integers(0, 2, size=(80, 3)),
    )).astype(np.float64)

    root = tmp_path / "raw"
    root.mkdir()
    transform_path = tmp_path / "transform.npz"
    np.savez(
        transform_path,
        median=np.zeros(11),
        scale=np.ones(11),
        center=np.zeros(11),
        whitening=np.eye(11),
    )
    monkeypatch.setattr(
        runner, "chunks",
        lambda *args, **kwargs: iter([data]),
    )

    args = argparse.Namespace(
        full_day=False, sample_rows=80, temporal_bins=1, chunk_size=80,
        max_chunks=5, seed=42, representative_ratio=.10, block_size=32,
        structural_weight=.35, rarity_weight=.25, diversity_weight=.40,
        graph_k=4, degree_cap=6, edge_threshold=.85,
        candidate_pool=16, candidate_eps=.2,
        complete_link_threshold=.85, capacity=200, lambda_size=.20,
        acceptance_threshold=.75, overwrite=False,
    )
    output = tmp_path / "ablation-output"
    report = runner.run_ablation(
        root, "2026-06-21", transform_path, output, args
    )

    assert report["status"] == "completed"
    assert report["labels_read"] is False
    assert report["sample"]["chunks_processed"] == 1
    assert report["sample"]["sample_rows_processed"] == 80
    assert len(report["summary"]) == 7
    assert (output / "ablation_report.json").is_file()
    assert (output / "ablation_summary.csv").is_file()
    saved = json.loads((output / "ablation_report.json").read_text(encoding="utf-8"))
    assert [row["variant"] for row in saved["summary"]] == [
        "full_model", "w/o_structural_score", "w/o_rarity_score",
        "w/o_diversity_score", "w/o_hard_capacity",
        "induced_subgraph", "without_diagonal",
    ]
