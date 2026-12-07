"""Audit BRR-uncovered raw rows without changing the production hierarchy.

Reconstructs only the rows listed in uncovered_rows.npz, recomputes their
similarity against the retained daily representatives, then clusters the
uncovered rows with deterministic strict Complete-Link. Labels are not loaded
as features and are inspected only after clustering for post-hoc counts.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from config.settings import BATCH_SIZE
from evaluation.representation import nearest
from graph.pilot import chunks
from graph.sc_fagc import mixed_similarity
from preprocessing.transform import Transform
from refinement.behavioral_mapping import refine
from refinement.uncovered_analysis import (
    complete_link_clusters,
    summarize_complete_link_clusters,
)


def _partition_from_source(source):
    normalized = "/" + str(source).replace("\\", "/").strip("/")
    if "/type=attacks/" in normalized:
        return "attacks"
    if "/type=normal/" in normalized:
        return "normal"
    return "other"


def _reconstruct_uncovered_rows(root, day, row_indices, model, expected_rows):
    """Read feature-only chronological chunks and retain requested row indices."""
    indices = np.asarray(row_indices, dtype=np.int64)
    if indices.ndim != 1 or (len(indices) and np.any(np.diff(indices) <= 0)):
        raise ValueError("uncovered row indices must be strictly increasing")
    if len(indices) and (indices[0] < 0 or indices[-1] >= expected_rows):
        raise ValueError("uncovered row index is outside the evaluated row range")

    xs, bs, cs, sources, offsets = [], [], [], [], []
    cursor = 0
    for data, source, offset in chunks(
        Path(root),
        day,
        batch_size=BATCH_SIZE,
        sample_rows=None,
        feature_only=True,
        return_metadata=True,
    ):
        stop = cursor + len(data)
        left = int(np.searchsorted(indices, cursor, side="left"))
        right = int(np.searchsorted(indices, stop, side="left"))
        if right > left:
            local = indices[left:right] - cursor
            xs.append(model.apply(data[local, :11]))
            bs.append(np.asarray(data[local, 11:22]))
            cs.append(np.asarray(data[local, 22:25]))
            sources.extend(np.asarray(source)[local].astype(str).tolist())
            offsets.extend(np.asarray(offset, dtype=np.int64)[local].tolist())
        cursor = stop

    if cursor != expected_rows:
        raise ValueError(
            f"dataset row count mismatch: reconstructed {cursor}, expected {expected_rows}"
        )
    if sum(len(part) for part in xs) != len(indices):
        raise ValueError("could not reconstruct every uncovered row")

    if not indices.size:
        return (
            np.empty((0, len(model.median)), dtype=np.float32),
            np.empty((0, 11), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            np.asarray([], dtype=str),
            np.asarray([], dtype=np.int64),
        )
    return (
        np.concatenate(xs),
        np.concatenate(bs),
        np.concatenate(cs),
        np.asarray(sources, dtype=str),
        np.asarray(offsets, dtype=np.int64),
    )


def run(root, day, evaluation_dir, refinement_dir, transform_path, output,
        cluster_threshold=None):
    root = Path(root)
    evaluation_dir = Path(evaluation_dir)
    refinement_dir = Path(refinement_dir)
    transform_path = Path(transform_path)
    output = Path(output)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root}")
    output_resolved = output.resolve()
    for source_dir in (evaluation_dir, refinement_dir):
        source_resolved = source_dir.resolve()
        if output_resolved == source_resolved or source_resolved in output_resolved.parents:
            raise ValueError("use an independent output directory; do not write inside evaluation or BRR artifacts")
    if root.resolve() in output_resolved.parents:
        raise ValueError("write audit outputs outside the raw dataset root")
    for path in (evaluation_dir, refinement_dir, transform_path):
        if not path.exists():
            raise FileNotFoundError(path)

    evaluation_report = json.loads(
        (evaluation_dir / "evaluation.json").read_text(encoding="utf-8")
    )
    refinement_report = json.loads(
        (refinement_dir / "report.json").read_text(encoding="utf-8")
    )
    if evaluation_report.get("day") != day or refinement_report.get("day") != day:
        raise ValueError("day does not match evaluation and BRR reports")
    if evaluation_report.get("status") != "completed" or refinement_report.get("status") != "completed":
        raise ValueError("evaluation and BRR reports must both be completed")

    with np.load(evaluation_dir / "daily_representatives.npz", allow_pickle=False) as f:
        reference = tuple(f[k] for k in ("actual_x", "actual_b", "actual_c"))
        mass = f["mass"]
    with np.load(evaluation_dir / "row_scores.npz", allow_pickle=False) as f:
        assigned = f["assigned"]
        nearest_actual = f["nearest_actual"]
        own = f["actual_assigned"]
        best = f["actual_global"]
    with np.load(refinement_dir / "uncovered_rows.npz", allow_pickle=False) as f:
        uncovered_indices = f["row_index"].astype(np.int64)
        stored_candidate = f["candidate"].astype(np.int64)
        stored_score = f["similarity"].astype(np.float64)

    n_raw_rows = int(evaluation_report["compression"]["counts"][0])
    n_representatives = len(mass)
    if len(assigned) != n_raw_rows:
        raise ValueError("row_scores length does not match evaluated raw-row count")
    if not (assigned.shape == nearest_actual.shape == own.shape == best.shape):
        raise ValueError("row_scores arrays are not aligned")

    brr_threshold = float(refinement_report["threshold"])
    effective_cluster_threshold = (
        brr_threshold if cluster_threshold is None else float(cluster_threshold)
    )
    target, score, valid = refine(
        assigned, nearest_actual, own, best, n_representatives, brr_threshold
    )
    expected_uncovered = np.flatnonzero(~valid)
    if not np.array_equal(uncovered_indices, expected_uncovered):
        raise ValueError("uncovered_rows.npz indices do not match the saved BRR scores")
    if not np.array_equal(stored_candidate, target[uncovered_indices]):
        raise ValueError("stored BRR candidate ids do not match recomputed mapping")
    if not np.allclose(stored_score, score[uncovered_indices], rtol=0.0, atol=1e-8):
        raise ValueError("stored BRR similarities do not match recomputed scores")
    if int(refinement_report["uncovered_rows"]) != len(uncovered_indices):
        raise ValueError("BRR report count does not match uncovered_rows.npz")

    with np.load(transform_path, allow_pickle=False) as f:
        model = Transform(*(f[k] for k in ("median", "scale", "center", "whitening")))
    x, b, c, source, offset = _reconstruct_uncovered_rows(
        root, day, uncovered_indices, model, n_raw_rows
    )

    if len(uncovered_indices):
        query = (x, b, c)
        recomputed_best, recomputed_own, recomputed_nearest = nearest(
            query, reference, assigned[uncovered_indices]
        )
        if not np.allclose(recomputed_best, best[uncovered_indices], rtol=0.0, atol=1e-6):
            raise ValueError("reconstructed rows do not reproduce saved global similarities")
        if not np.allclose(recomputed_own, own[uncovered_indices], rtol=0.0, atol=1e-6):
            raise ValueError("reconstructed rows do not reproduce saved assigned similarities")
        if not np.array_equal(recomputed_nearest, nearest_actual[uncovered_indices]):
            raise ValueError("reconstructed rows do not reproduce nearest representative ids")
        pairwise = mixed_similarity(x, b, c, x, b, c)
        pairwise = (pairwise + pairwise.T) / 2.0
        np.fill_diagonal(pairwise, 1.0)
    else:
        pairwise = np.empty((0, 0), dtype=np.float64)

    clusters = complete_link_clusters(pairwise, effective_cluster_threshold)
    summaries = summarize_complete_link_clusters(pairwise, clusters)

    cluster_ids = np.full(len(uncovered_indices), -1, dtype=np.int64)
    cluster_sizes = np.zeros(len(uncovered_indices), dtype=np.int64)
    cluster_medoids = np.full(len(uncovered_indices), -1, dtype=np.int64)
    cluster_rows = []
    for item in summaries:
        local_ids = np.asarray(item["members"], dtype=np.int64)
        cluster_ids[local_ids] = item["cluster_id"]
        cluster_sizes[local_ids] = item["size"]
        medoid_global = int(uncovered_indices[item["medoid_index"]])
        cluster_medoids[local_ids] = medoid_global
        partitions = [_partition_from_source(source[i]) for i in local_ids]
        attack_count = partitions.count("attacks")
        normal_count = partitions.count("normal")
        cluster_rows.append({
            **item,
            "medoid_row_index": medoid_global,
            "attack_rows_posthoc": attack_count,
            "normal_rows_posthoc": normal_count,
            "other_partition_rows_posthoc": len(local_ids) - attack_count - normal_count,
            "source_files": len(set(source[i] for i in local_ids)),
        })

    output.mkdir(parents=True, exist_ok=True)
    with (output / "uncovered_rows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "evaluation_row_index", "source_file", "file_row_offset", "partition_posthoc",
            "structural_representative_id", "nearest_actual_representative_id",
            "brr_candidate_representative_id", "brr_similarity",
            "residual_cluster_id", "cluster_size", "cluster_medoid_row_index",
        ])
        for i, row_index in enumerate(uncovered_indices):
            writer.writerow([
                int(row_index), source[i], int(offset[i]), _partition_from_source(source[i]),
                int(assigned[row_index]), int(nearest_actual[row_index]),
                int(stored_candidate[i]), float(stored_score[i]),
                int(cluster_ids[i]), int(cluster_sizes[i]), int(cluster_medoids[i]),
            ])

    with (output / "residual_clusters.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "cluster_id", "size", "medoid_evaluation_row_index",
            "minimum_pair_similarity", "mean_pair_similarity",
            "attack_rows_posthoc", "normal_rows_posthoc",
            "other_partition_rows_posthoc", "source_files",
        ])
        for item in cluster_rows:
            writer.writerow([
                item["cluster_id"], item["size"], item["medoid_row_index"],
                item["minimum_pair_similarity"], item["mean_pair_similarity"],
                item["attack_rows_posthoc"], item["normal_rows_posthoc"],
                item["other_partition_rows_posthoc"], item["source_files"],
            ])

    with (output / "pairwise_similarity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index_a", "row_index_b", "mixed_similarity", "same_complete_link_cluster"])
        for i in range(len(uncovered_indices)):
            for j in range(i + 1, len(uncovered_indices)):
                writer.writerow([
                    int(uncovered_indices[i]), int(uncovered_indices[j]),
                    float(pairwise[i, j]), bool(cluster_ids[i] == cluster_ids[j]),
                ])

    pair_values = pairwise[np.triu_indices(len(uncovered_indices), k=1)]
    partitions = [_partition_from_source(v) for v in source]
    report = {
        "status": "completed",
        "day": day,
        "raw_rows_evaluated": n_raw_rows,
        "uncovered_raw_rows": int(len(uncovered_indices)),
        "uncovered_fraction": float(len(uncovered_indices) / n_raw_rows) if n_raw_rows else 0.0,
        "existing_representatives": int(n_representatives),
        "brr_threshold": brr_threshold,
        "cluster_threshold": effective_cluster_threshold,
        "cluster_method": "deterministic agglomerative strict Complete-Link on exact mixed similarity",
        "strict_merge_rule": "minimum cross-cluster pair similarity must be strictly greater than the threshold",
        "labels_used_for_clustering": False,
        "partition_counts_posthoc": {
            "attacks": int(partitions.count("attacks")),
            "normal": int(partitions.count("normal")),
            "other": int(partitions.count("other")),
        },
        "pairwise_similarity": {
            "pairs": int(len(pair_values)),
            "pairs_strictly_above_threshold": int(np.count_nonzero(pair_values > effective_cluster_threshold)),
            "minimum": float(pair_values.min()) if len(pair_values) else None,
            "median": float(np.median(pair_values)) if len(pair_values) else None,
            "mean": float(pair_values.mean()) if len(pair_values) else None,
            "maximum": float(pair_values.max()) if len(pair_values) else None,
        },
        "clusters": {
            "count": int(len(cluster_rows)),
            "sizes": [int(item["size"]) for item in cluster_rows],
            "singleton_count": int(sum(item["size"] == 1 for item in cluster_rows)),
            "largest_cluster": int(max((item["size"] for item in cluster_rows), default=0)),
            "details": cluster_rows,
        },
        "validation": {
            "brr_indices_candidates_and_scores_match": True,
            "raw_rows_reconstructed_in_evaluation_order": int(len(uncovered_indices)),
            "recomputed_similarity_matches_saved_evaluation": True,
        },
        "outputs": [
            "uncovered_rows.csv", "residual_clusters.csv", "pairwise_similarity.csv", "report.json"
        ],
        "limitations": [
            "BRR uncovered entries are raw records, not existing graph vertices or representatives.",
            "Clusters are diagnostic only and are not inserted into the structural or temporal hierarchy.",
            "Partition metadata is inspected only after clustering; it is not used in feature extraction or clustering.",
            "Lack of representative coverage alone does not establish attack, anomaly, novelty, or data quality.",
            "Complete-Link groups are greedy and deterministic, but are not claimed to be a globally optimal partition.",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset/parquet"))
    parser.add_argument("--day", required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--transform", type=Path, default=Path("artifacts/preprocessing/transform.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cluster-threshold", type=float, default=None,
        help="Complete-Link threshold; defaults to the threshold recorded by BRR.",
    )
    args = parser.parse_args()
    run(args.root, args.day, args.evaluation, args.refinement,
        args.transform, args.output, args.cluster_threshold)


if __name__ == "__main__":
    main()
