"""Evaluate component, reachability, path, spectral and bridge preservation.

Supports the actual repository pipeline outputs at three levels:
  chunk: representative graph -> chunk-level SCRAC components
  daily: block-diagonal chunk-component graph -> daily supercomponents
  monthly: block-diagonal daily quotient graphs -> monthly supercomponents

No attack/normal labels or raw Parquet records are read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import block_diag, load_npz, save_npz

from evaluation.topology_metrics import evaluate_topology_metrics


def _assignment_from_groups(node_count: int, groups: list[dict[str, Any]],
                             member_key: str) -> np.ndarray:
    assignment = np.full(node_count, -1, dtype=np.int64)
    for group_id, group in enumerate(groups):
        members = np.asarray(group[member_key], dtype=np.int64)
        if members.ndim != 1 or np.any(members < 0) or np.any(members >= node_count):
            raise ValueError(f"invalid {member_key} in group {group_id}")
        if np.any(assignment[members] >= 0):
            raise ValueError(f"duplicate node membership in {member_key}")
        assignment[members] = group_id
    if np.any(assignment < 0):
        missing = int(np.count_nonzero(assignment < 0))
        raise ValueError(f"hierarchy partition leaves {missing} source nodes unassigned")
    return assignment


def _evaluate(graph, assignment, *, sample_pairs, path_sources, spectral_k, seed):
    return evaluate_topology_metrics(
        graph, assignment, sample_pairs=sample_pairs, path_sources=path_sources,
        spectral_k=spectral_k, seed=seed,
    )


def evaluate_chunk_stage(structural_day: Path, output: Path, *,
                         sample_pairs: int, path_sources: int,
                         spectral_k: int, seed: int) -> dict[str, Any]:
    structural_day = Path(structural_day)
    manifest = json.loads((structural_day / "chunks.json").read_text(encoding="utf-8"))
    chunk_reports = []
    for item in manifest["chunks"]:
        chunk_id = item["chunk_id"]
        folder = structural_day / "chunks" / chunk_id
        graph = load_npz(folder / "adjacency.npz")
        with np.load(folder / "scrac.npz", allow_pickle=False) as data:
            assignment = data["assignment"]
        report, quotient = _evaluate(
            graph, assignment, sample_pairs=sample_pairs, path_sources=path_sources,
            spectral_k=spectral_k, seed=seed,
        )
        save_npz(output.parent / f"{output.stem}_{chunk_id}_quotient.npz", quotient)
        chunk_reports.append({"chunk_id": chunk_id, **report})
        print(f"evaluated {chunk_id}: {report['source_nodes']} nodes -> {report['quotient_nodes']} groups", flush=True)

    if not chunk_reports:
        raise ValueError(f"no chunks found in {structural_day}")
    bridge_count = sum(x["bridge_retention"]["reference_bridge_count"] for x in chunk_reports)
    retained_bridge_count = sum(x["bridge_retention"]["distinct_quotient_bridge_edges_supported_by_source_bridges"] for x in chunk_reports)
    bridge_weight = sum(x["bridge_retention"]["reference_bridge_weight"] for x in chunk_reports)
    retained_bridge_weight = sum(x["bridge_retention"]["retained_bridge_weight"] for x in chunk_reports)
    report = {
        "schema_version": 1, "status": "completed", "stage": "chunk",
        "scope": "independent within-chunk representative graphs; no cross-chunk edges are synthesized",
        "day": structural_day.name, "chunks_evaluated": len(chunk_reports),
        "totals": {
            "source_nodes": sum(x["source_nodes"] for x in chunk_reports),
            "quotient_nodes": sum(x["quotient_nodes"] for x in chunk_reports),
            "source_undirected_edges": sum(x["source_undirected_edges"] for x in chunk_reports),
            "reference_bridges": int(bridge_count),
            "retained_bridges": int(retained_bridge_count),
            "bridge_count_retention_rate": (retained_bridge_count / bridge_count if bridge_count else None),
            "reference_bridge_weight": float(bridge_weight),
            "retained_bridge_weight": float(retained_bridge_weight),
            "bridge_weight_retention_rate": (retained_bridge_weight / bridge_weight if bridge_weight else None),
        },
        "per_chunk": chunk_reports,
        "limitations": [
            "Chunk graphs are evaluated independently because the current pipeline does not construct cross-chunk representative edges at this stage.",
            "Do not interpret the sum of per-chunk connected-component counts as a global daily graph with cross-chunk connectivity.",
        ],
    }
    return report


def evaluate_daily_stage(structural_day: Path, evaluation_day: Path, output: Path, *,
                         sample_pairs: int, path_sources: int,
                         spectral_k: int, seed: int) -> tuple[dict[str, Any], Any]:
    structural_day, evaluation_day = Path(structural_day), Path(evaluation_day)
    source_graph = load_npz(evaluation_day / "component_quotient.npz")
    hierarchy = json.loads((structural_day / "hierarchy.json").read_text(encoding="utf-8"))
    daily_groups = hierarchy["levels"]["day"]
    assignment = _assignment_from_groups(source_graph.shape[0], daily_groups,
                                          "child_component_indices")
    report, quotient = _evaluate(
        source_graph, assignment, sample_pairs=sample_pairs, path_sources=path_sources,
        spectral_k=spectral_k, seed=seed,
    )
    stored = load_npz(evaluation_day / "daily_quotient.npz")
    if quotient.shape != stored.shape:
        raise ValueError("reconstructed daily quotient shape does not match evaluation/daily_quotient.npz")
    difference = quotient - stored
    difference.eliminate_zeros()
    if difference.nnz and not np.allclose(difference.data, 0.0, atol=1e-9, rtol=1e-9):
        raise ValueError("reconstructed daily quotient does not match evaluation/daily_quotient.npz")
    result = {
        "schema_version": 1, "status": "completed", "stage": "daily",
        "day": structural_day.name,
        "source_graph": "evaluation-day/component_quotient.npz",
        "quotient_cross_check": "reconstructed H.T @ component_quotient @ H matches stored daily_quotient.npz",
        "scope": "chunk-level SCRAC component graph contracted into daily supercomponents; source graph has no cross-chunk edges",
        "metrics": report,
        "limitations": [
            "Daily connectivity is evaluated on the observed block-diagonal union of within-chunk component graphs.",
            "The current pipeline does not create cross-chunk graph edges before daily aggregation; feature-based daily grouping can therefore merge previously disconnected components, which is explicitly measured.",
        ],
    }
    return result, quotient


def evaluate_monthly_stage(evaluation_root: Path, monthly_folder: Path, output: Path, *,
                           sample_pairs: int, path_sources: int,
                           spectral_k: int, seed: int) -> tuple[dict[str, Any], Any]:
    evaluation_root, monthly_folder = Path(evaluation_root), Path(monthly_folder)
    components_path = monthly_folder / "monthly_components.npz"
    with np.load(components_path, allow_pickle=False) as data:
        child_day = data["child_day"].astype(str)
        child_daily_id = data["child_daily_representative"].astype(np.int64)
        child_assignment = data["child_assignment"].astype(np.int64)
    if not (len(child_day) == len(child_daily_id) == len(child_assignment)):
        raise ValueError("monthly child mapping arrays have inconsistent lengths")

    days = sorted(np.unique(child_day).tolist())
    daily_graphs = []
    offsets: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    total_nodes = 0
    for day in days:
        graph_path = evaluation_root / day / "daily_quotient.npz"
        if not graph_path.is_file():
            raise FileNotFoundError(f"missing daily quotient graph for {day}: {graph_path}")
        graph = load_npz(graph_path).tocsr()
        offsets[day] = total_nodes
        node_counts[day] = graph.shape[0]
        daily_graphs.append(graph)
        total_nodes += graph.shape[0]

    assignment = np.full(total_nodes, -1, dtype=np.int64)
    for day, daily_id, monthly_id in zip(child_day, child_daily_id, child_assignment):
        if day not in offsets:
            raise ValueError(f"unknown day in monthly mapping: {day}")
        local_count = node_counts[day]
        if daily_id < 0 or daily_id >= local_count:
            raise ValueError(f"daily representative ID {daily_id} is out of range for {day}")
        global_id = offsets[day] + int(daily_id)
        if assignment[global_id] >= 0:
            raise ValueError(f"duplicate monthly child mapping for {day}, daily representative {daily_id}")
        assignment[global_id] = int(monthly_id)
    if np.any(assignment < 0):
        raise ValueError(f"monthly mapping leaves {int(np.count_nonzero(assignment < 0))} daily nodes unassigned")

    source_graph = block_diag(daily_graphs, format="csr", dtype=np.float64)
    report, quotient = _evaluate(
        source_graph, assignment, sample_pairs=sample_pairs, path_sources=path_sources,
        spectral_k=spectral_k, seed=seed,
    )
    result = {
        "schema_version": 1, "status": "completed", "stage": "monthly",
        "month": monthly_folder.name,
        "days_included": days,
        "source_graph": "block-diagonal union of each included day's daily_quotient.npz",
        "quotient_graph": "monthly quotient reconstructed from monthly_components.npz child_assignment",
        "quotient_nodes": int(quotient.shape[0]),
        "scope": "monthly grouping of daily supercomponents; no inter-day graph edges are present in the current pipeline",
        "metrics": report,
        "limitations": [
            "No cross-day similarity edges are currently materialized in the reference graph; the source graph is the block-diagonal union of observed daily quotient graphs.",
            "Monthly groups may combine nodes from disconnected days; any induced reachability is reported as artificial connectivity rather than treated as observed network reachability.",
        ],
    }
    return result, quotient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("chunk", "daily", "monthly"), required=True)
    parser.add_argument("--structural-day", type=Path,
                        help="Full-pipeline structural/<YYYY-MM-DD> folder (chunk/daily stages)")
    parser.add_argument("--evaluation-day", type=Path,
                        help="Full-pipeline evaluation/<YYYY-MM-DD> folder (daily stage)")
    parser.add_argument("--evaluation-root", type=Path,
                        help="Full-pipeline evaluation root (monthly stage)")
    parser.add_argument("--monthly-folder", type=Path,
                        help="period_batch/monthly/<YYYY-MM> folder (monthly stage)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-pairs", type=int, default=5000)
    parser.add_argument("--path-sources", type=int, default=64)
    parser.add_argument("--spectral-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.sample_pairs < 1 or args.path_sources < 1 or args.spectral_k < 1:
        parser.error("sample-pairs, path-sources and spectral-k must be positive")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    quotient = None
    if args.stage == "chunk":
        if args.structural_day is None:
            parser.error("--structural-day is required for --stage chunk")
        report = evaluate_chunk_stage(args.structural_day, args.output,
            sample_pairs=args.sample_pairs, path_sources=args.path_sources,
            spectral_k=args.spectral_k, seed=args.seed)
    elif args.stage == "daily":
        if args.structural_day is None or args.evaluation_day is None:
            parser.error("--structural-day and --evaluation-day are required for --stage daily")
        report, quotient = evaluate_daily_stage(args.structural_day, args.evaluation_day,
            args.output, sample_pairs=args.sample_pairs, path_sources=args.path_sources,
            spectral_k=args.spectral_k, seed=args.seed)
    else:
        if args.evaluation_root is None or args.monthly_folder is None:
            parser.error("--evaluation-root and --monthly-folder are required for --stage monthly")
        report, quotient = evaluate_monthly_stage(args.evaluation_root, args.monthly_folder,
            args.output, sample_pairs=args.sample_pairs, path_sources=args.path_sources,
            spectral_k=args.spectral_k, seed=args.seed)

    if quotient is not None:
        quotient_path = args.output.with_name(args.output.stem + "_quotient.npz")
        save_npz(quotient_path, quotient)
        report["quotient_artifact"] = str(quotient_path)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "stage": report["stage"],
                      "output": str(args.output),
                      "quotient_artifact": report.get("quotient_artifact")}, indent=2))


if __name__ == "__main__":
    main()
