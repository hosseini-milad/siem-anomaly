"""Run controlled, label-blind C/Q/D, capacity and quotient-graph ablations.

Default mode processes a deterministic 50k sample across five equal-duration
time bins (five 10k chunks). Use --full-day --max-chunks 0 only when a full-day
experiment is intended. Raw source labels are never inspected.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from evaluation.ablation import (
    evaluate_graph_ablations,
    graph_summary,
    quotient_graph,
)
from graph.direct_scrac import direct_scrac
from graph.pilot import chunks
from graph.sparse import build_indexed_graph
from preprocessing.reduction import select_representatives_scored
from preprocessing.transform import Transform


VARIANTS = (
    ("full_model", "C + Q + D; hard capacity; weighted quotient with diagonal"),
    ("w/o_structural_score", "Disable weighted-degree structural centrality C"),
    ("w/o_rarity_score", "Disable anchor-novelty rarity score Q"),
    ("w/o_diversity_score", "Disable selected-set diversity score D"),
    ("w/o_hard_capacity", "Disable hard K=200; retain cubic penalty reference K=200"),
    ("induced_subgraph", "One feature medoid per SCRAC group; retain induced original edges"),
    ("without_diagonal", "Remove quotient diagonal containing internal edge weight"),
)


def _load_transform(path: Path) -> Transform:
    with np.load(path, allow_pickle=False) as f:
        return Transform(*(f[k] for k in ("median", "scale", "center", "whitening")))


def _selection(x, b, c, structural, args, chunk_index, *, use_c=True, use_q=True, use_d=True):
    n = len(x)
    budget = max(1, int(np.ceil(n * args.representative_ratio)))
    anchor_count = max(1, min(256, budget // 4))
    return select_representatives_scored(
        x, b, c, structural_score=structural,
        ratio=args.representative_ratio,
        seed=args.seed + chunk_index,
        block=args.block_size,
        anchors=anchor_count,
        use_structural=use_c,
        use_rarity=use_q,
        use_diversity=use_d,
        structural_weight=args.structural_weight,
        rarity_weight=args.rarity_weight,
        diversity_weight=args.diversity_weight,
        threshold=args.edge_threshold,
    )


def _run_scrac(x, b, c, mass, adjacency, selected, args, chunk_index, enforce_capacity=True):
    _, topology = connected_components(adjacency, directed=False)
    assignment, stats = direct_scrac(
        x, b, c, mass,
        threshold=args.complete_link_threshold,
        capacity=args.capacity,
        lambda_size=args.lambda_size,
        acceptance_threshold=args.acceptance_threshold,
        topology_labels=topology,
        seed=args.seed + chunk_index,
        enforce_capacity=enforce_capacity,
    )
    if assignment.shape != (len(x),) or np.any(assignment < 0):
        raise RuntimeError("SCRAC returned an incomplete assignment")
    if int(np.sum(mass)) != int(np.sum(stats["group_mass_raw_rows"])):
        raise RuntimeError("SCRAC raw-row mass conservation failed")
    return assignment, stats


def _selection_metrics(selected):
    similarity = np.asarray(selected["similarity"], dtype=np.float64)
    covered = np.asarray(selected["covered"], dtype=bool)
    return {
        "priority_representatives": int(len(selected["indices"])),
        "selection_coverage": float(covered.mean()),
        "selection_mean_similarity": float(similarity.mean()),
        "selection_p05_similarity": float(np.percentile(similarity, 5)),
        "rare_proxy_count": int(selected["rare_proxy_count"]),
        "rare_proxy_coverage": float(selected["rare_proxy_coverage"]),
        "rare_proxy_selected_fraction": float(selected["rare_proxy_selected_fraction"]),
        "selection_weights": selected["component_weights"],
    }


def _record(variant, description, chunk_index, raw_rows, mass, selected,
            assignment, scrac, original_graph, output_graph, graph_kind,
            quotient_metrics, runtime, shared_graph_seconds, raw_candidates,
            representative_candidates, extra=None):
    sizes = np.asarray(scrac["group_sizes"], dtype=np.int64)
    group_mass = np.asarray(scrac["group_mass_raw_rows"], dtype=np.float64)
    raw_mass_conserved = bool(
        np.isclose(group_mass.sum(), np.asarray(mass, dtype=np.float64).sum())
    )
    original_weight = original_graph["total_undirected_weight"]
    output_weight = output_graph["total_undirected_weight"]
    record = {
        "variant": variant,
        "description": description,
        "chunk_index": int(chunk_index),
        "raw_rows": int(raw_rows),
        "raw_representatives": int(len(mass)),
        **_selection_metrics(selected),
        "scrac_groups": int(scrac["groups"]),
        "singleton_groups": int(scrac["singleton_groups"]),
        "p95_group_size": float(np.percentile(sizes, 95)),
        "max_group_size": int(sizes.max(initial=0)),
        "median_group_raw_mass": float(np.median(group_mass)),
        "p95_group_raw_mass": float(np.percentile(group_mass, 95)),
        "max_group_raw_mass": float(group_mass.max(initial=0.0)),
        "capacity": int(scrac["capacity_reference_for_penalty"]),
        "hard_capacity_enforced": bool(scrac["hard_capacity_enforced"]),
        "capacity_violations": int(scrac["capacity_violations"]),
        "capacity_violation_rate": float(scrac["capacity_violations"] / max(1, scrac["groups"])),
        "minimum_pair_similarity": scrac["minimum_pair_similarity"],
        "raw_mass_conserved": raw_mass_conserved,
        "graph_kind": graph_kind,
        "original_graph_nodes": int(original_graph["nodes"]),
        "original_graph_edges": int(original_graph["undirected_edges"]),
        "original_graph_weight": float(original_weight),
        "output_graph_nodes": int(output_graph["nodes"]),
        "output_graph_edges": int(output_graph["undirected_edges"]),
        "output_graph_weight": float(output_weight),
        "output_graph_weight_loss": float(max(0.0, original_weight - output_weight)),
        "output_graph_internal_weight": float(output_graph["internal_weight"]),
        "output_graph_external_weight": float(output_graph["external_weight"]),
        "output_graph_components": int(output_graph["connected_components"]),
        "output_graph_isolates": int(output_graph["isolated_nodes"]),
        "weight_retention_fraction": float(output_weight / original_weight) if original_weight > 0 else None,
        "quotient_weight_conservation_error": float(quotient_metrics["weight_conservation_error"]),
        "shared_raw_graph_seconds": float(shared_graph_seconds),
        "raw_graph_candidates": int(raw_candidates),
        "representative_graph_candidates": int(representative_candidates),
        "runtime_seconds": float(runtime),
    }
    if extra:
        record.update(extra)
    return record


def _run_selection_variant(variant, description, data, model, args, chunk_index,
                           raw_graph, raw_candidates, raw_graph_seconds,
                           *, use_c=True, use_q=True, use_d=True,
                           enforce_capacity=True):
    started = time.perf_counter()
    x = model.apply(data[:, :11])
    b, c = data[:, 11:22], data[:, 22:25]
    structural = np.asarray(raw_graph.sum(axis=1)).ravel()
    selected = _selection(
        x, b, c, structural, args, chunk_index,
        use_c=use_c, use_q=use_q, use_d=use_d,
    )
    ids = np.asarray(selected["indices"], dtype=np.int64)
    rx, rb, rc = x[ids], b[ids], c[ids]
    mass = np.asarray(selected["multiplicity"], dtype=np.int64)
    if int(mass.sum()) != len(data):
        raise RuntimeError("representative multiplicities do not conserve raw rows")

    graph_started = time.perf_counter()
    adjacency, candidate_count = build_indexed_graph(
        rx, rb, rc, k=args.graph_k, cap=args.degree_cap,
        threshold=args.edge_threshold, block=args.block_size,
        pool=args.candidate_pool, eps=args.candidate_eps,
    )
    graph_seconds = time.perf_counter() - graph_started
    original_graph = graph_summary(adjacency)
    assignment, scrac = _run_scrac(
        rx, rb, rc, mass, adjacency, selected, args, chunk_index,
        enforce_capacity=enforce_capacity,
    )
    q = quotient_graph(adjacency, assignment)
    q_summary = graph_summary(q)
    q_summary["weight_conservation_error"] = (
        q_summary["total_undirected_weight"] - original_graph["total_undirected_weight"]
    )
    record = _record(
        variant, description, chunk_index, len(data), mass, selected,
        assignment, scrac, original_graph, q_summary, "weighted_quotient",
        q_summary, time.perf_counter() - started, raw_graph_seconds,
        raw_candidates, candidate_count,
        extra={"representative_graph_seconds": float(graph_seconds)},
    )
    return record, {
        "x": rx, "b": rb, "c": rc, "mass": mass,
        "adjacency": adjacency, "selected": selected,
        "assignment": assignment, "scrac": scrac,
        "original_graph": original_graph, "quotient_summary": q_summary,
        "representative_candidates": candidate_count,
        "representative_graph_seconds": graph_seconds,
    }


def _run_capacity_ablation(full, args, chunk_index, raw_rows, raw_graph_seconds, raw_candidates):
    started = time.perf_counter()
    assignment, scrac = _run_scrac(
        full["x"], full["b"], full["c"], full["mass"],
        full["adjacency"], full["selected"], args, chunk_index,
        enforce_capacity=False,
    )
    q = quotient_graph(full["adjacency"], assignment)
    q_summary = graph_summary(q)
    q_summary["weight_conservation_error"] = (
        q_summary["total_undirected_weight"]
        - full["original_graph"]["total_undirected_weight"]
    )
    return _record(
        "w/o_hard_capacity", VARIANTS[4][1], chunk_index, raw_rows,
        full["mass"], full["selected"], assignment, scrac,
        full["original_graph"], q_summary, "weighted_quotient", q_summary,
        time.perf_counter() - started, raw_graph_seconds, raw_candidates,
        full["representative_candidates"],
    )


def _graph_only_record(variant, description, full, chunk_index, raw_rows,
                       raw_graph_seconds, raw_candidates, graph_metrics,
                       graph_kind, runtime_seconds=0.0, extra=None):
    q_error = full["quotient_summary"]["weight_conservation_error"]
    return _record(
        variant, description, chunk_index, raw_rows, full["mass"],
        full["selected"], full["assignment"], full["scrac"],
        full["original_graph"], graph_metrics, graph_kind,
        {"weight_conservation_error": q_error},
        runtime_seconds, raw_graph_seconds, raw_candidates,
        full["representative_candidates"], extra=extra,
    )


def _aggregate(records):
    by_variant = defaultdict(list)
    for item in records:
        by_variant[item["variant"]].append(item)

    summaries = []
    for variant, description in VARIANTS:
        rows = by_variant.get(variant, [])
        if not rows:
            continue
        total_nodes = sum(r["original_graph_nodes"] for r in rows)
        total_raw = sum(r["raw_rows"] for r in rows)
        total_original_weight = sum(r["original_graph_weight"] for r in rows)
        total_output_weight = sum(r["output_graph_weight"] for r in rows)
        group_sizes = [r["p95_group_size"] for r in rows]
        summaries.append({
            "variant": variant,
            "description": description,
            "chunks": len(rows),
            "raw_rows": total_raw,
            "raw_representatives": sum(r["raw_representatives"] for r in rows),
            "priority_representatives": sum(r["priority_representatives"] for r in rows),
            "selection_coverage": float(np.average(
                [r["selection_coverage"] for r in rows],
                weights=[max(1, r["raw_rows"]) for r in rows],
            )),
            "selection_mean_similarity": float(np.average(
                [r["selection_mean_similarity"] for r in rows],
                weights=[max(1, r["raw_rows"]) for r in rows],
            )),
            "mean_chunk_p05_similarity": float(np.mean(
                [r["selection_p05_similarity"] for r in rows]
            )),
            "rare_proxy_coverage": float(np.average(
                [r["rare_proxy_coverage"] for r in rows],
                weights=[max(1, r["raw_rows"]) for r in rows],
            )),
            "rare_proxy_selected_fraction": float(np.average(
                [r["rare_proxy_selected_fraction"] for r in rows],
                weights=[max(1, r["raw_rows"]) for r in rows],
            )),
            "scrac_groups": sum(r["scrac_groups"] for r in rows),
            "singleton_groups": sum(r["singleton_groups"] for r in rows),
            "mean_chunk_p95_group_size": float(np.mean(group_sizes)),
            "mean_p95_group_raw_mass": float(np.mean([r["p95_group_raw_mass"] for r in rows])),
            "max_group_raw_mass": max(r["max_group_raw_mass"] for r in rows),
            "max_group_size": max(r["max_group_size"] for r in rows),
            "capacity_violations": sum(r["capacity_violations"] for r in rows),
            "capacity_violation_rate": float(
                sum(r["capacity_violations"] for r in rows)
                / max(1, sum(r["scrac_groups"] for r in rows))
            ),
            "raw_mass_conserved": all(r["raw_mass_conserved"] for r in rows),
            "output_graph_kind": rows[0]["graph_kind"],
            "output_graph_nodes": sum(r["output_graph_nodes"] for r in rows),
            "output_graph_edges": sum(r["output_graph_edges"] for r in rows),
            "output_graph_weight": total_output_weight,
            "output_graph_weight_loss": sum(r["output_graph_weight_loss"] for r in rows),
            "lost_internal_weight": sum(r.get("lost_internal_weight", 0.0) for r in rows),
            "internal_weight": sum(r["output_graph_internal_weight"] for r in rows),
            "external_weight": sum(r["output_graph_external_weight"] for r in rows),
            "weight_retention_fraction": (
                total_output_weight / total_original_weight
                if total_original_weight > 0 else None
            ),
            "quotient_weight_conservation_error_sum": sum(
                r["quotient_weight_conservation_error"] for r in rows
            ),
            "output_graph_components": sum(r["output_graph_components"] for r in rows),
            "output_graph_isolates": sum(r["output_graph_isolates"] for r in rows),
            "output_graph_isolate_fraction": (
                sum(r["output_graph_isolates"] for r in rows)
                / max(1, sum(r["output_graph_nodes"] for r in rows))
            ),
            "runtime_seconds": sum(r["runtime_seconds"] for r in rows),
            "shared_raw_graph_seconds": sum(r["shared_raw_graph_seconds"] for r in rows),
        })
    return summaries


def run_ablation(root, day, transform_path, output, args):
    wall_started = time.perf_counter()
    root, output = Path(root), Path(output)
    output_resolved = output.resolve()
    root_resolved = root.resolve()
    if (output_resolved == root_resolved
            or root_resolved in output_resolved.parents
            or output_resolved in root_resolved.parents):
        raise ValueError("output must be separate from the raw dataset root and its parents")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"output directory already exists: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    model = _load_transform(Path(transform_path))
    iterator = chunks(
        root, day, batch_size=args.chunk_size,
        sample_rows=None if args.full_day else args.sample_rows,
        temporal_bins=args.temporal_bins, seed=args.seed,
        feature_only=True, return_metadata=False,
    )
    if args.max_chunks > 0:
        iterator = islice(iterator, args.max_chunks)

    details = []
    for chunk_index, data in enumerate(iterator):
        x = model.apply(data[:, :11])
        b, c = data[:, 11:22], data[:, 22:25]

        # Structural centrality is measured on the label-blind local kNN graph
        # before the 10% representative reduction.
        raw_graph_started = time.perf_counter()
        raw_graph, raw_candidates = build_indexed_graph(
            x, b, c, k=args.graph_k, cap=args.degree_cap,
            threshold=args.edge_threshold, block=args.block_size,
            pool=args.candidate_pool, eps=args.candidate_eps,
        )
        raw_graph_seconds = time.perf_counter() - raw_graph_started

        # Full C+Q+D model.
        full_record, full = _run_selection_variant(
            "full_model", VARIANTS[0][1], data, model, args, chunk_index,
            raw_graph, raw_candidates, raw_graph_seconds,
            use_c=True, use_q=True, use_d=True, enforce_capacity=True,
        )
        details.append(full_record)

        # Single-component ablations; every other setting and seed is held fixed.
        for variant, description, flags in (
            ("w/o_structural_score", VARIANTS[1][1], (False, True, True)),
            ("w/o_rarity_score", VARIANTS[2][1], (True, False, True)),
            ("w/o_diversity_score", VARIANTS[3][1], (True, True, False)),
        ):
            record, _ = _run_selection_variant(
                variant, description, data, model, args, chunk_index,
                raw_graph, raw_candidates, raw_graph_seconds,
                use_c=flags[0], use_q=flags[1], use_d=flags[2],
                enforce_capacity=True,
            )
            details.append(record)

        # Hard-capacity ablation reuses the exact full-model representatives and graph.
        details.append(_run_capacity_ablation(
            full, args, chunk_index, len(data), raw_graph_seconds, raw_candidates
        ))

        # Graph-representation controls keep the full-model partition fixed.
        graph_ablation_started = time.perf_counter()
        graph_variants = evaluate_graph_ablations(
            full["adjacency"], full["assignment"],
            full["x"], full["b"], full["c"],
        )
        graph_ablation_seconds = time.perf_counter() - graph_ablation_started
        details.append(_graph_only_record(
            "induced_subgraph", VARIANTS[5][1], full, chunk_index,
            len(data), raw_graph_seconds, raw_candidates,
            graph_variants["induced_subgraph"], "induced_subgraph",
            runtime_seconds=graph_ablation_seconds / 2.0,
            extra={"induced_medoid_nodes": graph_variants["induced_subgraph"]["medoid_nodes"],
                   "graph_ablation_shared_seconds": graph_ablation_seconds},
        ))
        details.append(_graph_only_record(
            "without_diagonal", VARIANTS[6][1], full, chunk_index,
            len(data), raw_graph_seconds, raw_candidates,
            graph_variants["without_diagonal"], "quotient_without_diagonal",
            runtime_seconds=graph_ablation_seconds / 2.0,
            extra={"lost_internal_weight": graph_variants["without_diagonal"]["lost_internal_weight"],
                   "graph_ablation_shared_seconds": graph_ablation_seconds},
        ))

        # Shared local-graph time is recorded separately from each variant.
        if not details:
            raise RuntimeError("no ablation records were produced")

    if not details:
        raise ValueError(f"no chunks found for day {day}")

    summary = _aggregate(details)
    report = {
        "schema_version": 1,
        "status": "completed",
        "label_blind": True,
        "labels_read": False,
        "label_columns_requested": False,
        "source_paths_returned_to_runner": False,
        "partition_directories_used_only_for_file_discovery": True,
        "day": day,
        "sample": {
            "method": "full day" if args.full_day else "proportional uniform sample across equal-duration temporal bins",
            "sample_rows_requested": None if args.full_day else args.sample_rows,
            "sample_rows_processed": sum(
                next(r["raw_rows"] for r in details if r["chunk_index"] == i)
                for i in sorted({r["chunk_index"] for r in details})
            ),
            "temporal_bins": None if args.full_day else args.temporal_bins,
            "chunk_size": args.chunk_size,
            "chunks_processed": len({r["chunk_index"] for r in details}),
            "max_chunks": args.max_chunks,
            "seed": args.seed,
        },
        "selection": {
            "method": "greedy C-Q-D weighted score",
            "weights": {
                "structural": args.structural_weight,
                "rarity": args.rarity_weight,
                "diversity": args.diversity_weight,
            },
            "structural_definition": "log-normalized weighted degree centrality of the local indexed mixed-similarity kNN graph",
            "rarity_definition": "low maximum mixed similarity to a fixed random anchor set",
            "diversity_definition": "low maximum mixed similarity to representatives selected so far",
            "representative_ratio": args.representative_ratio,
            "weights_status": "provisional experimental weights; not yet empirically validated",
        },
        "graph": {
            "backend": "scipy cKDTree candidates with exact mixed-similarity reranking",
            "k": args.graph_k,
            "degree_cap": args.degree_cap,
            "threshold_strictly_greater_than": args.edge_threshold,
            "candidate_pool": args.candidate_pool,
            "candidate_eps": args.candidate_eps,
        },
        "scrac": {
            "complete_link_threshold_strictly_greater_than": args.complete_link_threshold,
            "capacity_reference": args.capacity,
            "lambda_size": args.lambda_size,
            "acceptance_threshold": args.acceptance_threshold,
            "no_hard_capacity_policy": "hard gate disabled; cubic penalty continues using the same K reference",
        },
        "graph_ablation_definitions": {
            "induced_subgraph": "one max-mean-mixed-similarity medoid per SCRAC group; retain only original edges between medoids",
            "without_diagonal": "set weighted quotient diagonal to zero; diagonal/2 is internal undirected edge weight",
        },
        "summary": summary,
        "per_chunk": details,
        "limitations": [
            "This is an experimental ablation harness; it does not change production defaults.",
            "Structural centrality is measured on an approximate indexed kNN graph; candidate recall must be validated independently.",
            "The C-Q-D weights are provisional and must not be presented as paper-derived without a supporting source.",
            "The induced-subgraph control uses one feature medoid per final group and intentionally discards non-medoid incident edges.",
            "Without-diagonal is a negative control that intentionally loses internal edge weight.",
            "A 50k temporal sample is a pilot, not a substitute for independent multi-day evaluation.",
            "The runner stops after chunk-level SCRAC and graph-representation diagnostics; it does not rebuild the daily/monthly/yearly temporal hierarchy.",
            "Peak RSS, path stretch and spectral distortion are not measured by this first ablation runner.",
            "The subsequent Direct SCRAC internal priority-seed selector remains the existing fixed selector; C/Q/D toggles apply to the initial raw-chunk representative reduction.",
        ],
        "variant_runtime_seconds_sum": float(sum(r["runtime_seconds"] for r in details)),
        "shared_raw_graph_seconds_total": float(sum(
            next(r["shared_raw_graph_seconds"] for r in details if r["chunk_index"] == i)
            for i in sorted({r["chunk_index"] for r in details})
        )),
        "runtime_seconds": float(time.perf_counter() - wall_started),
    }

    report_path = output / "ablation_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    summary_path = output / "ablation_summary.csv"
    if summary:
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset/parquet"))
    parser.add_argument("--day", default="2026-06-21")
    parser.add_argument("--transform", type=Path, default=Path("artifacts/preprocessing/transform.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-rows", type=int, default=50000)
    parser.add_argument("--temporal-bins", type=int, default=5)
    parser.add_argument("--full-day", action="store_true")
    parser.add_argument("--max-chunks", type=int, default=5,
                        help="0 processes all chunks; default processes five 10k chunks")
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--representative-ratio", type=float, default=.10)
    parser.add_argument("--graph-k", type=int, default=12)
    parser.add_argument("--degree-cap", type=int, default=20)
    parser.add_argument("--edge-threshold", type=float, default=.85)
    parser.add_argument("--complete-link-threshold", type=float, default=.85)
    parser.add_argument("--capacity", type=int, default=200)
    parser.add_argument("--lambda-size", type=float, default=.20)
    parser.add_argument("--acceptance-threshold", type=float, default=.75)
    parser.add_argument("--structural-weight", type=float, default=.35)
    parser.add_argument("--rarity-weight", type=float, default=.25)
    parser.add_argument("--diversity-weight", type=float, default=.40)
    parser.add_argument("--candidate-pool", type=int, default=64)
    parser.add_argument("--candidate-eps", type=float, default=.2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.sample_rows < 1 or args.temporal_bins < 1 or args.chunk_size < 1:
        parser.error("sample rows, temporal bins and chunk size must be positive")
    if args.max_chunks < 0:
        parser.error("max-chunks must be zero (all) or a positive integer")
    if not 0 < args.representative_ratio <= 1:
        parser.error("representative-ratio must be in (0, 1]")
    if args.capacity < 1 or args.graph_k < 1 or args.degree_cap < 1:
        parser.error("capacity, graph-k and degree-cap must be positive")
    if args.full_day and args.max_chunks != 0:
        parser.error("--full-day requires --max-chunks 0; use sample mode for a bounded pilot")
    report = run_ablation(args.root, args.day, args.transform, args.output, args)
    print(json.dumps({
        "status": report["status"],
        "day": report["day"],
        "chunks_processed": report["sample"]["chunks_processed"],
        "summary": report["summary"],
        "report": str(Path(args.output) / "ablation_report.json"),
        "csv": str(Path(args.output) / "ablation_summary.csv"),
    }, indent=2))


if __name__ == "__main__":
    main()
