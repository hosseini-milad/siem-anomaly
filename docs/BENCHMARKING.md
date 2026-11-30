# Reproducible Benchmarking

This utility records the execution environment and profiles the stages that are actually executed by the current chunk-level ablation runner.

## Install

From the repository root:

```bash
python -m pip install -r requirements-dev.txt
```

## 1. Capture the execution environment

```bash
python test/collect/collect_benchmark_tables.py env \
  --repo-root . \
  --data-path dataset/parquet \
  --output artifacts/benchmark/environment.json
```

The JSON report records CPU model and core/thread counts, OS and version, installed RAM, Python and library versions, Git branch/commit/working-tree state, and storage/filesystem information. RAM speed and physical disk model are best-effort fields and may be unavailable without elevated operating-system permissions.

## 2. Profile the 50k temporal ablation pilot

Use a fresh output directory for each run because the underlying ablation runner does not overwrite existing output directories:

```bash
python test/collect/collect_benchmark_tables.py profile-ablation \
  --root dataset/parquet \
  --day 2026-06-21 \
  --transform artifacts/preprocessing/transform.npz \
  --output artifacts/benchmark/profile_2026-06-21_50k_run1 \
  --sample-rows 50000 \
  --temporal-bins 5 \
  --chunk-size 10000 \
  --max-chunks 5
```

The profiler measures:

- Parquet reading, canonicalization, feature extraction, chronological ordering and temporal sampling.
- Application of the already-fitted ZCA transform.
- Indexed nearest-neighbour candidate search and sparse graph construction.
- The current scored C/Q/D representative-selection stage (HSARS-style selector).
- Direct SCRAC assignment.
- Chunk-level weighted quotient-graph construction.
- JSON/CSV artifact writes and total runner wall time.

The report includes stage call counts, elapsed seconds, sampled process Peak RSS and input-record throughput. Throughput denominators are the number of records entering each measured stage; stages may therefore process different record counts.

## Important scope and interpretation

- This command runs `scripts.run_ablation_study.run_ablation`, not the complete multi-day pipeline.
- The fitted ZCA artifact is loaded; fitting the ZCA transform is not timed by this command.
- Peak RSS is sampled every 20 ms with psutil. Very brief memory spikes can be missed; it is not an OS high-water-mark measurement.
- The read stage scans the logical day's Parquet partitions to build the requested sample. It does not read labels for clustering.
- The current ablation runner does **not** execute daily aggregation, monthly aggregation or the monthly quotient hierarchy. Those rows are explicitly marked `not_executed` in the JSON and must not be filled with estimates.
- The measured quotient-graph stage is the chunk-level quotient used by the ablation runner, not the monthly quotient.
- The JSON/CSV timing covers files written by this runner. Do not treat it as a measurement of every artifact-I/O path in the full pipeline.
- Keep generated reports, source data, mappings and graph artifacts local; do not commit them.

A separate instrumentation pass is required to measure the daily and monthly stages in `scripts.run_full_pipeline_batch` / `scripts.run_period_batch`.
