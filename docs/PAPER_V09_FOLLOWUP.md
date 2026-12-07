# Paper V09 follow-up: historical costs, faster SCRAC and reproducibility

This branch builds on the V08 benchmark branch. No production code is replaced.
Historical data and artifacts remain local. The blocked implementation changes
computation, not the scoring rule, input order, priority selection, strict
complete-link threshold, tie convention or capacity. Floating-point parity must
be checked on real inputs. No speed/quality improvement is claimed until measured.
The complete-link baseline uses condensed distances and the same threshold/capacity.
It has no graph guard in this daily-descriptor experiment, matching daily SCRAC.

## Safe checkout on Windows PowerShell
Run from the original project directory, even if it is dirty:

    git fetch origin experiment/paper-v09-scalability-repro
    git worktree add --detach ..\SIEM_V09_TEST origin/experiment/paper-v09-scalability-repro
    cd ..\SIEM_V09_TEST
    python -m pip install -r requirements-dev.txt
    python -m pytest tests/test_paper_v09.py -q --basetemp=artifacts/pytest_v09

Use absolute paths to the original data/artifacts. Do not copy raw data. Set:

    $old = "F:\PY\Server\SIEM_ANOMALY"
    $run = "$old\artifacts\full_pipeline_run"
    $data = "$old\dataset\parquet"
    $transform = "$old\artifacts\preprocessing\transform.npz"

## 1 Historical extraction (no recomputation)
    python -m scripts.paper_runtime_repro collect --pipeline-root "$run" --output artifacts/v09/historical

Reads structural/report.json, hierarchy.json, evaluation.json and BRR report.json.
Reports disjoint current on-disk artifact categories, including mappings; historical
source bytes come from evaluation reports. The sum of daily measured stage times
is not total wall clock. Monthly time and historic RSS are unavailable. Daily
hierarchy is included in structural time, not an additional stage to sum.

## 2 Scalability and parity
    python -m scripts.run_scrac_scalability run --pipeline-root "$run" --days 2026-06-24 --sizes 1000 2500 5000 --seeds 42 --output artifacts/v09/scale_smoke
    python -m scripts.run_scrac_scalability run --pipeline-root "$run" --days 2026-06-24 2026-07-06 --sizes 1000 2500 5000 10000 20000 --seeds 42 43 44 --tune --output artifacts/v09/scale_main

Inputs are existing daily component descriptors (atoms.npz), not raw rows.
Nested deterministic subsets are identical for the three methods at each size,
seed and day. One isolated Python subprocess per method, one BLAS thread by
default, assignment time including priority selection, sampled RSS every 20 ms,
baseline and incremental RSS. Quality metrics excluded from assignment timing.
If a method exceeds timeout (default 900 s) or the conservative linkage memory
guard (default 4 GiB), its status is retained, not omitted; 20k Complete-Link may
be skipped. If the machine has enough RAM, set --linkage-memory-gib 8 explicitly.
Quality compares a retained descriptor medoid; its mass-weighted coverage is a
proxy and is not raw-record coverage. Paired comparison reports speedups against
the original only when canonical partitions match. No results are substituted.
Optional tuning uses a separate calibration day 2026-06-22 (2500 descriptors):
one-factor-at-a-time parameter grid. Alternatives in threshold/capacity are
sensitivity only; selection keeps original threshold and capacity, zero violations,
no worse descriptor coverage or mean pair similarity, then minimizes group count
and runtime. All trials retained; chosen parameters tested on held-out days.
No guarantee that the optimized code or tuned configuration wins.

## 3 Current source and deterministic output reproducibility
First fingerprint the original worktree to compare with the baseline commit:
    cd "$old"
    git fetch origin experiment/paper-v08-baselines
    python -c "import sys; sys.path.insert(0, r'F:\PY\Server\SIEM_V09_TEST'); from scripts.paper_runtime_repro import main; main()" fingerprint --expected 4d16498d7f1e88b3b54e22977e2babff3640345b --transform "$transform" --output "$old\artifacts\v09_original_fingerprint.json"
    cd ..\SIEM_V09_TEST
    python -m scripts.paper_runtime_repro fingerprint --expected HEAD --transform "$transform" --data-root "$data" --days 2026-06-21 2026-06-23 2026-07-05 2026-07-10 --output artifacts/v09/clean_fingerprint.json

Original worktree fingerprint checks code blobs, including untracked Python
files, against the historical benchmark commit. It cannot prove prior dirty-run
identity. Optional --hash-data reads all selected Parquet bytes; default
fingerprint uses relative-path hashes and file sizes only.

Repeat the same clean sample twice:
    python -m scripts.run_paper_baselines --root "$data" --transform "$transform" --days 2026-06-21 --sample-rows 1000 --seeds 42 --edge-audit --output artifacts/v09/repro_a
    python -m scripts.run_paper_baselines --root "$data" --transform "$transform" --days 2026-06-21 --sample-rows 1000 --seeds 42 --edge-audit --output artifacts/v09/repro_b
    python -m scripts.paper_runtime_repro compare --left artifacts/v09/repro_a --right artifacts/v09/repro_b --output artifacts/v09/repro_comparison.json

For a paper-ready historical run, rerun identical original 50k settings on a
clean pinned commit and compare observations with original reports. Timing and
RSS excluded from equality; other metrics compared at absolute tolerance 1e-10.
This verifies numerical reproducibility, not independent ZCA provenance.

## 4 Actual wall time and RSS on an explicit full day (optional)
    python -m scripts.paper_runtime_repro profile --root "$data" --transform "$transform" --days 2026-06-21 --output artifacts/v09/profile_day

Instrumented original production pipeline with fresh artifacts; first use a small
real day. Only then consider additional days. Inclusive stage timings overlap;
exclusive timings subtract instrumented child calls. Sampling can miss peaks.
Monthly grouping in a single-day profile is a one-day month, not historical
10-day months. Do not claim that it measures the historic full run.
Return JSON/CSV/JSONL reports only, NOT profile_day/pipeline or raw/mapping NPZ.
