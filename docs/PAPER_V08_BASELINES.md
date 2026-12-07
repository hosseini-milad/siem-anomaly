# Paper V08 baseline benchmark (experimental)

Run from repository root with the existing frozen transform and local Parquet data.
No production defaults or historical artifacts are modified. Use a new output
directory each time. Do not publish raw records, row identifiers, transforms or
graph artifacts. Reports contain aggregate statistics and sample fingerprints only.

## Smoke test

    python -m pip install -r requirements-dev.txt
    python -m pytest tests/test_ablation_runner.py -q
    python -m scripts.run_paper_baselines --days 2026-06-21 --sample-rows 1000 --seeds 42 --output artifacts/paper_baselines/smoke

## Main comparison (same sample protocol as 50k pilot)

    python -m scripts.run_paper_baselines --days 2026-06-21 --sample-rows 50000 --seeds 42 43 44 45 46 --cqd --edge-audit --sensitivity --output artifacts/paper_baselines/june_50k

## Independent temporal replication

    python -m scripts.run_paper_baselines --days 2026-06-23 2026-07-05 2026-07-10 --sample-rows 50000 --seeds 42 43 44 45 46 --edge-audit --output artifacts/paper_baselines/replication_50k

If a day has empty temporal bins or insufficient rows, the existing sampler
raises an error; do not silently substitute dates. Inspect the error and document
any change to the sampling protocol. No data are refitted. Each day uses one
fixed sample (sample seed 42); algorithm seeds vary. Chunks are 10,000 rows,
with proportional sampling across five equal-duration time bins, not one chunk
per bin. Partition name is used only for evaluation of attack/normal coverage
and impurity; no label columns are requested.

## Optional upstream structural baseline: Loukas (2019)

Use the original upstream implementation, pinned for reproducibility:
https://github.com/loukasa/graph-coarsening/tree/1d7aad02ef294a37e79e009d52f215b70d3ef1e8

Clone it outside this repository, checkout the above SHA, install its dependencies
(including pygsp, sortedcontainers, matplotlib), and add the checkout root to
PYTHONPATH. Then repeat the main command with --loukas and a fresh output folder.
The upstream method is variation_edges with K=min(10, component size-1), greedy
matching, evaluated as a hard partition via the same weighted quotient used
for all methods. It is run per connected component; small components or early
stopping can prevent target reduction. No native upstream graph fidelity claim.
Failures are logged as failed observations rather than substituted. Upstream
compatibility with the current NumPy/SciPy environment is unverified.

## Methods and interpretation

A: 10% exact-budget representative selection: production selector, uniform
random, Gonzalez-style farthest-first K-center in the shared mixed embedding,
and alternating K-medoids (not PAM, five iterations by default). Optional C/Q/D
uses pilot weights C=.25,Q=.35,D=.40 stated in Paper V08, not current defaults.
All selections are rescored with the same float64 exact mixed similarity, forced
self assignment for selected rows, strict >.85 and nonzero norm on both sides.
This audit can differ numerically from production's float32 embedding scores.
The actual production mapping is retained for B/C/D. Rarity proxy is the bottom
10% by assigned similarity to a common fixed random anchor set, not semantic rarity.
Selection timing includes each method's embedding construction and its native
selection routine; production internally computes mapping/multiplicity, C/Q/D
includes raw graph construction. Common exact evaluation time is separate.
This is not end-to-end speed; native output contracts differ.

B: fixed production representatives, mass, sparse graph and CC labels. Standard
complete-link threshold cut; capacity-constrained complete-link dendrogram cut
(independent heuristic, not globally optimal); complete/average-link matched
to production group counts per CC; unconstrained K-medoids matched globally
(reported CC/capacity violations); production Direct SCRAC and three ablations.
Raw coverage is measured against each group's retained record nearest its
descriptor, not global BRR. Pairwise violations count all within-group pairs.
Partition impurity is fraction of raw records disagreeing with their group's
majority partition, not an intrusion detection metric. Each linkage baseline computes its own similarity matrix within assignment
timing. A separate shared similarity matrix is used only for evaluation.
Shared input graph construction is excluded from assignment timing.

C: common quotient-based structural comparison at production group count,
with heavy-edge matching and random-edge matching. At daily level the input is
the block diagonal of sampled chunk quotients. Edge matching cannot merge
disconnected components; actual group count and target_reached are reported.
Optional Loukas as above. All use the existing topology audit; audit timing
is separate from assignment timing. Reference graph is not host communication.

D: sample-derived daily actual representatives, same structural parent and
mass throughout. Structural, local (daily groups represented in the chunk),
12/64 KD candidates with exact reranking and own included, exact BRR, exact
fallback for initially uncovered rows only. Fallback aims at coverage, not
best mapping for already covered rows. The comparison count is an approximate
count of scored pairs, not CPU instructions; exact/local nearest also returns
own score from its matrix. No changes to structural membership.

E: optional true KD candidate recall and exact-reranked top-k recall before
degree allocation on up to 128 valid query representatives per chunk, compared
against all valid representatives; plus indexed vs exact final-edge
recall/precision with identical coverage-first degree cap. These are distinct
metrics, each conditional on having eligible reference neighbors/edges.
S: optional 5%, 15%, 20% production selection budgets; 10% in A. Coverage
threshold curves (.75,.80,.85,.90,.95) in A/B/D/S; not a full regrouping sweep.

All observations are recorded per chunk/seed/day; summary gives descriptive
unweighted mean and sample SD, plus pooled row coverage (including repeated
seeds). These are not independent replicates or confidence intervals. Rates
are fractions. Null metrics (e.g. no source bridges) remain blank. Timings
exclude reading/transform unless explicitly noted; RSS is process-level
sampled every 20 ms, includes resident input. Do not infer full-run performance.
The sampled daily group count is not the historical full-day count. No monthly
BRR or monthly structural benchmark is claimed. SC-FAGC and STPGC are not
implemented by this harness; do not label other algorithms as those methods.

Return the whole output folder (manifest.json, observations.jsonl, all CSVs)
or a ZIP of it. If status=failed, return partial outputs and terminal error.
The summary is regenerated at exit, including partial results on failure.
