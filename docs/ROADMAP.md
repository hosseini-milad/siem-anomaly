# Roadmap
Status: stage 1 metadata audit implemented; tests and local dataset audit pending.
| Stage | Deliverable | Status |
|---|---|---|
| 0 | Architecture and knowledge graph | documented |
| 1 | Confirm historical source, schema, timestamps, labels, volumes, missingness and split | in progress; source layout supplied; metadata audit implemented, validation pending |
| 2 | Fit preprocessing on training data; persist transforms | planned |
| 3 | Sparse mixed-similarity graph | planned |
| 4 | Connected components including isolates | planned |
| 5 | Representatives, mapping and traceable compression | planned |
| 6 | Daily/period hierarchy | planned |
| 7 | Normal behavior model | planned |
| 8 | Validation, baselines, sensitivity and profiling | planned |
| 9 | Versioned model artifact and reload test | planned |
| 10 | External database inference and REST API | planned |
Each stage requires review, acceptance criteria, tests, measured outputs and graph updates before advancing. Do not treat proposed parameters as verified results.

Metadata audit received. User confirmed reconstructed clean days and approved logical folder date. Canonical reader and bounded profile implemented; local tests and profile pending. Do not advance until reviewed.

Stage 1 fix: `data.reader.canonicalize` calls `data.reader.safe_integer_cast`; invalid float-to-integer values become null and `iter_batches` forwards per-file counts to `data.profile.profile_dataset`. Regression test added; local retry pending.

## Stage 1 profile review
Profile received: 48,759,366 rows (29,411,750 normal; 19,347,616 attacks). 19,051 invalid dst_port casts, all normal, across 5,340 files; converted to null. No other checked invalid values; 7,319,029 missing label_binary; non-null labels and type match partitions. Missing country 16,840,679; behavioral_flags 41,473,304; threat_intel_score 13,887,652; each MITRE field 29,411,750. Profile execution confirmed, tests not confirmed. Proposed next: feature allowlist, exclude label-derived fields, unknown port handling without class-dependent deletion, source-overlap check and train-only preprocessing. Stage 1 review pending approval.

Stage 2 initial implementation: centralized 10000-row batch target; NumPy vectorized feature extraction, port categories, robust scaling and regularized ZCA; bounded uniform priority sample of 200000 rows from reconstructed clean reference only. Fit is provisional, not an independent temporal evaluation. Source overlap and final split pending. Reader retains per-file boundaries for provenance; preprocessing coalescing across files pending. Output transform NPZ and validation report only; no full transformed dataset persisted. Tests and local run pending.

Stage 2 execution report reviewed: all rows processed, batch target 10000, 200000 fit rows, 25 features. NPZ inspected: finite float64 arrays, positive scales, symmetric positive definite whitening, condition number approximately 871444. Four features have zero median and scaled mean with unit stored scale; variance requires verification. Stage 2 not scientifically accepted yet; feature distribution, covariance diagnostics, source overlap, final split and cross-file batching pending. Unit test results not supplied.

## Stage 2.1 similarity validation
Stage 2.1: user reports prior ordinary cosine similarities near 0.995 and improved discrimination after ZCA at threshold 0.85; historical observation, not measured by current code. Keep strict similarity > 0.85 as edge eligibility; do not artificially suppress genuine similarity or raise threshold to hide poor scaling. ZCA is a train-fitted continuous vector transform, not a similarity metric. Compare raw, robust, ZCA cosine and candidate mixed signed cosine (0.6) plus discrete exact match (0.4); upstream formula parity pending. Sample up to 10000 uniformly per logical day with deterministic seed, read in batches of 10000, compute all distinct within-sample pairs in 256-row blocks, exclude undefined zero-norm cosine pairs, report distributions, fractions above 0.85 and 0.995, threshold-only degree/isolation and same/cross partition rates (diagnostic only). No full graph, no threshold tuning or refit. Future union kNN k=12 and degree cap 20 remain candidate constraints. Daily sample degree is not full graph degree. Source overlap, final temporal split, cross-file coalescing, epsilon sensitivity and local tests remain pending. Output artifacts/preprocessing/similarity_report.json.

Stage 2.1 report reviewed: 26 daily samples, no undefined cosine pairs. Raw >0.85 rate 76.63%, robust 24.94%, ZCA 18.30%, candidate mixed 16.87% (daily means). Mixed reduces cross-partition threshold eligibility versus raw; not detection accuracy. Four continuous features are constant zero in clean-reference samples; retain pending missingness/source and active-subspace review. Keep threshold 0.85 and current transform provisionally; graph pilot must evaluate sparse kNN, degree caps, candidate recall and cross-batch neighbors. No final scientific acceptance, independent temporal validation, upstream mixed-formula parity or unit test confirmation yet.

## Pre-graph reduction architecture revision
Architecture revision requested by user: before initial similarity graph, process logical 10000-row chunks with fixed preprocessing and local unsupervised KNN-based grouping, retaining approximately 10% actual representative records (1000 per full chunk). This is distinct from later structure-aware graph compression. KNN grouping algorithm not yet specified or implemented; KNN alone is not clustering. Preserve rare/isolated behaviors via label-free novelty/coverage allocation, avoid density-only selection, retain source-to-representative mapping, multiplicity, distances and provenance; flag uncovered records rather than silently discarding them. Labels only for evaluation. Compare rare-pattern recall, coverage error, downstream PR-AUC/recall, cross-chunk neighbor recall, runtime/RAM against unreduced and random baselines. Fixed similarity threshold strictly >0.85; current ZCA provisional, mixed formula parity pending. Full chunk pair count 49,995,000 versus 499,500 for 1000 representatives; 99% reduction in graph-stage comparisons only, not end-to-end KNN cost. Use bounded block or indexed candidate search, no full dataset dense matrix. Cross-chunk representative edges must remain possible. Two successive 10% reductions would retain 1% overall; second-stage budget must be separately validated. Protect mapping and raw security data locally; do not publish raw records or identifiers. Pilot before acceptance; exact grouping, rarity budget, mapping format and cross-file coalescing pending.

## Stage 2.2 hybrid pilot
Stage 2.2 pilot HSARS: 256 random anchors, block matrix assignment in weighted normalized continuous + one-hot discrete embedding (candidate mixed similarity), inverse sqrt group-size weighted coverage sampling, low anchor similarity rarity selection, then low selected-set similarity diversity fill. 10% ceiling budget; anchors included before allocating remaining budget 60% coverage, 15% rarity, remainder diversity. Zero-norm rows flagged uncovered. Final mapping and multiplicity retained in memory; pilot report only. Compare identical daily 10000 samples against random, report coverage >0.85, p05, mean, partition coverage, selection time. No raw KNN, no full pair matrix; exact upstream parity, production coalescing, rare subtype recall, cross-chunk and downstream evaluation pending. Parameters provisional; local tests not run.

Stage 2.2 pilot report reviewed: 26 daily samples of 10000, 26000 representatives, hybrid coverage 100% versus random 99.545% (1183 uncovered random rows); mean similarity .989006 vs .986190, mean daily p05 .946145 vs .929323; mean selection+assignment time .064702 vs .038395 seconds, 1.685x. Hybrid attack and normal assignment coverage 100% on samples, not detection recall. Hybrid selected 4907 attack representatives vs random 8363; multiplicity and subtype coverage require evaluation. Keep 256 anchors, 10% budget, strict >.85 provisionally. Next gate: production chronological coalesced chunks, stable provenance, cross-chunk sparse graph pilot, rare subtype and non-self coverage, memory and end-to-end timing; source overlap and mixed formula parity pending. No unit-test confirmation. No code change.

## Stage 3 exact graph pilot
Stage 3 approved and bounded exact graph pilot implemented. graph.pilot.chunks coalesces file-order rows within selected logical day, retaining relative source path and zero-based file row offset. Not chronological within day or class-balanced. Frozen transform then HSARS 10%, persist mapping and multiplicity locally. graph.sparse.build_graph computes signed mixed similarity 0.6 cosine + 0.4 discrete match across all pilot representatives including cross-chunk, excludes zero-norm and self pairs, union top12, strict >0.85, deterministic descending-weight greedy symmetric degree cap20, CSR including isolates. Default 5 chunks, max20, block128; exact quadratic pilot not full-day scalable ANN. Report coverage, degree, edges, cross-chunk edges, isolates, CSR bytes, prepare and graph time; peak RAM, candidate recall, chronological merge and downstream validation pending. SciPy dependency added. Local tests not executed. Run python -m graph.pilot; artifacts/graph/pilot/report.json only to share. Mapping and nodes sensitive, keep local. Use fresh output directory for each run.

## Stage 3 pilot review
Stage 3 pilot report reviewed: 50000 rows, 5 chunks, 5000 nodes, coverage 1.0, 53709 union candidates, 11606 retained edges, 4178 cross-chunk edges, 3422 isolates (68.44%), max degree 20, mean degree 4.6424, minimum edge similarity .8546473911, preparation 4.68353s, graph 4.08858s, CSR 298548 bytes. Structural acceptance blocked: distinguish threshold isolates, top-k candidate isolates and degree-cap-induced isolates; greedy strongest-first saturation is a hypothesis, not confirmed. Proposed coverage-first degree-constrained edge allocation then weight-prioritized fill, compare against current baseline with unchanged strict threshold and cap; preserve genuine isolates. No code changes or unit test confirmation. Full-day ANN, peak RAM, chronological ordering, independent temporal validation pending.

## Stage 3.1 isolation diagnosis
User target approximately 10% isolates, not a forced connectivity constraint. Added graph/isolation_validation.py: scan saved pilot nodes once in blocks, exact best non-self mixed similarity and union top12 candidates above .775; evaluate strict thresholds .85,.825,.8,.775 with cap20, compare strongest-first and coverage-first (match two isolates, attach remaining isolates, fill strongest). Distinguish undefined cosine, no threshold neighbor, candidate isolates, cap-induced isolates; report edge weights, cross-chunk edges and timings. No production threshold change; local run and tests pending. Output artifacts/graph/pilot/isolation_report.json.

## Stage 3 pilot acceptance
Stage 3 isolation report reviewed and user accepts approximately 20% isolates. At all tested thresholds .85,.825,.8,.775, all 5000 nodes have eligible neighbors; Weight-First yields 3422 isolates (68.44%), Coverage-First followed by Weight-First yields 1046 (20.92%). At .85 hybrid retains 12503 edges, 6123 cross-chunk edges, mean similarity .998012824, cap20. Keep strict .85, k12, cap20, HSARS .1. Record Weight-First as baseline and final fill phase; hybrid is recommended continuation based on accepted result, not yet integrated into graph.pilot/build_graph. Pilot acceptance only; integration, regression tests, label composition, chronological mixed chunks, scalable candidate search, peak RAM and independent evaluation remain pending. No production code changed.

## Stage 3 integration
Stage3 integration: build_graph defaults coverage-first then weight-first via isolation_validation.allocate; weight_first baseline remains selectable. finalize shares CSR allocation; build_indexed_graph uses scipy cKDTree on mixed embedding, pool64 eps.2, exact mixed rerank, approximate candidate recall and speed unverified. graph.pilot.chunks now reads selected logical day, canonicalizes batches, sorts feature arrays by timestamp (one-day RAM, not fully streaming), preserves file/offset provenance. label_summary uses partition labels after selection, reports representative and mapped-member isolation rates. CLI --backend exact/indexed, --full-day requires indexed. Tests added, not executed locally. Pilot exact then indexed on same chronological sample before full-day; full-day memory, runtime, candidate recall and isolation rate not established. Stage4 not started.

## Stage 4 component audit
Stage 3 operational acceptance on two full-day runs; scientific ANN recall, peak RAM and independent validation pending. Stage 4 implemented graph/components.py: validate CSR symmetry, weights, degree and no loops; scipy connected_components including singletons; mapping_stats verifies multiplicity and partition labels with portable separators; analyze computes component size, raw mass, edges, density, edge mean and exact valid representative all-pair mixed mean via grouped sums/counts, coverage and posthoc label composition. No dense pair matrix, no graph modification. CLI reads existing graph artifacts and writes components.npz and aggregate report.json. Tests added, local execution pending. Stage 5 blocked until component review.


## Stage 4.1 component-level SC-FAGC
Implemented on feature/component-sc-fagc: graph/sc_fagc.py builds component-to-anchor B with the paper's parameter-free k-nearest-anchor assignment, forms A=B.T@B, optimizes soft assignments with IRW/MM and double-bounded entropic OT (generalized Sinkhorn), and applies whole-component capacity-aware assignment. graph/component_sc_fagc.py aggregates existing connected components as structural representatives and exposes the CLI. Default represented-mass target is 100 raw rows per behavioral group; indivisible components larger than 100 remain intact and are explicitly reported. Anchor mass is propagated from component raw_rows. The paper's BKHK anchor generator is currently replaced by deterministic farthest-first medoids; this is documented as an adaptation, not exact reproduction. Ten synthetic tests pass locally. Real-data T0-T4 evaluation, runtime/RAM profiling, SCRAC comparison, objective monotonicity review, and independent temporal validation remain pending. Stage 5 remains blocked until these reports are reviewed.


Zero-mass anchor columns are removed before DB-OT; row normalization and total mass are checked; effective cluster count is capped by active anchors. Regression execution pending.


Stage 4.1 correction: max-nearest-similarity farthest-first, redundant anchor stop, self-owned anchor rows, uniform tied weights, sparse B, log-domain weighted OT with weighted entropy and feasibility gate, group-count penalty and group opening score 0.75. Default intermediate clusters capped at 32. Real-data and regression tests pending; hybrid centrality selection and independent complete-link audit pending.


## Adaptive anchor expansion (2026-11-25)

The initial 5% anchor budget is a starting seed, not a cap. Each component is compared against current anchors using the configured mixed-similarity threshold (default 0.85). If at least one existing anchor has similarity strictly greater than the threshold, the component is assigned to its nearest qualifying anchors (up to anchor-k). Otherwise the component becomes a new anchor and can represent later components. The bipartite matrix is sparse; each row sums to one and anchor rows self-assign. Reports distinguish initial coverage, components requiring new anchors, number of newly created anchors, final anchor count, and each creation reason. Threshold is an experimental hyperparameter and must be evaluated separately from SCRAC Complete-Link.


## Stage 4.2 — node-level SC-FAGC + SCRAC pilot (2026-11-25)

Implemented and executed on the 50k chronological pilot. Each of 5000 graph representative nodes is one SCRAC input member, avoiding a giant pre-existing connected component as an indivisible assignment atom. Mapping node indices are used only to count represented raw-row mass; source paths and attack/normal labels are not read during clustering.

SC-FAGC was computed once and reused for six SCRAC configurations; it converged in 216 iterations. Six SCRAC runs completed in 898.614 seconds total including the shared SC-FAGC pass; per-run SCRAC took approximately 121.8-123.1 seconds. All configurations assigned 5000/5000 nodes and conserved 50000 raw rows. Group counts 388-390, singleton counts 13-14, maximum group size 174-200, capacity violations zero.

Post-hoc audit only: 17735 attack rows and 32265 normal rows. Baseline 0.75/0.20: 388 groups, 23 mixed, macro impurity 0.8055%, weighted impurity 1.996%. Candidate 0.78/0.20: 389 groups, 23 mixed, macro 0.8020%, weighted 1.954%. Candidate 0.80/0.20: 389 groups, 23 mixed, macro 0.8019%, weighted 1.954%. Lambda 0.30 increased group count and did not improve the audit consistently. Mixed groups are acceptable; zero mixed groups is not an objective. Do not tune clustering against labels. Keep production parameters unchanged pending structural diagnostics.

## Stage 4.3 — structural diagnostics and bounded refinement (next)

Planned, not implemented. First measure per-group within-similarity distributions (minimum, p05, median, mean, p95), independent Complete-Link compliance, feature-wise similarity contributions, cohesion/dispersion, medoid/centrality, boundary members, and pre/post graph structural preservation. Test order sensitivity with multiple deterministic permutations and label-free partition agreement. Only then design bounded local refinement preserving capacity and Complete-Link while improving a graph-structure objective. Keep baseline outputs immutable and report runtime/memory.

Acceptance gates: full node coverage; raw-row mass conservation; capacity <=200; strict within-group pair similarity >0.85; no label access; graph structure preservation measured; runtime and memory reported. Full-day run and independent day replication remain pending.


## Stage 4.3.1 — structural quality audit (implemented; execution pending)

Added a read-only, label-blind evaluator at `scripts/evaluate_scrac_structure.py` with a synthetic test at `tests/test_scrac_structure.py`. It independently checks all within-group pairs against strict Complete-Link >0.85; reports pairwise mixed similarity and separate continuous/discrete contributions; computes per-group medoid, weakest-link boundary members and cohesion summaries; validates full assignment coverage and hard member capacity. When the original `adjacency.npz` is supplied, it also reports intra-/inter-group edge and weight fractions and the inter-group quotient graph.

No mapping files or attack/normal labels are read. The evaluator is read-only and does not alter SCRAC output. Test and real-pilot execution have not yet been run by the user.

Run:
`python -m pytest tests/test_scrac_structure.py -q`

Run candidate 0.78/0.20:
`python -m scripts.evaluate_scrac_structure --nodes artifacts/graph/pilot_50k/nodes.npz --assignment-report artifacts/graph/sc_fagc/scrac_sweep_50k/accept_0p780_lambda_0p200.json --graph artifacts/graph/pilot_50k/adjacency.npz --threshold 0.85 --max-child-components 200 --output artifacts/graph/sc_fagc/scrac_sweep_50k/structural_0p780_0p200.json`

Run baseline 0.75/0.20 with the same command and output path `structural_0p750_0p200.json`. Review both reports before implementing any structural refinement.


## Stage 4.4 — topology preservation audit (implemented; execution pending)

Added `scripts/evaluate_scrac_topology.py` and `tests/test_scrac_topology.py`. This is a read-only, label-blind audit of the fixed SCRAC partition against the original sparse adjacency. It builds the weighted quotient matrix, checks edge/weight and aggregate degree-volume conservation, computes weighted modularity and group conductance, detects SCRAC groups that merge nodes from distinct original connected components, and compares low normalized-Laplacian eigenvalues diagnostically. No mapping, source paths, raw flow rows or attack/normal labels are read. Synthetic tests are added but have not been executed in the user's environment.

Test:
`python -m pytest tests/test_scrac_topology.py -q --basetemp=.pytest_tmp`

0.78:
`python -m scripts.evaluate_scrac_topology --graph artifacts/graph/pilot_50k/adjacency.npz --assignment-report artifacts/graph/sc_fagc/scrac_sweep_50k/accept_0p780_lambda_0p200.json --spectral-k 20 --output artifacts/graph/sc_fagc/scrac_sweep_50k/topology_0p780_0p200.json`

0.75:
`python -m scripts.evaluate_scrac_topology --graph artifacts/graph/pilot_50k/adjacency.npz --assignment-report artifacts/graph/sc_fagc/scrac_sweep_50k/accept_0p750_lambda_0p200.json --spectral-k 20 --output artifacts/graph/sc_fagc/scrac_sweep_50k/topology_0p750_0p200.json`

### Final compression and hierarchy — architecture approved for pilot design, not implemented

Keep the original graph immutable. Freeze a validated SCRAC partition, construct a weighted quotient graph with internal edge mass on its diagonal and aggregated inter-group edges, then create further levels only by deterministic label-blind contractions. Every parent must retain reversible child-to-parent maps and sufficient statistics (member count, internal weight, cut weight, degree volume, child IDs, source graph/version hash). A merge must pass structural compatibility, capacity and connectivity safeguards plus explicit cumulative distortion checks. Validate each level against the original graph; stop when marginal compression gain no longer justifies structural loss. First prototype is limited to one extra hierarchy level on the 5k pilot; full-day processing remains blocked pending topology and reconstruction results.


## Stage 4.4.1 — topology-constrained SCRAC experiment (implementation; real-data run pending)

A label-blind hard eligibility constraint is added as an opt-in experiment. When original connected-component IDs are supplied, a candidate may join a SCRAC group only if it has the same original connected-component ID as that group's seed. Complete-Link >0.85 and capacity 200 remain independently enforced. The constraint does not force connectivity between distinct original components, does not alter the original adjacency, and does not use attack/normal labels. Default behavior remains unchanged when IDs are omitted.

`graph.node_scrac` accepts `--adjacency` and derives IDs from the original CSR using `scipy.sparse.csgraph.connected_components`; it writes a separate local `*_topology_components.npz` provenance artifact. Compare baseline 0.75/0.20 with this constrained run using identical nodes, mappings, seed and parameters. Synthetic regression test: `tests/test_scrac_topology_constraint.py`. Local test and real 50k execution are pending. Do not enter hierarchy implementation until the constrained report passes full mapping, capacity, Complete-Link and topology gates and its quality trade-offs are reviewed.


## Stage 5 — topology-preserving hierarchical graph compression
Implemented `hierarchy.graph.build_hierarchy` in `hierarchy/graph.py`. Level 0 is the weighted quotient induced by the topology-constrained SCRAC assignment. Subsequent levels use deterministic weighted maximal matching on positive inter-cluster edges, with normalized affinity `w_ij / sqrt(V_i * V_j)` as the priority. Each parent has at most two children; only adjacent nodes in the same original connected component can merge. Symmetric quotient diagonals retain twice the internal undirected edge weight (self-loop weight is diagonal/2); off-diagonal cut weights remain aggregated. Every transition stores child-to-parent IDs and parent-to-children CSR-style offsets/indices. The NPZ stores sparse levels and mappings; JSON stores level metrics and validation flags. CLI accepts original `adjacency.npz`, SCRAC assignment `.npz`, optional original component IDs and output prefix. Five synthetic unit tests are included; the local equivalent suite passed, including stale component-ID rejection. Real 5000-node run, artifact inspection, spectral/distortion evaluation and downstream impact are pending; no real-data acceptance is claimed. Run `python -m pytest tests/test_hierarchy_graph.py -q` and then `python -m hierarchy.graph --graph <adjacency.npz> --assignment <scrac-output.npz> --output-prefix artifacts/graph/hierarchy/scrac_0p750_0p200 --max-levels 6`.


## Stage 5 redesign — temporal component super-hierarchy
Correction: the prior `hierarchy/graph.py` contracts a fixed graph and is not the desired hierarchy. New module `hierarchy/temporal.py` models chunk -> day -> month -> year. It consumes one descriptor per component generated independently from each 10,000-row chunk; aggregates all chunk components in a day using strict Complete-Link mixed similarity; re-aggregates daily super-components by month; then monthly super-components by year. Labels are not accepted. Each output records exact child component indices, represented raw-row mass and originating chunk-component count. Input NPZ schema is `x,b,c,mass,period,chunk_id`. The module and synthetic tests are committed; tests have NOT yet been run. The production adapter that builds these NPZ atoms from per-chunk SCRAC output is not implemented yet. The 200 capacity is currently interpreted as represented raw rows per super-component, not a fixed component-count limit; this interpretation must be agreed before real runs. Graph contraction remains experimental and separate.


## Direct SCRAC temporal integration (validation pending)
`graph.direct_scrac.direct_scrac(x,b,c,mass,...)` calls `preprocessing.reduction.select_representatives`, `graph.sc_fagc.mixed_similarity` and `size_penalty`; returns contiguous assignment and group statistics. Priority seeds are considered first but may join existing groups. Dynamic group creation, strict Complete-Link, cubic score and immediate-child capacity apply at every level. `scripts.run_chunked_scrac_day.run_day` uses independent chunk graphs and topology IDs, persists adjacency and raw mappings, computes partition statistics only after assignment, and calls `hierarchy.temporal.build_temporal_hierarchy(..., levels=("day",))`. Temporal hierarchy uses the same direct engine with 10% priority budget and no cross-chunk topology gate. SC-FAGC remains a comparison method. Tests: `tests/test_direct_scrac.py`, existing temporal tests; execution pending. Descriptor summaries do not guarantee leaf-level complete-link. Full month/year and structural distortion evaluation pending.


## Hierarchical evaluation gate
User accepted the direct SCRAC architecture after two daily runs; scientific fidelity remains pending. Implemented `evaluation.hierarchical_evaluation.evaluate` reading existing chunk mappings, nodes, adjacency, atoms and hierarchy plus original Parquet with frozen transform. Calls `graph.pilot.chunks`, `hierarchy.temporal._aggregate_descriptors`, `evaluation.representation.nearest` and `summarize`, `evaluation.topology.audit` and `contract`, `evaluation.compression.summarize_compression` and `distribution`. Exact global and assigned similarity to daily centroid and actual retained node nearest centroid; initial assignment baseline; all rows in 10000-row batches with bounded similarity blocks; posthoc partition statistics. Outputs evaluation.json, representatives.csv, row_scores.npz, daily_representatives.npz and sparse quotient graphs. Topology scope is observed independent chunk graphs; cross-chunk reference, path stretch, spectral distortion, rare-pattern and downstream validation pending. Storage includes provenance. Tests added in tests/test_hierarchical_evaluation.py; execution pending. No model parameters changed.


## Behavioral representation refinement
User accepted independent structural and behavioral mappings after two daily evaluation runs. Prior review reported near-complete global coverage (>99.9% at strict .85), lower assigned coverage, conserved quotient edge weight, unequal representative masses and possible redundancy; these are in-dataset observations, not anomaly detection or topology guarantees. Detailed local reports remain private. `refinement.run.run` consumes evaluation.json, daily_representatives.npz and row_scores.npz; calls `refinement.behavioral_mapping.refine`, `refinement.redundancy.audit`, `refinement.rare_behavior.audit`, `evaluation.representation.summarize`. Keeps structural mapping immutable, uses exact existing global scores, prefers structural assignment on ties, marks uncovered rows -1, never deletes representatives. Rare proxy: structural mass <=10; redundancy candidate: zero valid behavioral mass and nearest-other similarity >=.999. Both configurable audit parameters, not proven rarity/redundancy. Outputs report.json, representatives.csv, behavioral_mapping.npz, uncovered_rows.npz. Tests: tests/test_behavioral_refinement.py; execution pending. No SCRAC parameter or graph changes. Future representative optimization, independent rarity, spectral and path audits remain pending.


## BRR audit fix and multi-day monthly batch
Fixed redundancy audit: nearest-neighbour pairs at/above .999 are now flagged regardless of representative mass; both members are marked, pair list is deduplicated and written to `redundancy_pairs.csv`. No automatic deletion/merge. Added `scripts.run_period_batch`: recursively discovers completed `evaluation.json` artifacts, requires `daily_representatives.npz` and `row_scores.npz`, excludes all days before 2026-06-21 (normal-only period), runs BRR for all discovered or explicitly supplied dates in one command, then builds monthly supercomponents from all daily actual representative descriptors using existing `graph.direct_scrac` with capacity 200 immediate daily-representative children, threshold .85, lambda .20, acceptance .75. Outputs per-day BRR reports and `monthly/YYYY-MM/monthly_components.npz`, report.json, plus batch_report.json. Monthly stage is label-blind and conserves summed daily raw-row mass. It uses only available evaluated dates; it does not synthesize missing dates or claim a complete calendar month. Unit tests added/updated; execution pending.
\n\n## Full raw-data batch orchestration\nAdded `scripts.run_full_pipeline_batch` to execute each selected logical day end-to-end: full-day chronological 10k chunks, representative selection, sparse graph, topology-constrained direct SCRAC, daily supercomponents, exact raw-row evaluation, BRR behavioral mapping/redundancy audit, then monthly SCRAC across all processed daily representatives. Default discovery includes every Parquet `date=YYYY-MM-DD` directory on/after 2026-06-21; earlier normal-only days are excluded from analysis. Explicit `--days` validates availability and cutoff. Existing train-fitted `artifacts/preprocessing/transform.npz` is reused, not refitted. Outputs are isolated under one dedicated run folder; destructive overwrite is restricted to that exact output folder and requires `--overwrite`. Tests cover discovery/cutoff/date validation. Real full-dataset run pending.\n

## Ablation study harness — implemented; real-data execution pending

Added a separate experimental C/Q/D representative selector and an end-to-end ablation runner. Production defaults remain unchanged.

- C (structural): log-normalized weighted-degree centrality from a local indexed mixed-similarity kNN graph built on each raw 10,000-row chunk.
- Q (rarity): low maximum mixed similarity to a fixed random anchor set. This is an anchor-novelty proxy, not independently validated semantic rarity.
- D (diversity): low maximum mixed similarity to representatives already selected.
- Full model uses provisional weights C=0.35, Q=0.25, D=0.40. Ablations renormalize the remaining active weights. These weights are experimental defaults, not paper-derived or scientifically accepted.
- The structural graph uses the current cKDTree candidate pool and exact mixed-similarity reranking. Candidate recall for this use must be measured before claiming centrality fidelity.
- Direct SCRAC now exposes a priority-index input and an opt-in hard-capacity switch. In the no-hard-cap control, the cubic size penalty still uses the same K=200 reference, isolating the hard gate.
- Graph controls are evaluated on the fixed Full Model partition: weighted quotient with diagonal, one-feature-medoid induced subgraph without weight aggregation, and quotient with its diagonal removed. The diagonal/2 is the internal undirected edge weight; removing it is a negative control, not a valid production representation.
- The runner requests only the feature columns plus flow_start from Parquet (feature_only=True); label columns are not loaded and source paths/offsets are not returned to the runner. The type=normal/type=attacks directory names are used only to enumerate input partitions. It reuses the frozen transform and samples proportionally across equal-duration temporal bins by default (50,000 rows, five bins, five 10,000-row chunks).
- Outputs are local only: ablation_report.json and ablation_summary.csv. Do not commit raw data, mappings or generated graph artifacts.

Run synthetic tests:
`python -m pytest tests/test_reduction.py tests/test_direct_scrac.py tests/test_ablation.py tests/test_ablation_runner.py -q`

Run a 50k temporal pilot:
`python -m scripts.run_ablation_study --root dataset/parquet --day 2026-06-21 --transform artifacts/preprocessing/transform.npz --output artifacts/ablation/2026-06-21-50k --sample-rows 50000 --temporal-bins 5 --max-chunks 5`

A full-day run must be explicit:
`python -m scripts.run_ablation_study --root dataset/parquet --day 2026-06-21 --transform artifacts/preprocessing/transform.npz --output artifacts/ablation/2026-06-21-full --full-day --max-chunks 0`

The real-data ablation, cKDTree candidate-recall validation, multi-day replication, sensitivity to C/Q/D weights and review of no-capacity behavior remain pending. Do not replace production settings based on the pilot alone.


Ablation scope clarification: the C/Q/D toggles affect the first-stage raw-chunk representative reduction. The subsequent Direct SCRAC internal priority-seed selector remains fixed to the existing implementation. The runner stops at chunk-level SCRAC and graph-representation diagnostics; it does not rebuild the day/month/year temporal hierarchy. Peak RSS, path stretch and spectral distortion remain future measurements.


## Stage 8.2 — BRR uncovered raw-row audit (diagnostic only)

Added a read-only diagnostic for records that BRR marks as uncovered. These entries are raw Parquet rows indexed in the original chronological evaluation order; they are not existing graph vertices or representatives. The audit reconstructs only those rows by replaying the same logical-day ordering with feature-only Parquet reads and the already-fitted transform. It verifies the uncovered indices, BRR candidate IDs and saved similarity scores, then recomputes nearest-representative scores as an alignment check.

The residual records are compared exhaustively with the exact mixed similarity used by the project and partitioned using deterministic agglomerative Complete-Link. A merge is allowed only when the minimum cross-cluster similarity is strictly greater than the BRR threshold (default: the threshold recorded in the BRR report). A real input row medoid is reported for each cluster. Partition names are consulted only after clustering for post-hoc normal/attack counts; they are not loaded as feature columns and do not influence similarity or clustering.

The audit is diagnostic only: it does not change the structural mapping, behavioral mapping, daily quotient, or monthly hierarchy, and it does not claim that an uncovered row is an attack or anomaly.

Run locally:

`python -m pytest tests/test_uncovered_rows.py -q`

`python -m scripts.analyze_uncovered_rows --root dataset/parquet --day 2026-06-21 --evaluation artifacts/full_pipeline_run/evaluation/2026-06-21 --refinement artifacts/full_pipeline_run/behavioral_refinement/2026-06-21 --transform artifacts/preprocessing/transform.npz --output artifacts/uncovered_audit/2026-06-21`

Outputs are local only: `report.json`, `uncovered_rows.csv`, `residual_clusters.csv`, and `pairwise_similarity.csv`. The real-data run and review of its cluster structure remain pending.


## Stage 8.3 — Residual rare-behavior reporting

The BRR-uncovered-row audit has now been executed on the 2026-06-21 real-data run. It found 5 residual rows among 307,988 raw rows (0.00162344%) with 477 existing representatives. Strict Complete-Link at `tau=0.85` produced four residual clusters of sizes `[1,1,2,1]`; the only pair cluster has mixed similarity 0.852242. All five rows are Normal in post-hoc partition counts. The aggregate manuscript separately reports 45 uncovered rows among 45,581,516 raw rows; do not add the day-21 count to this aggregate.

The research scope is compression, traceable hierarchical behavioral graph construction, and reporting of underrepresented residual behavior. Downstream attack/anomaly detection and PR-AUC/F1 are outside the study. Residual records are reported separately and are not inserted into the primary hierarchy. The standalone 2026-06-23 report is now reviewed: 2,967,670 rows, 1,043 representatives, zero uncovered rows (0%), and no residual pairs/clusters; all three residual CSV outputs are empty. Validation confirms BRR index/candidate/score consistency and recomputed-similarity agreement. This zero applies only to the evaluated date, representatives and threshold. Full daily breakdown and cross-day residual-cluster analysis remain pending.


### 2026-06-23 BRR audit

Reviewed the supplied day-level report and CSVs. The run evaluated 2,967,670 raw rows against 1,043 existing representatives at `tau=0.85`; it found zero uncovered rows, zero residual pairs and zero residual clusters. `uncovered_rows.csv`, `residual_clusters.csv`, and `pairwise_similarity.csv` are empty. Validation reports matching BRR indices/candidates/scores and matching recomputed similarities. This is not evidence that rare behaviors are absent globally. Do not add this daily zero or the 2026-06-21 daily count to the aggregate 45; the remaining day-level reconciliation is still open.
