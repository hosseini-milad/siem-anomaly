# Topology-preservation evaluation

This evaluation adds five quantitative checks to the existing SIEM graph-compression pipeline. It reads only sparse graph artifacts, hierarchy mappings and assignments. It does **not** read attack/normal labels or raw Parquet records.

## Metrics and definitions

1. **Connected-component agreement** — exact comparison of the source connected-component partition with the partition induced by the quotient graph. Pairwise TP/FP/FN/TN, precision, recall, F1 and Rand index are calculated analytically from component contingency counts; all unordered node pairs are accounted for without enumerating the quadratic pair set. Component counts and component-size distributions are also reported.
2. **Reachability preservation** — for an undirected graph, reachability is equivalent to membership in the same connected component. Therefore this is reported from the same exact pair counts as component agreement: reachable-pair retention (recall) and artificial reachability (false positives / false-reachability rate). It is not an independent second estimate.
3. **Path-distance ratio** — sampled source-node pairs are selected from within reference connected components using a fixed seed. Edge length is defined as 1 / affinity. Quotient paths use the summed off-diagonal quotient affinity. The report includes median, P95 and P99 of d_quotient(pi(u), pi(v)) / d_source(u, v), plus a separate summary excluding pairs collapsed to one supernode. This is a quotient-distance ratio, not a spanner guarantee; values below one are possible.
4. **Spectral distortion** — compares the first common k *positive* eigenvalues of the symmetric normalized Laplacian of the source and quotient off-diagonal graphs. The exact zero-eigenvalue multiplicity (equal to the connected-component count) is excluded separately and reported for each graph. The spectrum is computed component-wise: small components use dense eigendecomposition, while large components use rank-one deflation of the known null vector proportional to sqrt(degree), shifting that single zero mode above the normalized-Laplacian spectrum before ARPACK solves for the smallest positive modes. This avoids asking ARPACK to resolve a highly degenerate global zero eigenspace and does not discard legitimate small positive eigenvalues by a fixed threshold. Both absolute and relative errors are reported. Quotient accounting self-loops are excluded from topology and spectral operators. The comparison is diagnostic between different-size operators, not an isospectrality guarantee.
5. **Bridge retention** — source graph bridges are identified with iterative Tarjan DFS in O(V+E). A source bridge is counted as preserved only if its endpoints remain in different supernodes **and** the corresponding quotient edge is itself a bridge in the quotient graph. The report separately counts bridges contracted inside supernodes and crossing bridges that cease to be bridges due to an alternate quotient route. Inter-community boundary-weight conservation is reported separately and must not be confused with bridge retention.

For quotient construction, Q = H.T @ A @ H. Its diagonal retains internal edge weight for accounting (under the repository's symmetric adjacency convention, diagonal weight divided by two is the internal undirected weight). These accounting loops are removed before connectivity, path, bridge and normalized-Laplacian calculations.

## Prerequisite

Run the existing full pipeline first, for example:

    python -m scripts.run_full_pipeline_batch --root dataset/parquet --transform artifacts/preprocessing/transform.npz --output artifacts/full_pipeline_run --days 2026-06-21,2026-06-22

Use the actual output folder and days from your run. Do not use the 50k ablation-only report as a substitute for the full pipeline artifacts.

## Run the three evaluation levels

Run commands from the repository root. The defaults are 5,000 sampled path pairs, 64 source nodes, the first 20 positive eigenvalues after excluding component-induced zero modes, and seed 42.

### A. Chunk-level SCRAC contraction

Evaluates each chunk's representative adjacency against its scrac.npz assignment. One report is written for all chunks, and a quotient NPZ is saved per chunk.

    python -m scripts.evaluate_hierarchical_topology --stage chunk --structural-day artifacts/full_pipeline_run/structural/2026-06-21 --output artifacts/topology/2026-06-21/chunk_topology.json

### B. Daily aggregation

Compares the block-diagonal union of chunk-level SCRAC component graphs with the daily supercomponent quotient. The script reconstructs the assignment from structural/<day>/hierarchy.json and verifies that its quotient exactly matches the already-saved evaluation/<day>/daily_quotient.npz before reporting metrics.

    python -m scripts.evaluate_hierarchical_topology --stage daily --structural-day artifacts/full_pipeline_run/structural/2026-06-21 --evaluation-day artifacts/full_pipeline_run/evaluation/2026-06-21 --output artifacts/topology/2026-06-21/daily_topology.json

### C. Monthly aggregation

Compares the block-diagonal union of the included daily quotient graphs with the monthly assignment in monthly_components.npz. The current pipeline does not materialize inter-day graph edges, so this reference graph intentionally contains only observed within-day edges. Any reachability created by merging components across days is reported as artificial connectivity.

    python -m scripts.evaluate_hierarchical_topology --stage monthly --evaluation-root artifacts/full_pipeline_run/evaluation --monthly-folder artifacts/full_pipeline_run/period_batch/monthly/2026-06 --output artifacts/topology/2026-06/monthly_topology.json

Repeat the monthly command with the 2026-07 folder for July, if it exists.

## Optional sampling controls

    --sample-pairs 10000 --path-sources 128 --spectral-k 30 --seed 42

Connected-component agreement, reachability and bridge identification are exact on the supplied graph. Only path-distance evaluation is sampled. Spectral computation uses dense eigendecomposition for graphs up to 512 nodes and sparse ARPACK otherwise; partial ARPACK convergence is explicitly marked in the report.

## Output and interpretation

Each JSON report contains the five metrics, parameters, definitions, run time and limitations. Daily and monthly runs also write a sibling _quotient.npz artifact. Chunk mode writes one quotient NPZ per chunk. Keep these artifacts local; do not commit graph data, mappings or generated reports to Git.

A value of 100% boundary-weight retention is an expected quotient-accounting property when no inter-group edges are dropped; it does **not** imply 100% bridge retention, reachability agreement or spectral preservation. Interpret and report each metric separately.
