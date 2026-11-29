# Full-day chunk-local SCRAC experiment

Run the entire day using the established label-blind representative selection and
SCRAC model independently on each chronological 10,000-row chunk. The script
then builds day/month/year super-components from the per-chunk SCRAC groups.

```powershell
python -m scripts.run_chunked_scrac_day --day 2026-06-21 --capacity 200 --output artifacts/temporal/2026-06-21-cap200
```

Important properties:
- Full-day input; no 50k sampling.
- Representative selection is the existing hybrid `select_representatives`.
- Each chunk gets its own indexed graph, connected-component labels, SC-FAGC
  optimization and SCRAC assignment.
- Topology eligibility is local to each chunk graph.
- SCRAC hard capacity is applied to representative-node membership.
- Chunk SCRAC groups are converted to mass-weighted descriptors and passed to
  temporal Complete-Link aggregation with a 200-child limit.
- No attack/normal source labels are consumed by clustering or aggregation.

Outputs:
- `chunks/<chunk-id>/nodes.npz` and `scrac.npz`
- `chunks.json`, `atoms.npz`, `hierarchy.json`, `report.json`

The run aborts if any chunk's SC-FAGC optimization is not validated, if any
assignment is incomplete, or if the hard group capacity is violated. It does
not silently fall back to a different clustering algorithm.

Capacity 300 or 500 is permitted for controlled follow-up experiments, but 200
is the baseline and must be evaluated first. The daily hierarchy's capacity is
measured in immediate child components; raw-row mass is conserved separately.


## Controlled ablation study

The ablation runner reads only the required feature columns plus flow_start from the raw Parquet day and the already-fitted transform. Label columns are not requested; source paths and row offsets are not returned to the runner. The type=normal/type=attacks directory names are used only to discover the input partitions.

50k temporally stratified pilot (default five 10k chunks):

```powershell
python -m scripts.run_ablation_study --root dataset/parquet --day 2026-06-21 --transform artifacts/preprocessing/transform.npz --output artifacts/ablation/2026-06-21-50k --sample-rows 50000 --temporal-bins 5 --max-chunks 5
```

Full-day experiment (explicitly requested; processes every 10k chunk):

```powershell
python -m scripts.run_ablation_study --root dataset/parquet --day 2026-06-21 --transform artifacts/preprocessing/transform.npz --output artifacts/ablation/2026-06-21-full --full-day --max-chunks 0
```

The runner produces:

- `ablation_summary.csv`: one aggregated row per variant
- `ablation_report.json`: per-chunk measurements, configuration and caveats

The C/Q/D weights (0.35/0.25/0.40) are provisional. Structural centrality is weighted degree on an approximate indexed kNN graph; candidate recall must be measured. The induced-subgraph control uses one feature medoid per SCRAC group. The no-diagonal variant intentionally discards internal edge weight and is a negative control. These experiments do not alter production defaults.

Synthetic tests:

```powershell
python -m pytest tests/test_reduction.py tests/test_direct_scrac.py tests/test_ablation.py tests/test_ablation_runner.py tests/test_pilot_chunks.py -q
```
