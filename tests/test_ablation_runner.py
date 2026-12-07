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


def test_paper_baseline_budget_constraints_and_matching():
    import numpy as np
    from scipy.sparse import csr_matrix
    from scripts.run_paper_baselines import (
        farthest_first, alternate_medoids, linkage_partition, heavy_edge,
        exact_selection, brr_variant,
    )
    x=np.array([[1.,0.],[1.,.01],[0.,1.],[.01,1.]])
    f=(x,np.zeros((4,1)),np.zeros((4,1)))
    ids=farthest_first(x,2,42)
    assert len(set(ids))==2
    med,g=alternate_medoids(x,2,42)
    assert len(set(med))==2 and len(set(g))==2
    _,scores,valid=exact_selection(f,ids)
    assert valid.all() and (scores>.85).all()
    sim=np.array([[1,.99,.3,.3],[.99,1,.3,.3],[.3,.3,1,.99],[.3,.3,.99,1]])
    cc=np.array([0,0,1,1])
    g=linkage_partition(sim,cc,"complete",threshold=.85,cap=2)
    assert len(np.unique(g))==2 and g[0]==g[1] and g[2]==g[3]
    assert len(np.unique(linkage_partition(sim,cc,"complete",threshold=.85,cap=1)))==4
    a=csr_matrix([[0.,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])
    g=heavy_edge(a,1)
    assert len(np.unique(g))==2  # cannot contract separate CCs
    refs=tuple(v[[0,2]] for v in f)
    assigned=np.zeros(4,dtype=int)
    s,_,_=brr_variant(f,refs,assigned,np.arange(2),"exact")
    fallback,_,_=brr_variant(f,refs,assigned,np.arange(2),"fallback")
    assert np.array_equal(s>.85,fallback>.85)
    assert (s>.85).all()
    for mode in ("candidate12","candidate64","local"):
        approx,_,_=brr_variant(f,refs,assigned,np.arange(2),mode)
        assert np.allclose(s,approx)


def test_paper_baseline_runner_synthetic(tmp_path, monkeypatch):
    import argparse
    import csv
    import numpy as np
    import scripts.run_paper_baselines as runner
    rng=np.random.default_rng(42)
    x=np.vstack((np.tile(np.r_[1.,np.zeros(10)],(40,1)),
                 np.tile(np.r_[0.,1.,np.zeros(9)],(40,1))))
    x+=rng.normal(0,.01,x.shape)
    data=np.column_stack((x,np.zeros((80,14))))
    source=np.array(["date=2026-06-21/type=normal/a.parquet"]*40+
                    ["date=2026-06-21/type=attacks/b.parquet"]*40)
    monkeypatch.setattr(runner,"chunks",lambda *a,**kw:iter([
        (data[:40],source[:40],np.arange(40)),(data[40:],source[40:],np.arange(40))]))
    transform=tmp_path/"t.npz"
    np.savez(transform,median=np.zeros(11),scale=np.ones(11),
             center=np.zeros(11),whitening=np.eye(11))
    args=argparse.Namespace(root=tmp_path,transform=transform,output=tmp_path/"out",
        days=["2026-06-21"],sample_rows=80,chunk_size=40,temporal_bins=1,
        sample_seed=42,seeds=[42],medoid_iterations=2,cqd=False,loukas=False,
        edge_audit=True,sensitivity=True)
    result=runner.run(args)
    assert result["status"]=="completed"
    with (args.output/"all_observations.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert {r["experiment"] for r in rows}=={"A","B","C","D","E","S"}
    assert all(r["status"]=="completed" for r in rows)
    assert all(int(r["representatives"])==4 for r in rows if r["experiment"]=="A")
    assert all(float(r["mass_error"])==0 for r in rows if r["experiment"]=="B")
    assert (args.output/"summary.csv").exists()


def test_paper_candidate_recall():
    import numpy as np
    from scripts.run_paper_baselines import candidate_recall
    x=np.array([[1.,0.],[1.,.01],[1.,.02],[0.,1.],[0.,0.]])
    f=(x,np.zeros((5,1)),np.zeros((5,1)))
    r=candidate_recall(f,42,sample_queries=5,k=2,pool=4,eps=0)
    assert r["query_count"]==4  # zero norm excluded
    assert r["eligible_neighbors"]==6
    assert r["candidate_recall"]==1 and r["reranked_topk_recall"]==1
