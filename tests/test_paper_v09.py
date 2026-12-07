import json
import numpy as np
import pytest
from graph.direct_scrac import direct_scrac
from graph.direct_scrac_blocked import direct_scrac_blocked
from scripts.run_scrac_scalability import complete_link,partition_quality,assignment_hash,isolated
from scripts.paper_runtime_repro import collect,compare_runs


@pytest.mark.parametrize("seed",[42,43,44,45,46])
@pytest.mark.parametrize("guard",[False,True])
def test_blocked_partition_parity(seed,guard):
    rng=np.random.default_rng(seed)
    x=np.repeat(rng.normal(size=(8,11)),24,axis=0)+rng.normal(0,.15,(192,11))
    x[0]=0;x[1]=x[2]
    b=rng.integers(0,2,(192,11));c=rng.integers(0,4,(192,3))
    b[1]=b[2];c[1]=c[2]
    mass=rng.integers(1,100,192)
    cc=rng.integers(0,3,len(x)) if guard else None
    kw=dict(seed=seed,capacity=25,threshold=.80,topology_labels=cc)
    a,s=direct_scrac(x,b,c,mass,**kw)
    z,t=direct_scrac_blocked(x,b,c,mass,similarity_block=17,**kw)
    assert np.array_equal(a,z)
    assert s["group_sizes"]==t["group_sizes"]
    assert s["group_mass_raw_rows"]==t["group_mass_raw_rows"]
    assert s["capacity_violations"]==t["capacity_violations"]==0


def test_blocked_ties_capacity_and_explicit_priority():
    x=np.tile([1.,0.],(70,1));b=np.zeros((70,2));c=np.zeros((70,1));m=np.ones(70)
    for cap in (5,25,200):
        for enforce in (True,False):
            kw=dict(capacity=cap,lambda_size=.20,enforce_capacity=enforce,priority_indices=np.array([9,7,5]))
            a,s=direct_scrac(x,b,c,m,**kw)
            z,t=direct_scrac_blocked(x,b,c,m,similarity_block=8,**kw)
            assert np.array_equal(a,z)
            assert s["group_sizes"]==t["group_sizes"]


def test_complete_link_capacity_quality_and_canonical_hash():
    x=np.tile([1.,0.],(12,1));b=np.zeros((12,2));c=np.zeros((12,1));m=np.arange(1,13)
    labels=complete_link((x,b,c),.85,4)
    q=partition_quality((x,b,c),m,labels,.85,4)
    assert q["capacity_violations"]==q["pair_violations"]==0
    assert q["mass_error"]==0 and q["descriptor_medoid_coverage"]==1
    assert assignment_hash(labels)==assignment_hash(labels+100)


def test_historical_collection_does_not_invent_wall_clock(tmp_path):
    p=tmp_path/"run";p.mkdir()
    d="2026-06-21"
    def put(rel,value):
        f=p/rel;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(value))
    put("full_pipeline_report.json",{"status":"completed","daily_results":[{"day":d,"raw_rows":10,"chunks":1,
        "chunk_components":3,"daily_supercomponents":2,"uncovered_rows":1}],"monthly_results":[]})
    put(f"structural/{d}/report.json",{"day":d,"status":"completed","raw_rows":10,"runtime_seconds":12})
    put(f"structural/{d}/hierarchy.json",{"runtime_seconds":2})
    put(f"evaluation/{d}/evaluation.json",{"day":d,"status":"completed","runtime_seconds":4,
        "compression":{"counts":[10,5,3,2],"source_bytes":100,"artifact_bytes_including_mappings":50}})
    put(f"behavioral_refinement/{d}/report.json",{"day":d,"status":"completed","rows":10,"uncovered_rows":1,"runtime_seconds":1})
    r=collect(p,tmp_path/"out")
    assert r["sum_measured_daily_stage_seconds_not_wall"]==17
    assert r["other_structural_seconds_residual"]==10
    assert r["historical_peak_rss_bytes"] is None and r["historical_monthly_seconds"] is None


def test_reproduction_comparison_ignores_runtime_but_not_coverage(tmp_path):
    for name in ("a","b"):
        p=tmp_path/name;p.mkdir()
        (p/"manifest.json").write_text(json.dumps({"transform_sha256":"a","samples":{}}))
        row={"experiment":"A","method":"x","day":"d","seed":42,"scope":"chunk","chunk":0,
             "coverage":1.,"seconds":1 if name=="a" else 2}
        (p/"observations.jsonl").write_text(json.dumps(row)+"\n")
    r=compare_runs(tmp_path/"a",tmp_path/"b",tmp_path/"same.json")
    assert r["scientific_observations_match"]
    row=json.loads((tmp_path/"b"/"observations.jsonl").read_text());row["coverage"]=.9
    (tmp_path/"b"/"observations.jsonl").write_text(json.dumps(row)+"\n")
    r=compare_runs(tmp_path/"a",tmp_path/"b",tmp_path/"different.json")
    assert not r["scientific_observations_match"]


def test_process_isolated_runner(tmp_path):
    from types import SimpleNamespace
    rng=np.random.default_rng(42)
    x=np.tile([1.,0.],(50,1))+rng.normal(0,.01,(50,2))
    b=np.zeros((50,2));c=np.zeros((50,1));m=np.ones(50)
    p=tmp_path/"atoms.npz";np.savez(p,x=x,b=b,c=c,mass=m)
    a=SimpleNamespace(threads=1,timeout=60,linkage_memory_gib=1)
    results=[isolated(a,p,50,42,name) for name in ("original","blocked","complete_link")]
    assert all(r["status"]=="completed" for r in results),results
    assert results[0]["assignment_sha256"]==results[1]["assignment_sha256"]
    assert all(r["pair_violations"]==0 and r["capacity_violations"]==0 for r in results)
