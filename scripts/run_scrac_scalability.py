"""Independent, isolated benchmark of production and blocked SCRAC vs Complete-Link.
Uses existing daily component descriptors, never edits the historical artifacts.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import linkage,to_tree
from scipy.spatial.distance import squareform
import psutil

from graph.sc_fagc import mixed_similarity
from graph.direct_scrac import direct_scrac
from graph.direct_scrac_blocked import direct_scrac_blocked

BLOCK=64
DEFAULTS={"threshold":.85,"capacity":200,"lambda_size":.20,"acceptance_threshold":.75,"anchor_ratio":.10}


def read_atoms(path):
    with np.load(path,allow_pickle=False) as f:
        values=tuple(np.asarray(f[k]) for k in ("x","b","c","mass"))
    if not len(values[0]) or len({len(v) for v in values})!=1:
        raise ValueError("invalid historical atoms")
    return values


def subset(path,n,seed):
    a=read_atoms(path)
    if n>len(a[0]):
        raise ValueError(f"requested {n}; only {len(a[0])} available")
    idx=np.sort(np.random.default_rng(seed).permutation(len(a[0]))[:n])
    return tuple(v[idx] for v in a),hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()


def complete_link(f,threshold,capacity):
    """Standard agglomerative Complete-Link followed by strict threshold/capacity tree cut.
    Fill condensed distances rowwise: avoids an extra full square matrix.
    """
    n=len(f[0])
    if n==1:return np.zeros(1,dtype=np.int64)
    dist=np.empty(n*(n-1)//2,dtype=np.float64)
    for i in range(0,n,BLOCK):
        q=tuple(v[i:i+BLOCK] for v in f)
        ss=mixed_similarity(*q,*f)
        for j,row in enumerate(ss,i):
            offset=n*j-j*(j+1)//2
            dist[offset:offset+n-j-1]=1.-row[j+1:]
    z=linkage(dist,method="complete")
    groups=np.empty(n,dtype=np.int64)
    stack=[to_tree(z)]
    gid=0
    while stack:
        node=stack.pop()
        if node.is_leaf() or (node.dist<1.-threshold and node.count<=capacity):
            groups[np.asarray(node.pre_order(),dtype=np.int64)]=gid
            gid+=1
        else:
            stack.extend((node.right,node.left))
    return groups


def partition_quality(f,mass,labels,threshold,capacity):
    """Descriptor-level evaluation only. Mass-weighting is a proxy, not raw-row coverage."""
    labels=np.unique(labels,return_inverse=True)[1]
    sizes=np.bincount(labels)
    counts=0; total=0.; min_value=None; violations=0
    covered=0; mass_covered=0.; assigned_sum=0.; group_mass=0.
    order=np.argsort(labels,kind="stable")
    cuts=np.r_[0,np.cumsum(sizes)]
    for h in range(len(sizes)):
        ids=order[cuts[h]:cuts[h+1]]
        a=tuple(v[ids] for v in f)
        sim=mixed_similarity(*a,*a)
        if len(ids)>1:
            v=sim[np.triu_indices(len(ids),1)]
            counts+=len(v); total+=float(v.sum())
            low=float(v.min())
            min_value=low if min_value is None else min(min_value,low)
            violations+=int((v<=threshold).sum())
        # Retained input descriptor medoid, by unweighted mean similarity.
        # Evaluates the same representative convention for all methods.
        med=int(np.argmax(sim.mean(axis=1)))
        s=sim[:,med]
        valid=s>threshold
        covered+=int(valid.sum())
        mass_covered+=float(mass[ids][valid].sum())
        assigned_sum+=float(s.sum())
        group_mass+=float(mass[ids].sum())
    return {"groups":int(len(sizes)),"max_size":int(sizes.max()),
            "singleton_groups":int((sizes==1).sum()),
            "capacity_violations":int((sizes>capacity).sum()),
            "pair_violations":violations,"within_pair_count":counts,
            "within_pair_mean":total/counts if counts else None,
            "within_pair_min":min_value,"descriptor_medoid_coverage":covered/len(labels),
            "mass_weighted_descriptor_coverage_proxy":mass_covered/float(mass.sum()),
            "mean_assigned_descriptor_similarity":assigned_sum/len(labels),
            "mass_error":abs(group_mass-float(mass.sum()))}


def assignment_hash(labels):
    # Canonicalize group identifiers by first occurrence.
    _,first,inv=np.unique(labels,return_index=True,return_inverse=True)
    order=np.argsort(first)
    remap=np.empty(len(order),dtype=np.int64)
    remap[order]=np.arange(len(order))
    return hashlib.sha256(remap[inv].astype("<i8").tobytes()).hexdigest()


def worker(a):
    f,h=subset(Path(a.atoms),a.n,a.seed)
    x,b,c,mass=f
    params=dict(DEFAULTS,threshold=a.threshold,capacity=a.capacity,
                lambda_size=a.penalty,acceptance_threshold=a.acceptance,seed=a.seed)
    base=psutil.Process().memory_info().rss
    print(json.dumps({"phase":"ready","sample_hash":h,"baseline_rss_bytes":base}),flush=True)
    # Parent sends acknowledgment after its sampler is active.
    sys.stdin.readline()
    start=time.perf_counter()
    if a.method=="original":
        labels,stats=direct_scrac(x,b,c,mass,**params)
    elif a.method=="blocked":
        labels,stats=direct_scrac_blocked(x,b,c,mass,**params)
    else:
        labels=complete_link((x,b,c),a.threshold,a.capacity)
        stats={}
    secs=time.perf_counter()-start
    print(json.dumps({"phase":"assignment_done","seconds":secs,
                      "assignment_end_rss_bytes":psutil.Process().memory_info().rss}),flush=True)
    sys.stdin.readline()
    quality=partition_quality((x,b,c),mass,labels,a.threshold,a.capacity)
    print(json.dumps({"status":"completed","seconds":secs,"sample_hash":h,
                      "assignment_sha256":assignment_hash(labels),
                      "boundary_rechecks":stats.get("boundary_rechecks"),**quality},
                     allow_nan=False),flush=True)


def isolated(a,path,n,seed,method,threshold=.85,capacity=200,penalty=.20,acceptance=.75):
    """Process-isolated runtime and RSS; parent samples at 20 ms, quality excluded."""
    import queue
    import threading
    cmd=[sys.executable,"-m","scripts.run_scrac_scalability","worker",
         "--atoms",str(path),"--n",str(n),"--seed",str(seed),"--method",method,
         "--threshold",str(threshold),"--capacity",str(capacity),"--penalty",str(penalty),
         "--acceptance",str(acceptance)]
    env=dict(os.environ)
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
        env[key]=str(a.threads)
    # Linkage may allocate multiple condensed vectors; guard before launch.
    estimate=3*8*(n*(n-1)//2)+128*1024**2
    if method=="complete_link" and estimate>a.linkage_memory_gib*1024**3:
        return {"status":"skipped_memory_budget","estimated_linkage_bytes":estimate}
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                       text=True,bufsize=1,env=env)
    q=queue.Queue(); errors=[]
    def reader():
        for line in p.stdout:
            q.put(line)
        q.put(None)
    def err_reader():
        for line in p.stderr:
            errors.append(line)
    threading.Thread(target=reader,daemon=True).start()
    err_thread=threading.Thread(target=err_reader,daemon=True); err_thread.start()
    deadline=time.monotonic()+a.timeout
    proc=psutil.Process(p.pid); peak=0; base=None
    def receive(sample=False):
        nonlocal peak
        while time.monotonic()<deadline:
            if sample:
                try:peak=max(peak,proc.memory_info().rss)
                except psutil.Error:pass
            try:
                line=q.get(timeout=.02)
            except queue.Empty:
                continue
            if line is None:raise RuntimeError("child exited: "+"".join(errors)[-2000:])
            try:return json.loads(line)
            except json.JSONDecodeError:continue
        raise TimeoutError("method exceeded configured wall-clock timeout")
    try:
        ready=receive(); base=ready["baseline_rss_bytes"]; peak=base
        p.stdin.write("\n");p.stdin.flush()
        done=receive(sample=True)
        peak=max(peak,done["assignment_end_rss_bytes"])
        p.stdin.write("\n");p.stdin.flush()
        result=receive()
        p.wait(timeout=10)
        if p.returncode!=0:raise RuntimeError("child failed")
        result.update(sampled_peak_rss_bytes=peak,baseline_rss_bytes=base,
                      sampled_incremental_rss_bytes=max(0,peak-base))
        return result
    except TimeoutError as e:
        return {"status":"timeout","error":str(e),"sampled_peak_rss_bytes":peak or None}
    except Exception as e:
        return {"status":"failed","error":str(e),"stderr_tail":"".join(errors)[-2000:]}
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        err_thread.join(timeout=1)


def write_csv(path,rows):
    fields=sorted({key for row in rows for key in row})
    if not fields:return
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    def record(day,n,seed,method,params,phase):
        path=Path(a.pipeline_root)/"structural"/day/"atoms.npz"
        print(f"{phase} {day} n={n} seed={seed} {method} {params}",flush=True)
        if not path.is_file():
            result={"status":"missing_input"}
        else:
            result=isolated(a,path,n,seed,method,**params)
        row=dict(phase=phase,day=day,n=n,seed=seed,method=method,**params,**result)
        rows.append(row)
        with (out/"observations.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        write_csv(out/"observations.csv",rows)
        return row
    default=dict(threshold=.85,capacity=200,penalty=.20,acceptance=.75)
    manifest={"status":"running","config":vars(a),"commit":subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),
        "atoms_sha256":{},"scope":"historical daily input descriptors; not raw rows",
        "thread_limit":a.threads,"memory":"process RSS at 20ms; assignment only",
        "timing":"assignment including priority selection; excludes input and quality evaluation",
        "complete_link_memory_guard":"conservative estimate; skip rather than force memory exhaustion"}
    for day in set(a.days+[a.calibration_day] if a.tune else a.days):
        p=Path(a.pipeline_root)/"structural"/day/"atoms.npz"
        if p.is_file():manifest["atoms_sha256"][day]=hashlib.sha256(p.read_bytes()).hexdigest()
    def save():
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    save()
    # Optional fixed one-factor-at-a-time parameter grid. No evaluation-day
    # tuning. Choose lexicographic compression subject to original coverage
    # and zero violations, then smallest mean time; all trials retained.
    selected=default
    if a.tune:
        n=a.tune_n; seed=42
        trials=[default]
        for k,vals in (("capacity",[25,50,100]),("penalty",[0.,.10,.50]),
                       ("acceptance",[.65,.85]),("threshold",[.80,.90,.95])):
            for value in vals:trials.append(dict(default,**{k:value}))
        calibration=[record(a.calibration_day,n,seed,"blocked",p,"calibration") for p in trials]
        # Never lower the scientific complete-link threshold to improve results.
        # Alternative thresholds are sensitivity runs, not eligible for selection.
        base=calibration[0]
        eligible=[r for r in calibration if r["status"]=="completed" and
                  base["status"]=="completed" and r["threshold"]==default["threshold"] and
                  r["capacity"]==default["capacity"] and
                  r["capacity_violations"]==r["pair_violations"]==0 and
                  r["descriptor_medoid_coverage"]>=base["descriptor_medoid_coverage"]-1e-12 and
                  r["within_pair_mean"] is not None and base["within_pair_mean"] is not None and
                  r["within_pair_mean"]>=base["within_pair_mean"]-1e-12]
        if eligible:
            choice=min(eligible,key=lambda r:(r["groups"],-r["descriptor_medoid_coverage"],r["seconds"]))
            selected={k:choice[k] for k in default}
        manifest["selected_calibration_parameters"]=selected
        save()
    for day in a.days:
        for seed in a.seeds:
            for n in a.sizes:
                for method in ("original","blocked","complete_link"):
                    record(day,n,seed,method,default,"evaluation")
                if a.tune and selected!=default:
                    record(day,n,seed,"blocked",selected,"held_out_tuned")
    checks=[]
    for day in a.days:
        for seed in a.seeds:
            for n in a.sizes:
                group=[r for r in rows if r["phase"]=="evaluation" and r["day"]==day and r["n"]==n and r["seed"]==seed]
                d={r["method"]:r for r in group}
                x=d["original"];y=d["blocked"];z=d["complete_link"]
                parity=(x["assignment_sha256"]==y["assignment_sha256"] and
                        x["sample_hash"]==y["sample_hash"]) if x["status"]==y["status"]=="completed" else None
                checks.append({"day":day,"n":n,"seed":seed,"partition_parity":parity,
                               "original_over_blocked_speedup":x["seconds"]/y["seconds"] if parity else None,
                               "complete_link_over_blocked_speedup":z["seconds"]/y["seconds"] if z["status"]==y["status"]=="completed" else None})
    write_csv(out/"paired_comparison.csv",checks)
    manifest["status"]="completed_with_reported_method_statuses"
    manifest["partition_mismatches"]=sum(r["partition_parity"] is False for r in checks)
    save()
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    w=sub.add_parser("worker")
    w.add_argument("--atoms",required=True);w.add_argument("--n",type=int,required=True)
    w.add_argument("--seed",type=int,required=True);w.add_argument("--method",choices=("original","blocked","complete_link"),required=True)
    w.add_argument("--threshold",type=float,required=True);w.add_argument("--capacity",type=int,required=True)
    w.add_argument("--penalty",type=float,required=True);w.add_argument("--acceptance",type=float,required=True)
    a=sub.add_parser("run")
    a.add_argument("--pipeline-root",default="artifacts/full_pipeline_run")
    a.add_argument("--output",required=True)
    a.add_argument("--days",nargs="+",default=["2026-06-24","2026-07-06"])
    a.add_argument("--sizes",nargs="+",type=int,default=[1000,2500,5000,10000,20000])
    a.add_argument("--seeds",nargs="+",type=int,default=[42])
    a.add_argument("--threads",type=int,default=1);a.add_argument("--timeout",type=float,default=900)
    a.add_argument("--linkage-memory-gib",type=float,default=4)
    a.add_argument("--tune",action="store_true");a.add_argument("--calibration-day",default="2026-06-22")
    a.add_argument("--tune-n",type=int,default=2500)
    args=p.parse_args()
    if args.command=="worker":worker(args);return
    if min(args.sizes)<1 or args.threads<1 or args.timeout<=0 or args.linkage_memory_gib<=0 or args.tune_n<1:
        p.error("invalid size/threads/timeout/memory")
    if args.tune and args.calibration_day in args.days:p.error("calibration and evaluation days must differ")
    if len(set(args.days))!=len(args.days) or len(set(args.sizes))!=len(args.sizes) or len(set(args.seeds))!=len(args.seeds):
        p.error("duplicate days, sizes or seeds")
    run(args)


if __name__=="__main__":main()
