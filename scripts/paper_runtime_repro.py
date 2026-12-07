"""Paper V09 historical cost collection, live profiling and reproducibility audits."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import threading
from collections import defaultdict

import numpy as np
import scipy
import pyarrow
import psutil


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=str),encoding="utf-8")


def csv_write(path,rows):
    fields=sorted({k for r in rows for k in r})
    if not fields:return
    with Path(path).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def existing(path):
    return read(path) if path.is_file() else {}


def size_tree(path):
    if not path.is_dir():return None
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def sum_complete(rows,key):
    vals=[r.get(key) for r in rows]
    return sum(vals) if vals and all(v is not None for v in vals) else None


def collect(pipeline_root,output):
    root=Path(pipeline_root).resolve()
    out=Path(output).resolve()
    if root==out or root in out.parents:raise ValueError("output must be outside historical run")
    report=read(root/"full_pipeline_report.json")
    out.mkdir(parents=True,exist_ok=False)
    days=[]; missing=[]
    for item in report["daily_results"]:
        day=item["day"]
        sp=root/"structural"/day/"report.json"
        hp=sp.parent/"hierarchy.json"
        ep=root/"evaluation"/day/"evaluation.json"
        bp=root/"behavioral_refinement"/day/"report.json"
        s,h,e,b=[existing(p) for p in (sp,hp,ep,bp)]
        for p,v in zip((sp,hp,ep,bp),(s,h,e,b)):
            if not v:missing.append(str(p.relative_to(root)))
        for v in (s,e,b):
            if v and (v.get("day")!=day or v.get("status")!="completed"):
                raise ValueError(f"{day}: historical report mismatch")
        if s and s["raw_rows"]!=item["raw_rows"]:raise ValueError("structural count mismatch")
        if e and e["compression"]["counts"][0]!=item["raw_rows"]:raise ValueError("evaluation count mismatch")
        if b and (b["rows"]!=item["raw_rows"] or b["uncovered_rows"]!=item["uncovered_rows"]):
            raise ValueError("BRR count mismatch")
        st=s.get("runtime_seconds"); ht=h.get("runtime_seconds")
        et=e.get("runtime_seconds"); bt=b.get("runtime_seconds")
        comp=e.get("compression",{})
        total=st+et+bt if all(v is not None for v in (st,et,bt)) else None
        row={"day":day,"raw_rows":item["raw_rows"],"chunks":item["chunks"],
             "chunk_components":item["chunk_components"],"daily_representatives":item["daily_supercomponents"],
             "uncovered_rows":item["uncovered_rows"],"structural_seconds_including_daily":st,
             "daily_hierarchy_seconds_subset_of_structural":ht,
             "other_structural_seconds_residual":st-ht if st is not None and ht is not None and st>=ht else None,
             "exact_evaluation_seconds":et,"brr_audit_seconds":bt,
             "sum_measured_daily_stage_seconds_not_wall":total,
             "rows_per_summed_stage_second":item["raw_rows"]/total if total else None,
             "source_parquet_bytes_from_report":comp.get("source_bytes"),
             "structural_bytes_at_evaluation":comp.get("artifact_bytes_including_mappings"),
             "current_structural_bytes":size_tree(sp.parent),
             "current_evaluation_bytes":size_tree(ep.parent),
             "current_brr_bytes":size_tree(bp.parent),
             "peak_rss_bytes":None}
        days.append(row)
    categories=defaultdict(lambda:{"bytes":0,"files":0})
    for p in root.rglob("*"):
        if not p.is_file():continue
        rel=p.relative_to(root)
        # Disjoint category keys; all current files counted once.
        if len(rel.parts)>1:
            key=rel.parts[0]+"/"+p.name
        else:key="root/"+p.name
        categories[key]["bytes"]+=p.stat().st_size
        categories[key]["files"]+=1
    storage=[{"category":k,**v} for k,v in sorted(categories.items())]
    source=sum_complete(days,"source_parquet_bytes_from_report")
    total_bytes=sum(r["bytes"] for r in storage)
    summary={"status":"completed","historical_run_status":report["status"],"days":len(days),
             "raw_rows":sum(r["raw_rows"] for r in days),"chunks":sum(r["chunks"] for r in days),
             "daily_representatives":sum(r["daily_representatives"] for r in days),
             "monthly_results":report["monthly_results"],"uncovered_rows":sum(r["uncovered_rows"] for r in days),
             "missing_reports":missing,"source_parquet_bytes_from_reports":source,
             "current_full_run_artifact_bytes":total_bytes,
             "source_to_all_current_artifact_ratio":source/total_bytes if source and total_bytes else None,
             "historical_peak_rss_bytes":None,"historical_monthly_seconds":None,
             "historical_total_wall_seconds":None,
             "limitations":["Historical structural runtime includes daily hierarchy; do not sum it twice.",
             "Exact evaluation includes raw reading, exact nearest scores and artifact writes; BRR reuses those scores.",
             "No historic per-substage timings, Peak RSS, monthly runtime or total wall clock in original report.",
             "Current file sizes include all stored run artifacts and may differ from historical sizes; Parquet bytes are already compressed.",
             "No raw records, source paths or mappings exported."]}
    for key in ("structural_seconds_including_daily","daily_hierarchy_seconds_subset_of_structural",
                "other_structural_seconds_residual","exact_evaluation_seconds","brr_audit_seconds",
                "sum_measured_daily_stage_seconds_not_wall","structural_bytes_at_evaluation",
                "current_structural_bytes","current_evaluation_bytes","current_brr_bytes"):
        summary[key]=sum_complete(days,key)
    csv_write(out/"historical_daily_costs.csv",days)
    csv_write(out/"storage_inventory.csv",storage)
    write(out/"historical_summary.json",summary)
    return summary


def git(*args):
    return subprocess.check_output(["git",*args],stderr=subprocess.DEVNULL).decode("utf-8",errors="replace").strip()


def code_path(path):
    return path.endswith(".py") or path in ("requirements.txt","requirements-dev.txt","pyproject.toml","setup.py")


def fingerprint(output,transform,expected=None,data_root=None,days=None,hash_data=False):
    """Fingerprint current worktree content, not merely the checked-out commit."""
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    root=Path(git("rev-parse","--show-toplevel"))
    names=git("ls-files","-z","--cached","--others","--exclude-standard").split("\0")
    paths=sorted({p for p in names if code_path(p) and (root/p).is_file()})
    current={p:{"sha256":sha(root/p),"git_blob":git("hash-object","--",str(root/p))} for p in paths}
    comparison=None
    if expected:
        # git ls-tree returns content hashes for the actual expected commit.
        expected_sha=git("rev-parse",expected+"^{commit}")
        entries=git("ls-tree","-r","-z",expected_sha).split("\0")
        target={}
        for e in entries:
            if not e:continue
            meta,path=e.split("\t",1)
            if code_path(path):target[path]=meta.split()[2]
        changed=sorted(p for p in target if p in current and current[p]["git_blob"]!=target[p])
        missing=sorted(set(target)-set(current))
        extra=sorted(set(current)-set(target))
        comparison={"expected_commit":expected_sha,"changed":changed,"missing":missing,
                    "extra":extra,"all_expected_code_matches":not changed and not missing,
                    "exact_code_file_set_matches":not changed and not missing and not extra}
    files=[]
    if data_root and days:
        base=Path(data_root)
        for day in days:
            paths=sorted((base/f"date={day}").glob("type=*/*.parquet"))
            for p in paths:
                if p.parent.name not in ("type=normal","type=attacks"):continue
                entry={"day":day,"size_bytes":p.stat().st_size}
                # Hash relative file identity; do not publish raw paths.
                entry["relative_path_sha256"]=hashlib.sha256(p.relative_to(base).as_posix().encode()).hexdigest()
                if hash_data:entry["content_sha256"]=sha(p)
                files.append(entry)
    result={"head":git("rev-parse","HEAD"),"branch":git("branch","--show-current"),
            "git_dirty":bool(git("status","--porcelain")),"comparison":comparison,
            "source_files":current,"transform_sha256":sha(transform),
            "dataset_manifest":files,"data_hash_mode":"content" if hash_data else "path and size only",
            "environment":{"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,
                           "scipy":scipy.__version__,"pyarrow":pyarrow.__version__,"psutil":psutil.__version__,
                           "logical_cpus":psutil.cpu_count(),"ram_bytes":psutil.virtual_memory().total,
                           "threads":{k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}},
            "limitation":"Current worktree fingerprint cannot retroactively prove the code used by an earlier dirty run."}
    out.parent.mkdir(parents=True,exist_ok=True)
    write(out,result);return result


def compare_runs(left,right,output,atol=1e-10):
    """Compare deterministic scientific observations, ignoring timings and RSS."""
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    l,r=Path(left),Path(right)
    def load(folder):
        rows=[json.loads(line) for line in (folder/"observations.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        key=lambda x:tuple(x.get(k) for k in ("experiment","method","day","seed","scope","chunk"))
        data={key(row):row for row in rows}
        if len(data)!=len(rows):raise ValueError("duplicate observation keys")
        return data
    a,b=load(l),load(r)
    exclude=lambda k:("seconds" in k or "rss" in k or k in ("error","stderr_tail"))
    diffs=[]
    for key in sorted(set(a)&set(b),key=str):
        for field in sorted(set(a[key])|set(b[key])):
            if exclude(field):continue
            x=a[key].get(field);y=b[key].get(field)
            if isinstance(x,(int,float)) and not isinstance(x,bool) and isinstance(y,(int,float)) and not isinstance(y,bool):
                ok=abs(x-y)<=atol
            else:ok=x==y
            if not ok:diffs.append({"key":key,"field":field,"left":x,"right":y})
    lm=read(l/"manifest.json");rm=read(r/"manifest.json")
    metadata_equal={k:lm.get(k)==rm.get(k) for k in ("transform_sha256","samples")}
    result={"left_observations":len(a),"right_observations":len(b),
            "only_left":len(set(a)-set(b)),"only_right":len(set(b)-set(a)),
            "mismatch_count":len(diffs),"differences":diffs,
            "metadata_equal":metadata_equal,"absolute_tolerance":atol,
            "scientific_observations_match":set(a)==set(b) and not diffs and all(metadata_equal.values()),
            "limitation":"Numerical output repeatability, not evidence of independence of samples or historic code identity."}
    out.parent.mkdir(parents=True,exist_ok=True);write(out,result);return result


def profile(root,transform,output,days):
    """Instrument the unmodified production pipeline on explicit days in a new directory."""
    from scripts import run_full_pipeline_batch as full
    from scripts import run_chunked_scrac_day as chunk
    from scripts import run_period_batch as period
    from evaluation import hierarchical_evaluation as evaluate
    from refinement import run as brr
    from graph import direct_scrac as scrac
    from hierarchy import temporal
    from preprocessing.transform import Transform

    out=Path(output)
    out.mkdir(parents=True,exist_ok=False)
    stats=defaultdict(lambda:{"calls":0,"inclusive_seconds":0.,"exclusive_seconds":0.,
                              "sampled_peak_rss_bytes":0})
    stack=[]; patches=[]
    proc=psutil.Process();stop=threading.Event()
    overall_peak=[proc.memory_info().rss]
    def sampler():
        while not stop.wait(.02):
            rss=proc.memory_info().rss
            overall_peak[0]=max(overall_peak[0],rss)
            for name in tuple(stack):
                stats[name]["sampled_peak_rss_bytes"]=max(stats[name]["sampled_peak_rss_bytes"],rss)
    thread=threading.Thread(target=sampler,daemon=True)
    def wrap(name,fn,*a,**kw):
        start=time.perf_counter();rss=proc.memory_info().rss
        stats[name]["calls"]+=1
        stats[name]["sampled_peak_rss_bytes"]=max(stats[name]["sampled_peak_rss_bytes"],rss)
        old_children=stats[name].get("_child_seconds",0.)
        stack.append(name)
        try:return fn(*a,**kw)
        finally:
            elapsed=time.perf_counter()-start
            stack.pop()
            child=stats[name].get("_child_seconds",0.)-old_children
            stats[name]["inclusive_seconds"]+=elapsed
            stats[name]["exclusive_seconds"]+=max(0.,elapsed-child)
            stats[name]["sampled_peak_rss_bytes"]=max(stats[name]["sampled_peak_rss_bytes"],proc.memory_info().rss)
            if stack:
                p=stats[stack[-1]];p["_child_seconds"]=p.get("_child_seconds",0.)+elapsed
    def patch(module,attr,name):
        old=getattr(module,attr)
        patches.append((module,attr,old))
        def wrapped(*a,**kw):return wrap(name,old,*a,**kw)
        setattr(module,attr,wrapped)
    def patch_generator(module,attr,name):
        old=getattr(module,attr);patches.append((module,attr,old))
        def wrapped(*a,**kw):
            gen=old(*a,**kw)
            while True:
                try:value=wrap(name,next,gen)
                except StopIteration:return
                yield value
        setattr(module,attr,wrapped)

    # High-level calls and instrumented inner aliases used by actual pipeline.
    patch(chunk,"run_day","structural_total")
    patch(evaluate,"evaluate","exact_evaluation_total")
    patch(brr,"run","brr_total")
    patch(period,"build_monthly","monthly_total")
    patch_generator(chunk,"chunks","read_sort_structural")
    patch_generator(evaluate,"chunks","read_sort_evaluation")
    patch(Transform,"apply","zca_apply")
    patch(chunk,"select_representatives","raw_representative_selection")
    patch(chunk,"build_indexed_graph","indexed_graph")
    patch(chunk,"direct_scrac","chunk_scrac")
    patch(temporal,"direct_scrac","daily_scrac")
    patch(period,"direct_scrac","monthly_scrac")
    patch(scrac,"select_representatives","scrac_priority_selection")
    patch(chunk,"build_temporal_hierarchy","daily_hierarchy")
    patch(evaluate,"nearest","exact_nearest_scores")
    start=time.perf_counter();thread.start()
    status="failed";error=None;result=None
    try:
        result=full.run(root,transform,out/"pipeline",requested_days=days)
        status="completed"
    except BaseException as e:
        error=repr(e)
        raise
    finally:
        wall=time.perf_counter()-start
        stop.set();thread.join()
        overall_peak[0]=max(overall_peak[0],proc.memory_info().rss)
        for module,attr,old in reversed(patches):setattr(module,attr,old)
        rows=[{"stage":name,**{k:v for k,v in val.items() if not k.startswith("_")}} for name,val in sorted(stats.items())]
        csv_write(out/"profile_stages.csv",rows)
        raw=sum(r["raw_rows"] for r in result["daily_results"]) if result else None
        write(out/"profile_summary.json",{"status":status,"error":error,"days":days,"raw_rows":raw,
              "wall_seconds":wall,"rows_per_second":raw/wall if raw else None,
              "sampled_process_peak_rss_bytes":overall_peak[0],"stages":rows,
              "commit":git("rev-parse","HEAD"),"transform_sha256":sha(transform),
              "limitations":["Production algorithm unmodified; instrumentation and I/O perturb timing.",
              "Peak RSS sampled every 20 ms, includes shared resident memory, can miss brief peaks.",
              "Inclusive stage times overlap; exclusive time subtracts instrumented child calls only.",
              "Reading/sorting includes generator execution; uninstrumented I/O remains in parent exclusive time.",
              "No optimized SCRAC used in this profile."]})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    c=sub.add_parser("collect");c.add_argument("--pipeline-root",default="artifacts/full_pipeline_run");c.add_argument("--output",required=True)
    f=sub.add_parser("fingerprint");f.add_argument("--output",required=True);f.add_argument("--transform",default="artifacts/preprocessing/transform.npz")
    f.add_argument("--expected");f.add_argument("--data-root");f.add_argument("--days",nargs="+");f.add_argument("--hash-data",action="store_true")
    k=sub.add_parser("compare");k.add_argument("--left",required=True);k.add_argument("--right",required=True);k.add_argument("--output",required=True);k.add_argument("--atol",type=float,default=1e-10)
    r=sub.add_parser("profile");r.add_argument("--root",default="dataset/parquet");r.add_argument("--transform",default="artifacts/preprocessing/transform.npz")
    r.add_argument("--output",required=True);r.add_argument("--days",nargs="+",required=True)
    a=p.parse_args()
    if a.command=="collect":result=collect(a.pipeline_root,a.output)
    elif a.command=="fingerprint":result=fingerprint(a.output,a.transform,a.expected,a.data_root,a.days,a.hash_data)
    elif a.command=="compare":result=compare_runs(a.left,a.right,a.output,a.atol)
    else:result=profile(a.root,a.transform,a.output,a.days)
    if a.command!="profile":print(json.dumps({k:v for k,v in result.items() if k not in ("source_files","dataset_manifest","differences")},indent=2,default=str))


if __name__=="__main__":main()
