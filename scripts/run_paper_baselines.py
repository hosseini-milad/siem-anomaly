"""Paper V08 controlled baseline benchmark; never modifies production or source artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import scipy
import pyarrow
import psutil
from scipy.cluster.hierarchy import linkage, to_tree, cut_tree
from scipy.spatial.distance import squareform
from scipy.spatial import cKDTree
from scipy.sparse import block_diag, triu
from scipy.sparse.csgraph import connected_components

from graph.pilot import chunks
from graph.direct_scrac import direct_scrac
from graph.sc_fagc import mixed_similarity
from graph.sparse import build_indexed_graph, build_graph
from preprocessing.reduction import embedding, select_representatives, select_representatives_scored
from preprocessing.transform import Transform
from hierarchy.temporal import _aggregate_descriptors
from evaluation.topology_metrics import evaluate_topology_metrics, quotient_graph
from evaluation.representation import nearest
from refinement.behavioral_mapping import refine

TAU = .85
CAP = 200
BLOCK = 128
SEEDS = (42, 43, 44, 45, 46)


def measured(fn):
    """Sample process RSS; includes resident shared input; not OS high-water mark."""
    p = psutil.Process()
    peak = [p.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.02):
            peak[0] = max(peak[0], p.memory_info().rss)
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    start = time.perf_counter()
    try:
        value = fn()
    finally:
        elapsed = time.perf_counter() - start
        peak[0] = max(peak[0], p.memory_info().rss)
        stop.set()
        worker.join()
    return value, {"seconds": elapsed, "sampled_peak_rss_bytes": peak[0]}


def take(features, ids):
    return tuple(a[ids] for a in features)


def dist2(e, refs):
    # Squared Euclidean in the shared mixed embedding, including zero norms.
    return np.maximum(0., np.sum(e*e, axis=1)[:,None] +
                      np.sum(refs*refs, axis=1)[None,:] - 2*(e@refs.T))


def farthest_first(e, k, seed):
    rng = np.random.default_rng(seed)
    ids = [int(rng.integers(len(e)))]
    best = dist2(e, e[ids]).ravel()
    while len(ids) < k:
        best[ids] = -np.inf
        j = int(best.argmax())
        ids.append(j)
        best = np.minimum(best, dist2(e, e[j:j+1]).ravel())
    return np.asarray(ids)


def euclidean_assign(e, ids):
    out = np.empty(len(e), dtype=int)
    for i in range(0, len(e), BLOCK):
        out[i:i+BLOCK] = dist2(e[i:i+BLOCK], e[ids]).argmin(axis=1)
    out[ids] = np.arange(len(ids))  # deterministic ownership for duplicates
    return out


def alternate_medoids(e, k, seed, iterations=5):
    """Lloyd-style K-medoids, Euclidean mixed embedding, random distinct init.
    Not PAM swap optimization; bounded iterations and blockwise distance sums.
    """
    ids = np.random.default_rng(seed).choice(len(e), k, replace=False)
    for _ in range(iterations):
        g = euclidean_assign(e, ids)
        new = ids.copy()
        for h in range(k):
            ix = np.flatnonzero(g == h)
            if len(ix) < 2:
                continue
            cost = np.concatenate([
                np.sqrt(dist2(e[ix[i:i+BLOCK]], e[ix])).sum(axis=1)
                for i in range(0, len(ix), BLOCK)
            ])
            new[h] = ix[cost.argmin()]
        if np.array_equal(new, ids):
            break
        ids = new
    return ids, euclidean_assign(e, ids)


def exact_selection(f, ids):
    """Common mixed-similarity scoring; force selected rows to own themselves."""
    ids = np.asarray(ids, dtype=int)
    if len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= len(f[0]))):
        raise ValueError("invalid representative indices")
    n = len(f[0])
    g = np.empty(n, dtype=int)
    s = np.empty(n)
    refs = take(f, ids)
    for i in range(0, n, BLOCK):
        q = mixed_similarity(*take(f, slice(i,i+BLOCK)), *refs)
        g[i:i+len(q)] = q.argmax(axis=1)
        s[i:i+len(q)] = q.max(axis=1)
    g[ids] = np.arange(len(ids))
    valid = np.linalg.norm(f[0], axis=1) > 0
    s[ids] = np.where(valid[ids], 1., .4)
    return g, s, valid & valid[ids[g]]


def paired_similarity(f, refs, ids):
    x,b,c = f
    y,d,e = take(refs, ids)
    den = np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1)
    cos = np.divide(np.einsum("ij,ij->i", x,y),den,
                    out=np.zeros(len(x)),where=den>0)
    return np.clip(.6*cos+.4*np.column_stack((b==d,c==e)).mean(axis=1),-1,1)


def coverage_metrics(scores, valid=None, attacks=None, rare=None):
    if valid is None:
        valid = np.ones(len(scores), dtype=bool)
    covered = (scores > TAU) & valid
    out = {"rows":len(scores),"covered":int(covered.sum()),"coverage":float(covered.mean()),
           "mean_similarity":float(scores.mean()),"p05":float(np.quantile(scores,.05)),
           "p01":float(np.quantile(scores,.01))}
    for t in (.75,.80,.85,.90,.95):
        out["coverage_at_"+str(t)] = float(np.mean((scores>t)&valid))
    for name, mask in (("attack",attacks),("normal",None if attacks is None else ~attacks),("rare_proxy",rare)):
        if mask is not None:
            out[name+"_rows"] = int(mask.sum())
            out[name+"_covered"] = int((covered&mask).sum())
            out[name+"_coverage"] = float(covered[mask].mean()) if mask.any() else None
    return out


def linkage_partition(sim, cc, method, *, threshold=None, cap=None, target_labels=None):
    """Standard agglomerative linkage separately inside each source CC.
    In threshold mode, cut at strict similarity and optionally split oversized
    dendrogram branches. In matched mode use proposed group count per CC.
    """
    g = np.empty(len(cc), dtype=int)
    start = 0
    for component in np.unique(cc):
        ix = np.flatnonzero(cc == component)
        if len(ix)==1:
            g[ix]=start
            start+=1
            continue
        d = np.clip(1.-sim[np.ix_(ix,ix)],0.,2.)
        np.fill_diagonal(d,0.)
        z = linkage(squareform(d,checks=False), method=method)
        if target_labels is not None:
            k = len(np.unique(target_labels[ix]))
            local = cut_tree(z,n_clusters=[k]).ravel()
            g[ix] = start + local
            start += k
        else:
            stack=[to_tree(z)]
            while stack:
                node=stack.pop()
                if node.is_leaf() or (node.dist < 1.-threshold and
                                      (cap is None or node.count<=cap)):
                    g[ix[np.asarray(node.pre_order(),dtype=int)]]=start
                    start+=1
                else:
                    stack.extend((node.right,node.left))
    return g


def descriptors(f, mass, g):
    groups=[np.flatnonzero(g==h) for h in range(int(g.max())+1)]
    return _aggregate_descriptors(*f,mass,groups)


def actual_reps(f, g, desc):
    ids=[]
    for h in range(len(desc[0])):
        ix=np.flatnonzero(g==h)
        s=mixed_similarity(*take(f,ix),*take(desc,slice(h,h+1))).ravel()
        ids.append(ix[s.argmax()])
    return take(f,np.asarray(ids))


def partition_metrics(f, raw, mass, raw_map, g, sim, cc, attacks):
    g=np.unique(g,return_inverse=True)[1]
    sizes=np.bincount(g)
    pair_count=0; pair_sum=0.; min_sim=None; violations=0
    for h in range(len(sizes)):
        ix=np.flatnonzero(g==h)
        v=sim[np.ix_(ix,ix)][np.triu_indices(len(ix),1)]
        if len(v):
            pair_count+=len(v); pair_sum+=float(v.sum())
            low=float(v.min())
            min_sim=low if min_sim is None else min(min_sim,low)
            violations+=int((v<=TAU).sum())
    desc=descriptors(f,mass,g)
    refs=actual_reps(f,g,desc[:3])
    raw_group=g[raw_map]
    s=paired_similarity(raw,refs,raw_group)
    n=np.bincount(raw_group,minlength=len(sizes))
    a=np.bincount(raw_group,weights=attacks.astype(int),minlength=len(sizes))
    return {"groups":len(sizes),"input_nodes":len(g),"node_reduction":1-len(sizes)/len(g),
            "max_size":int(sizes.max()),"singletons":int((sizes==1).sum()),
            "capacity_violations":int((sizes>CAP).sum()),"pair_violations":violations,
            "within_pair_count":pair_count,"within_pair_mean":pair_sum/pair_count if pair_count else None,
            "within_pair_min":min_sim,"groups_crossing_cc":sum(len(np.unique(cc[g==h]))>1 for h in range(len(sizes))),
            "mass_error":float(abs(desc[3].sum()-mass.sum())),
            "partition_impurity":float(np.minimum(a,n-a).sum()/len(raw_group)),
            **coverage_metrics(s,attacks=attacks)}


def heavy_edge(g, target, seed=None):
    """Multilevel greedy matching; seed=None orders by descending weight.
    Optional random-edge matching is a separate structural control.
    Never merges disconnected components or invents edges.
    """
    labels=np.arange(g.shape[0])
    current=g
    rng=np.random.default_rng(seed)
    while current.shape[0]>target:
        co=triu(current,k=1,format="coo")
        order=np.lexsort((co.col,co.row,-co.data)) if seed is None else rng.permutation(co.nnz)
        n=current.shape[0]
        parent=np.arange(n)
        used=np.zeros(n,dtype=bool); merges=0
        for j in order:
            u,v=int(co.row[j]),int(co.col[j])
            if not used[u] and not used[v]:
                parent[v]=u; used[[u,v]]=True; merges+=1
                if n-merges<=target:
                    break
        if not merges:
            break
        parent=np.unique(parent,return_inverse=True)[1]
        labels=parent[labels]
        current=quotient_graph(current,parent)
    return labels


def loukas_variation(g, target, seed=42):
    """Optional upstream Loukas variation_edges; per-CC target allocation.
    Returns hard assignment for the common quotient audit, not native graph.
    """
    from pygsp import graphs
    from graph_coarsening.coarsening_utils import coarsen
    off=g.copy()
    off.setdiag(0); off.eliminate_zeros()
    ncc,cc=connected_components(off,directed=False)
    sizes=np.bincount(cc)
    q=max(target,ncc)
    capacities=sizes-1
    reduction=len(cc)-q
    if capacities.sum():
        ideal=reduction*capacities/capacities.sum()
        remove=np.floor(ideal).astype(int)
        order=np.argsort(-(ideal-remove),kind="stable")
        for j in order[:reduction-int(remove.sum())]:
            remove[j]+=1
    else:
        remove=np.zeros(ncc,dtype=int)
    labels=np.empty(len(cc),dtype=int); start=0
    np.random.seed(seed)  # upstream uses global NumPy RNG
    for h in range(ncc):
        ix=np.flatnonzero(cc==h)
        n=len(ix)
        if remove[h] == 0 or n < 3:
            local=np.arange(n)
        else:
            C,_,_,_=coarsen(graphs.Graph(off[ix][:,ix]),K=min(10,n-1),
                            r=float(remove[h]/n),method="variation_edges",
                            algorithm="greedy")
            mat=C.tocsc()
            mat.eliminate_zeros()
            if np.any(np.diff(mat.indptr)!=1):
                raise ValueError("upstream coarsening is not a hard partition")
            local=np.unique(mat.indices,return_inverse=True)[1]
        labels[ix]=start+local
        start+=len(np.unique(local))
    return labels


def candidate_recall(f, seed, sample_queries=128, k=12, pool=64, eps=.2):
    """Recall of eligible exact top-k before degree allocation.
    Same valid-row filtering and stable score/ID ties as build_indexed_graph.
    Sample query nodes, compare against all valid nodes in bounded blocks.
    """
    e,valid=embedding(*f)
    ids=np.flatnonzero(valid)
    if len(ids)<2:
        return {"query_count":0,"eligible_neighbors":0,"recalled_neighbors":0,
                "candidate_recall":None,"reranked_topk_recall":None}
    query=np.sort(np.random.default_rng(seed).choice(ids,min(sample_queries,len(ids)),replace=False))
    tree=cKDTree(e[ids])
    _,local=tree.query(e[query],k=min(pool+1,len(ids)),eps=eps,workers=1)
    candidates=ids[np.asarray(local).reshape(len(query),-1)]
    nref=0; found=0; reranked=0; nonempty=0; macro=[]; macro_top=[]
    for i in range(0,len(query),BLOCK):
        q=query[i:i+BLOCK]
        scores=mixed_similarity(*take(f,q),*take(f,ids))
        scores[q[:,None]==ids[None,:]]=-np.inf
        for row,j in enumerate(q):
            scores_i=scores[row]
            order=np.lexsort((ids,-scores_i))[:k]
            ref=ids[order[scores_i[order]>TAU]]
            if not len(ref):
                continue
            c=candidates[i+row]
            c=c[c!=j]
            nref+=len(ref); nonempty+=1
            overlap=int(np.isin(ref,c).sum())
            found+=overlap; macro.append(overlap/len(ref))
            local_scores=mixed_similarity(*take(f,slice(j,j+1)),*take(f,c)).ravel()
            sort=np.lexsort((c,-local_scores))[:k]
            final=c[sort[local_scores[sort]>TAU]]
            hits=int(np.isin(ref,final).sum())
            reranked+=hits; macro_top.append(hits/len(ref))
    return {"query_count":len(query),"queries_with_eligible_neighbors":nonempty,
            "eligible_neighbors":nref,"recalled_neighbors":found,
            "reranked_recalled_neighbors":reranked,
            "candidate_recall":found/nref if nref else None,
            "reranked_topk_recall":reranked/nref if nref else None,
            "candidate_recall_macro":float(np.mean(macro)) if macro else None,
            "reranked_topk_recall_macro":float(np.mean(macro_top)) if macro_top else None}


def topology_stats(g, labels, seed, target):
    report,q=evaluate_topology_metrics(g,labels,seed=seed)
    reach=report["reachability_preservation"]
    bridge=report["bridge_retention"]
    spec=report["spectral_distortion"]["comparison"]
    path=report["path_stretch"]["distance_ratio"]
    return {"target_groups":target,"input_nodes":g.shape[0],"groups":q.shape[0],
            "node_reduction":1-q.shape[0]/g.shape[0],"target_reached":q.shape[0]==target,
            "source_edges":int(triu(g,k=1).nnz),"output_edges":int(triu(q,k=1).nnz),
            "weight_retention":float(q.sum()/g.sum()) if g.sum()>0 else None,
            "reachability_retention":reach["reachable_pair_preservation_rate"],
            "artificial_reachability":reach["false_reachability_rate"],
            "pairwise_precision":report["connected_component_agreement"]["pairwise_partition_agreement"].get("pairwise_precision"),
            "bridge_count_retention":bridge["bridge_count_retention_rate"],
            "bridge_weight_retention":bridge["bridge_weight_retention_rate"],
            "path_median":path["median"],"path_p95":path["p95"],
            "spectral_mae":spec.get("mean_absolute_error"),
            "spectral_mre":spec.get("mean_relative_error_compared_nonzero_modes"),
            "spectral_status":spec["status"],"spectral_modes":spec["compared_eigenvalues"],
            "topology_audit_seconds":report["runtime_seconds"]}


def candidate_brr(f, refs, assigned, k):
    """KD candidates reranked with exact mixed scores; always include own."""
    both=tuple(np.concatenate((a,b)) for a,b in zip(f,refs))
    e,_=embedding(*both)
    n=len(f[0]); k=min(k,len(refs[0]))
    tree=cKDTree(e[n:])
    _,ids=tree.query(e[:n],k=k,eps=.2,workers=1)
    ids=np.asarray(ids).reshape(n,k)
    own=paired_similarity(f,refs,assigned)
    best=own.copy(); target=assigned.copy()
    for col in ids.T:
        s=paired_similarity(f,refs,col)
        improve=s>best
        best[improve]=s[improve]; target[improve]=col[improve]
    return best,target,n*(k+1)


def brr_variant(f, refs, assigned, local_ids, mode):
    own=paired_similarity(f,refs,assigned)
    n=len(own); nr=len(refs[0])
    if mode=="structural":
        return own,assigned.copy(),n
    if mode=="local":
        lookup=np.full(nr,-1,dtype=int)
        lookup[local_ids]=np.arange(len(local_ids))
        best,a,j=nearest(f,take(refs,local_ids),lookup[assigned],block=BLOCK)
        target,s,_=refine(assigned,local_ids[j],a,best,nr)
        return s,target,n*(len(local_ids)+1)
    if mode in ("candidate12","candidate64"):
        best,j,comparisons=candidate_brr(f,refs,assigned,int(mode[9:]))
        target,s,_=refine(assigned,j,own,best,nr)
        return s,target,comparisons+n
    if mode=="exact":
        best,a,j=nearest(f,refs,assigned,block=BLOCK)
        target,s,_=refine(assigned,j,a,best,nr)
        return s,target,n*(nr+1)
    if mode=="fallback":
        idx=np.flatnonzero(own<=TAU)
        s=own.copy(); target=assigned.copy()
        if len(idx):
            best,a,j=nearest(take(f,idx),refs,assigned[idx],block=BLOCK)
            t,v,_=refine(assigned[idx],j,a,best,nr)
            target[idx]=t; s[idx]=v
        return s,target,n+len(idx)*nr
    raise ValueError(mode)


def clean(v):
    if isinstance(v,dict):
        return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):
        return [clean(x) for x in v]
    if isinstance(v,np.generic):
        return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v):
        return None
    return v


def write_csv(path, rows):
    fields=sorted({k for row in rows for k in row})
    if not fields:
        return
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def run(args):
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    def record(exp,method,day,seed,scope,idx,values):
        row=clean(dict(experiment=exp,method=method,day=day,seed=seed,scope=scope,
                       chunk=idx,status="completed",**values))
        rows.append(row)
        with (out/"observations.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    transform=Path(args.transform)
    with np.load(transform,allow_pickle=False) as t:
        model=Transform(*(t[k] for k in ("median","scale","center","whitening")))
    def git(*parts):
        try:
            return subprocess.check_output(["git",*parts],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):
            return None
    manifest={"status":"running","config":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              "commit":git("rev-parse","HEAD"),"git_dirty":bool(git("status","--porcelain")),
              "transform_sha256":hashlib.sha256(transform.read_bytes()).hexdigest(),
              "environment":{"python":sys.version,"platform":platform.platform(),"cpu":platform.processor(),
                             "logical_cpus":psutil.cpu_count(),"ram_bytes":psutil.virtual_memory().total,
                             "numpy":np.__version__,"scipy":scipy.__version__,"pyarrow":pyarrow.__version__},
              "samples":{},"scope":"sampled within-day chunks; not full monthly pipeline",
              "coverage_threshold":TAU,"capacity":CAP,"labels":"partition name only, post-hoc",
              "memory":"sampled process RSS at 20 ms, includes shared input",
              "rates":"fractions, not percentages"}
    def save_manifest():
        (out/"manifest.json").write_text(json.dumps(clean(manifest),indent=2,allow_nan=False),encoding="utf-8")
    save_manifest()

    def audit_graph(g,proposed,day,seed,scope,idx,proposed_timing):
        target=len(np.unique(proposed))
        methods=[("direct_scrac",lambda:proposed),("heavy_edge_matching",lambda:heavy_edge(g,target)),
                 ("random_edge_matching",lambda:heavy_edge(g,target,seed))]
        if args.loukas:
            methods.append(("loukas_variation_edges",lambda:loukas_variation(g,target,seed)))
        for name,fn in methods:
            try:
                labels,timing=measured(fn)
                if name=="direct_scrac":
                    timing=proposed_timing
                stats=topology_stats(g,labels,seed,target)
                record("C",name,day,seed,scope,idx,{**stats,**timing})
            except Exception as exc:
                if name!="loukas_variation_edges":
                    raise
                row=dict(experiment="C",method=name,day=day,seed=seed,scope=scope,chunk=idx,
                         status="failed",error=str(exc),target_groups=target)
                rows.append(row)
                with (out/"observations.jsonl").open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(row)+"\n")

    try:
        for day in args.days:
            # One fixed temporal sample reused by all seeds and algorithms.
            data=[]; digest=hashlib.sha256()
            for raw,source,offset in chunks(Path(args.root),day,batch_size=args.chunk_size,
                    sample_rows=args.sample_rows,temporal_bins=args.temporal_bins,
                    seed=args.sample_seed,feature_only=True,return_metadata=True):
                for p,i in zip(source,offset):
                    digest.update((str(p).replace("\\","/")+":"+str(int(i))+"\n").encode())
                attacks=np.asarray(["/type=attacks/" in ("/"+str(p).replace("\\","/")) for p in source])
                data.append(((model.apply(raw[:,:11]),raw[:,11:22],raw[:,22:25]),attacks))
            if sum(len(f[0]) for f,_ in data)!=args.sample_rows:
                raise ValueError("sample size mismatch: "+day)
            manifest["samples"][day]={"rows":args.sample_rows,"chunks":len(data),"source_id_sha256":digest.hexdigest()}
            save_manifest()
            for seed in args.seeds:
                atoms=[]; rep_sets=[]; maps=[]; local_graphs=[]; parents=[]; atom_base=0
                for idx,(f,attacks) in enumerate(data):
                    print(f"{day} seed={seed} chunk={idx+1}/{len(data)}",flush=True)
                    n=len(f[0]); budget=max(1,int(np.ceil(.10*n))); sd=seed+idx
                    anchor=np.random.default_rng(args.sample_seed+idx).choice(n,min(256,n),replace=False)
                    _,rs,rv=exact_selection(f,anchor)
                    rare=np.zeros(n,dtype=bool)
                    rare[np.argsort(np.where(rv,rs,-np.inf),kind="stable")[:max(1,int(np.ceil(.10*n)))]]=True
                    selectors=[
                        ("proposed",lambda:select_representatives(*f,ratio=.10,seed=sd)),
                        ("random",lambda:np.random.default_rng(sd).choice(n,budget,replace=False)),
                        ("kcenter_farthest_first",lambda:farthest_first(embedding(*f)[0],budget,sd)),
                        ("kmedoids_alternate",lambda:alternate_medoids(embedding(*f)[0],budget,sd,args.medoid_iterations)[0])]
                    if args.cqd:
                        def cqd():
                            raw_graph,_=build_indexed_graph(f[0].copy(),f[1],f[2])
                            structural=np.asarray(raw_graph.sum(axis=1)).ravel()
                            return select_representatives_scored(*f,structural_score=structural,ratio=.10,
                                      seed=sd,anchors=max(1,min(256,budget//4)),structural_weight=.25,
                                      rarity_weight=.35,diversity_weight=.40)
                        selectors.append(("cqd_pilot_weights",cqd))
                    for name,fn in selectors:
                        result,timing=measured(fn)
                        ids=result["indices"] if isinstance(result,dict) else result
                        if len(ids)!=budget:
                            raise ValueError("representative budget mismatch")
                        (mapping,s,valid),ev=measured(lambda:exact_selection(f,ids))
                        record("A",name,day,seed,"chunk",idx,{"representatives":len(ids),**coverage_metrics(s,valid,attacks,rare),
                            "rare_proxy_selected_fraction":float(rare[ids].sum()/rare.sum()),
                            "evaluation_seconds":ev["seconds"],**timing})
                        if name=="proposed":
                            # Use actual production mapping, not common evaluator mapping.
                            f_rep=take(f,ids); raw_map=np.searchsorted(ids,result["assignment"])
                            mass=result["multiplicity"]
                            if int(mass.sum())!=n or not np.array_equal(np.bincount(raw_map,minlength=len(ids)),mass):
                                raise RuntimeError("production mass/mapping mismatch")
                    (g,_),gt=measured(lambda:build_indexed_graph(*f_rep))
                    _,cc=connected_components(g,directed=False)
                    sim=mixed_similarity(*f_rep,*f_rep)
                    (p,stats),pt=measured(lambda:direct_scrac(*f_rep,mass,topology_labels=cc,seed=sd))
                    if stats["capacity_violations"]:
                        raise RuntimeError("production capacity violation")
                    variants=[
                        ("direct_scrac",lambda:p),
                        ("complete_link_threshold",lambda:linkage_partition(mixed_similarity(*f_rep,*f_rep),cc,"complete",threshold=TAU)),
                        ("complete_link_capacity_cut",lambda:linkage_partition(mixed_similarity(*f_rep,*f_rep),cc,"complete",threshold=TAU,cap=CAP)),
                        ("complete_link_matched",lambda:linkage_partition(mixed_similarity(*f_rep,*f_rep),cc,"complete",target_labels=p)),
                        ("average_link_matched",lambda:linkage_partition(mixed_similarity(*f_rep,*f_rep),cc,"average",target_labels=p)),
                        ("kmedoids_matched_unconstrained",lambda:alternate_medoids(embedding(*f_rep)[0],
                                           len(np.unique(p)),sd,args.medoid_iterations)[1]),
                        ("direct_no_size_penalty",lambda:direct_scrac(*f_rep,mass,topology_labels=cc,seed=sd,lambda_size=0)[0]),
                        ("direct_no_capacity",lambda:direct_scrac(*f_rep,mass,topology_labels=cc,seed=sd,enforce_capacity=False)[0]),
                        ("direct_no_cc_guard",lambda:direct_scrac(*f_rep,mass,seed=sd)[0])]
                    for name,fn in variants:
                        labels,timing=measured(fn)
                        if name=="direct_scrac":
                            timing=pt
                        record("B",name,day,seed,"chunk",idx,{**partition_metrics(f_rep,f,mass,raw_map,labels,sim,cc,attacks),**timing,
                               "shared_graph_seconds":gt["seconds"]})
                    audit_graph(g,p,day,seed,"chunk",idx,pt)
                    if args.edge_audit:
                        cr,ct=measured(lambda:candidate_recall(f_rep,sd))
                        record("E","indexed_candidate_recall",day,seed,"chunk",idx,{**cr,**ct})
                        (exact,_),et=measured(lambda:build_graph(*f_rep))
                        e1=triu(exact,k=1).tocsr(); e2=triu(g,k=1).tocsr()
                        overlap=e1.multiply(e2).nnz
                        record("E","indexed_vs_exact_final_edges",day,seed,"chunk",idx,
                               {"exact_edges":e1.nnz,"indexed_edges":e2.nnz,"overlap_edges":overlap,
                                "edge_recall":overlap/e1.nnz if e1.nnz else None,
                                "edge_precision":overlap/e2.nnz if e2.nnz else None,
                                "exact_seconds":et["seconds"],"indexed_seconds":gt["seconds"]})
                    if args.sensitivity:
                        for ratio in (.05,.15,.20):
                            result,timing=measured(lambda:select_representatives(*f,ratio=ratio,seed=sd))
                            ids=result["indices"]
                            _,s,v=exact_selection(f,ids)
                            record("S","selection_budget_"+str(ratio),day,seed,"chunk",idx,
                                   {"representatives":len(ids),**coverage_metrics(s,v,attacks,rare),**timing})
                    atom=descriptors(f_rep,mass,p)
                    atoms.append(atom); rep_sets.append(f_rep); maps.append(raw_map)
                    parents.append(p+atom_base); atom_base+=len(atom[0])
                    local_graphs.append(quotient_graph(g,p))
                # Production-like daily grouping (fixed seed=42 as hierarchy.temporal).
                ax=tuple(np.concatenate(v) for v in zip(*atoms))
                (daily,dstats),dt=measured(lambda:direct_scrac(*ax,anchor_ratio=.10,seed=42))
                desc=descriptors(ax[:3],ax[3],daily)
                rep=tuple(np.concatenate(v) for v in zip(*rep_sets))
                rep_to_day=daily[np.concatenate(parents)]
                refs=actual_reps(rep,rep_to_day,desc[:3])
                graph=block_diag(local_graphs,format="csr")
                audit_graph(graph,daily,day,seed,"sampled_day",None,dt)
                for idx,((f,attacks),parent,raw_map) in enumerate(zip(data,parents,maps)):
                    assigned=daily[parent[raw_map]]
                    local=np.unique(daily[parent])
                    for mode in ("structural","local","candidate12","candidate64","exact","fallback"):
                        (s,target,comparisons),timing=measured(lambda:brr_variant(f,refs,assigned,local,mode))
                        record("D",mode,day,seed,"sampled_day_chunk",idx,
                               {"daily_representatives":len(refs[0]),"local_representatives":len(local),
                                "similarity_evaluations_approx":comparisons,
                                "valid_remaps":int(((target!=assigned)&(s>TAU)).sum()),
                                "uncovered":int((s<=TAU).sum()),**coverage_metrics(s,attacks=attacks),**timing})
        manifest["status"]="completed"
    except BaseException as exc:
        manifest["status"]="failed"
        manifest["error"]=repr(exc)
        raise
    finally:
        save_manifest()
        write_csv(out/"all_observations.csv",rows)
        for exp in ("A","B","C","D","E","S"):
            write_csv(out/(exp+"_observations.csv"),[r for r in rows if r["experiment"]==exp])
        # Descriptive aggregation, not independent samples or inferential tests.
        groups={}
        for row in rows:
            key=(row["experiment"],row["method"],row["scope"])
            groups.setdefault(key,[]).append(row)
        summary=[]
        for (exp,method,scope),group in sorted(groups.items()):
            ok=[r for r in group if r["status"]=="completed"]
            row={"experiment":exp,"method":method,"scope":scope,"n_observations":len(ok),
                 "n_failed":len(group)-len(ok)}
            for key in sorted({k for r in ok for k,v in r.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}-{"seed","chunk"}):
                values=[r[key] for r in ok if isinstance(r.get(key),(int,float))]
                row[key+"_mean"]=float(np.mean(values))
                row[key+"_sd"]=float(np.std(values,ddof=1)) if len(values)>1 else None
            if ok and "covered" in ok[0]:
                row["pooled_coverage"]=sum(r["covered"] for r in ok)/sum(r["rows"] for r in ok)
            summary.append(row)
        write_csv(out/"summary.csv",summary)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("dataset/parquet"))
    p.add_argument("--transform",type=Path,default=Path("artifacts/preprocessing/transform.npz"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--days",nargs="+",default=["2026-06-21"])
    p.add_argument("--sample-rows",type=int,default=50000)
    p.add_argument("--chunk-size",type=int,default=10000)
    p.add_argument("--temporal-bins",type=int,default=5)
    p.add_argument("--sample-seed",type=int,default=42)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--medoid-iterations",type=int,default=5)
    p.add_argument("--cqd",action="store_true")
    p.add_argument("--loukas",action="store_true")
    p.add_argument("--edge-audit",action="store_true")
    p.add_argument("--sensitivity",action="store_true")
    a=p.parse_args()
    if min(a.sample_rows,a.chunk_size,a.temporal_bins,a.medoid_iterations)<1 or a.chunk_size>10000:
        p.error("positive sizes/iterations required; chunk size <=10000")
    if len(set(a.days))!=len(a.days) or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or a.sample_seed<0:
        p.error("unique days and unique nonnegative seeds required")
    if any(d<"2026-06-21" for d in a.days):
        p.error("exclude reconstructed reference days from evaluation")
    run(a)


if __name__=="__main__":
    main()
