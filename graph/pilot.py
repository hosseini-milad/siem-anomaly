"""Pilot over chronological logical-day chunks; local artifacts only."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.sparse import save_npz
from config.settings import BATCH_SIZE,RANDOM_SEED
from data.reader import canonicalize
from datetime import date
import pyarrow.parquet as pq
import pyarrow.compute as pc
from preprocessing.features import extract_features, CONTINUOUS, BINARY
from preprocessing.transform import Transform
from preprocessing.reduction import select_representatives
from graph.sparse import build_graph,build_indexed_graph

def chunks(root,day_filter,batch_size=BATCH_SIZE,sample_rows=50000,temporal_bins=5,seed=RANDOM_SEED,
           feature_only=False,return_metadata=True):
    """Sort a logical day into chunks; optionally omit labels and source metadata.

    feature_only=True requests only raw feature columns plus flow_start from
    Parquet, so label columns are not loaded. return_metadata=False yields only
    feature matrices rather than source paths and row offsets.
    """
    day=date.fromisoformat(day_filter)
    paths=sorted((root/f"date={day_filter}").glob("type=*/*.parquet"))
    data=[];times=[]
    if return_metadata:
        files=[];offsets=[];names=[]
    columns=(list(CONTINUOUS)+list(BINARY)+["src_port","dst_port","tos","flow_start"]
             if feature_only else None)
    for path in paths:
        if path.parent.name not in ("type=normal","type=attacks"):continue
        fid=len(names) if return_metadata else None
        if return_metadata:
            names.append(str(path.relative_to(root)))
        offset=0
        with pq.ParquetFile(path) as pf:
            for raw in pf.iter_batches(batch_size=batch_size,columns=columns):
                batch=canonicalize(raw,day,path.name)
                x,b,c=extract_features(batch)
                data.append(np.column_stack((x,b,c)))
                t=batch.column(batch.schema.get_field_index("flow_start"))
                times.append(pc.fill_null(pc.cast(t,"int64"),np.iinfo(np.int64).max).to_numpy(zero_copy_only=False))
                if return_metadata:
                    files.append(np.full(len(x),fid,dtype=np.int32))
                    offsets.append(np.arange(offset,offset+len(x),dtype=np.int64))
                offset+=len(x)
    if not data:return
    data=np.concatenate(data)
    times=np.concatenate(times)
    if return_metadata:
        files=np.concatenate(files)
        offsets=np.concatenate(offsets)
    order=np.argsort(times,kind="stable")
    if sample_rows is not None:
        chosen=temporal_sample_indices(times[order],sample_rows,temporal_bins,seed)
        order=order[chosen]
    if return_metadata:
        names=np.asarray(names)
    for start in range(0,len(order),batch_size):
        ids=order[start:start+batch_size]
        if return_metadata:
            yield data[ids],names[files[ids]],offsets[ids]
        else:
            yield data[ids]

def temporal_sample_indices(times,sample_rows,temporal_bins,seed):
    """Label-blind proportional temporal-stratified sample without replacement."""
    times=np.asarray(times,dtype=np.int64)
    if sample_rows<1 or temporal_bins<1:
        raise ValueError("sample_rows and temporal_bins must be positive")
    if times.size<sample_rows:
        raise ValueError(f"only {times.size} rows available; {sample_rows} requested")
    lower=int(times.min()); upper=int(times.max())
    if upper<=lower:
        raise ValueError("cannot temporally stratify records with a single timestamp")
    edges=np.linspace(lower,upper+1,temporal_bins+1,dtype=np.int64)
    bin_ids=np.searchsorted(edges[1:-1],times,side="right")
    counts=np.bincount(bin_ids,minlength=temporal_bins).astype(np.int64)
    if np.any(counts==0):
        raise ValueError("empty temporal bin; reduce temporal_bins or inspect timestamps")
    exact=sample_rows*counts.astype(np.float64)/float(times.size)
    quotas=np.floor(exact).astype(np.int64)
    remainder=sample_rows-int(quotas.sum())
    order=np.argsort(-(exact-quotas),kind="stable")
    for j in order[:remainder]:
        quotas[j]+=1
    if np.any(quotas>counts):
        raise RuntimeError("temporal sample quota exceeds available rows")
    rng=np.random.default_rng(seed)
    selected=[]
    for bin_id in range(temporal_bins):
        positions=np.flatnonzero(bin_ids==bin_id)
        if quotas[bin_id]:
            selected.append(rng.choice(positions,size=int(quotas[bin_id]),replace=False))
    return np.sort(np.concatenate(selected))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("dataset/parquet"))
    p.add_argument("--day",default="2026-06-21")
    p.add_argument("--sample-rows",type=int,default=50000)
    p.add_argument("--temporal-bins",type=int,default=5)
    p.add_argument("--seed",type=int,default=RANDOM_SEED)
    p.add_argument("--transform",type=Path,default=Path("artifacts/preprocessing/transform.npz"))
    p.add_argument("--output",type=Path,default=Path("artifacts/graph/pilot"))
    p.add_argument("--backend",choices=("exact","indexed"),default="exact")
    p.add_argument("--full-day",action="store_true")
    a=p.parse_args()
    if a.sample_rows<1 or a.temporal_bins<1:p.error("--sample-rows and --temporal-bins must be positive")
    if a.full_day and a.backend!="indexed":p.error("full-day requires indexed backend")
    a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.transform,allow_pickle=False) as f:model=Transform(*(f[k] for k in ("median","scale","center","whitening")))
    xs=[];bs=[];cs=[];chunk_ids=[];total=0;covered=0;start=time.perf_counter()
    for i,(data,source,offset) in enumerate(chunks(a.root,a.day,batch_size=BATCH_SIZE,sample_rows=None if a.full_day else a.sample_rows,temporal_bins=a.temporal_bins,seed=a.seed)):
        x=model.apply(data[:,:11]);b=data[:,11:22];c=data[:,22:25]
        r=select_representatives(x,b,c,seed=RANDOM_SEED+i)
        ids=r["indices"];base=sum(map(len,xs))
        mapping=base+np.searchsorted(ids,r["assignment"])
        np.savez_compressed(a.output/f"mapping_{i:03d}.npz",source=source,offset=offset,node=mapping,similarity=r["similarity"],covered=r["covered"],representative_rows=ids,multiplicity=r["multiplicity"])
        xs.append(x[ids]);bs.append(b[ids]);cs.append(c[ids]);chunk_ids.append(np.full(len(ids),i))
        total+=len(x);covered+=int(r["covered"].sum())
    if not total:raise ValueError("No records for selected day")
    x,b,c,chunk_id=map(np.concatenate,(xs,bs,cs,chunk_ids))
    prep=time.perf_counter()-start;t=time.perf_counter()
    g,candidates=(build_graph if a.backend=="exact" else build_indexed_graph)(x,b,c)
    graph_seconds=time.perf_counter()-t
    degree=np.diff(g.indptr);row,col=g.nonzero()
    save_npz(a.output/"adjacency.npz",g)
    np.savez_compressed(a.output/"nodes.npz",x=x,b=b,c=c,chunk_id=chunk_id)
    report={"day":a.day,"rows":total,"chunks":len(xs),"nodes":len(x),"edges":g.nnz//2,"union_candidates":candidates,"cross_chunk_edges":int(np.count_nonzero(chunk_id[row]!=chunk_id[col])//2),"isolates":int(np.count_nonzero(degree==0)),"max_degree":int(degree.max()),"mean_degree":float(degree.mean()),"min_edge_similarity":float(g.data.min()) if g.nnz else None,"coverage":covered/total,"prepare_seconds":prep,"graph_seconds":graph_seconds,"csr_bytes":g.data.nbytes+g.indices.nbytes+g.indptr.nbytes,"limitations":"Chronological logical day; one-day feature arrays in RAM; indexed candidate recall, peak RAM and downstream validation pending."}
    report["backend"]=a.backend
    report["full_day"]=a.full_day
    report["allocation_policy"]="coverage_first_then_weight_first"
    report["sampling"]={"method":"proportional uniform random sampling without replacement within equal-duration temporal bins","sample_rows":None if a.full_day else a.sample_rows,"temporal_bins":None if a.full_day else a.temporal_bins,"seed":a.seed,"label_blind":True,"allocation":"proportional to unlabeled row counts per temporal bin using largest remainder","label_ratio_target":"natural population ratio; never enforced using labels"}
    report["isolate_fraction"]=float((degree==0).mean())
    (a.output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
