"""Pilot hybrid label-free representative selection with bounded matrix blocks."""
import numpy as np

def embedding(x,b,c):
    x=x.astype(np.float64)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    valid=norm[:,0]>0
    z=np.divide(x,norm,out=np.zeros_like(x),where=norm>0)
    # Exact discrete matching via one-hot; continuous cosine weight 0.6.
    parts=[np.sqrt(.6)*z]
    d=np.column_stack((b,c))
    for j in range(d.shape[1]):
        _,inv=np.unique(d[:,j],return_inverse=True)
        parts.append(np.sqrt(.4/d.shape[1])*np.eye(inv.max()+1,dtype=np.float32)[inv])
    return np.column_stack(parts).astype(np.float32),valid

def assign(e, ids, block=256):
    nearest=np.empty(len(e),dtype=np.int64)
    scores=np.empty(len(e),dtype=np.float32)
    for start in range(0,len(e),block):
        s=e[start:start+block]@e[ids].T
        j=s.argmax(axis=1)
        nearest[start:start+len(j)]=j
        scores[start:start+len(j)]=s[np.arange(len(j)),j]
    return nearest,scores

def select_representatives(x,b,c,ratio=.1,seed=42,block=256,anchors=256):
    if not 0<ratio<=1 or len(x)==0 or min(block,anchors)<1:
        raise ValueError("invalid selection parameters")
    e,valid=embedding(x,b,c)
    n=len(e); budget=max(1,int(np.ceil(n*ratio)))
    rng=np.random.default_rng(seed)
    centers=rng.choice(n,min(n,anchors,budget),replace=False)
    group,score=assign(e,centers,block)
    sizes=np.bincount(group,minlength=len(centers))
    chosen=np.zeros(n,dtype=bool)
    chosen[centers]=True
    # Coverage via inverse square-root density weighted sampling.
    remaining=budget-len(centers)
    cover=int(.6*remaining); rare=int(.15*remaining)
    def take(order,k):
        ids=order[~chosen[order]][:k]
        chosen[ids]=True
    weights=1/np.sqrt(sizes[group])
    keys=-np.log(np.maximum(rng.random(n),1e-15))/weights
    take(np.argsort(keys),cover)
    take(np.argsort(np.where(valid,score,-np.inf)),rare)
    ids=np.flatnonzero(chosen)
    _,s=assign(e,ids,block)
    take(np.argsort(np.where(valid,s,-np.inf)),budget-len(ids))
    ids=np.flatnonzero(chosen)
    group,s=assign(e,ids,block)
    group[ids]=np.arange(len(ids))
    s[ids]=np.sum(e[ids]*e[ids],axis=1)
    covered=(s>.85)&valid&valid[ids[group]]
    return {"indices":ids,"assignment":ids[group],"similarity":s,"covered":covered,"multiplicity":np.bincount(group,minlength=len(ids))}


def _normalize_score(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("score values must be a non-empty finite vector")
    low = float(values.min())
    high = float(values.max())
    if high - low <= 1e-12:
        return np.full(len(values), 0.5, dtype=np.float64)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def select_representatives_scored(
    x, b, c, structural_score=None, ratio=.05, seed=42, block=256,
    anchors=None, use_structural=True, use_rarity=True, use_diversity=True,
    structural_weight=.35, rarity_weight=.25, diversity_weight=.40,
    threshold=.85,
):
    """Experimental C/Q/D greedy selector for controlled ablation studies.

    C is normalized log weighted-degree centrality from the existing local
    sparse graph. Q is novelty relative to a fixed random anchor set. D is
    novelty relative to the representatives selected so far. The default
    weights are provisional experiment settings, not a paper-validated result.
    The production selector above remains unchanged.
    """
    if not 0 < ratio <= 1 or len(x) == 0 or block < 1:
        raise ValueError("invalid selection parameters")
    if not any((use_structural, use_rarity, use_diversity)):
        raise ValueError("at least one score component must be enabled")
    weights = np.asarray(
        [structural_weight, rarity_weight, diversity_weight], dtype=np.float64
    )
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("score weights must be finite and nonnegative")
    enabled = np.asarray(
        [use_structural, use_rarity, use_diversity], dtype=bool
    )
    weights[~enabled] = 0.0
    if weights.sum() <= 0:
        raise ValueError("enabled score components must have positive total weight")
    weights /= weights.sum()

    e, valid = embedding(x, b, c)
    n = len(e)
    budget = max(1, int(np.ceil(n * ratio)))
    anchor_count = min(
        n, budget, max(1, int(anchors if anchors is not None else budget // 4))
    )
    rng = np.random.default_rng(seed)
    centers = rng.choice(n, anchor_count, replace=False).astype(np.int64)
    _, anchor_similarity = assign(e, centers, block)

    if use_structural:
        if structural_score is None:
            raise ValueError("structural_score is required when structural score is enabled")
        structural_score = np.asarray(structural_score, dtype=np.float64)
        if structural_score.shape != (n,) or not np.isfinite(structural_score).all():
            raise ValueError("structural_score must be a finite vector aligned with x")
        if np.any(structural_score < 0):
            raise ValueError("structural_score must be nonnegative")
        structural = _normalize_score(np.log1p(structural_score))
    else:
        structural = np.zeros(n, dtype=np.float64)

    # Keep a consistent post-hoc rarity proxy even when Q is ablated.
    rarity_proxy = 1.0 - _normalize_score(anchor_similarity)
    rarity_proxy[~valid] = 1.0
    rarity = rarity_proxy if use_rarity else np.zeros(n, dtype=np.float64)

    selected_order = centers.tolist()
    chosen = np.zeros(n, dtype=bool)
    chosen[centers] = True
    max_similarity = anchor_similarity.astype(np.float64, copy=True)

    while len(selected_order) < budget:
        if use_diversity:
            diversity = 1.0 - np.clip((max_similarity + 0.6) / 1.6, 0.0, 1.0)
            diversity[~valid] = 1.0
        else:
            diversity = np.zeros(n, dtype=np.float64)
        score = (
            weights[0] * structural
            + weights[1] * rarity
            + weights[2] * diversity
        )
        score[chosen] = -np.inf
        candidate = int(np.argmax(score))
        if not np.isfinite(score[candidate]):
            break
        chosen[candidate] = True
        selected_order.append(candidate)
        max_similarity = np.maximum(max_similarity, e @ e[candidate])
        max_similarity[candidate] = 1.0

    ids = np.asarray(selected_order, dtype=np.int64)
    group, similarity = assign(e, ids, block)
    group[ids] = np.arange(len(ids), dtype=np.int64)
    similarity[ids] = np.sum(e[ids] * e[ids], axis=1)
    covered = (similarity > threshold) & valid & valid[ids[group]]

    rare_count = max(1, int(np.ceil(.10 * n)))
    rare_ids = np.argsort(-rarity_proxy, kind="stable")[:rare_count]
    rare_proxy_coverage = float(covered[rare_ids].mean())
    rare_proxy_selected_fraction = float(np.isin(rare_ids, ids).mean())

    return {
        "indices": ids,
        "assignment": ids[group],
        "similarity": similarity,
        "covered": covered,
        "multiplicity": np.bincount(group, minlength=len(ids)),
        "selection_strategy": "cqd_greedy",
        "component_weights": {
            "structural": float(weights[0]),
            "rarity": float(weights[1]),
            "diversity": float(weights[2]),
        },
        "rare_proxy_count": int(rare_count),
        "rare_proxy_coverage": rare_proxy_coverage,
        "rare_proxy_selected_fraction": rare_proxy_selected_fraction,
    }
