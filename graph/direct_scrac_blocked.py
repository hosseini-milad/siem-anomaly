"""Experimental blocked Direct SCRAC; same order, score and hard constraints."""
import numpy as np
from graph.sc_fagc import mixed_similarity, size_penalty, _validate_features
from preprocessing.reduction import select_representatives


def direct_scrac_blocked(x, b, c, mass, *, threshold=.85, capacity=200,
                 lambda_size=.20, acceptance_threshold=.75, anchor_ratio=.05,
                 topology_labels=None, seed=42, priority_indices=None,
                 enforce_capacity=True, similarity_block=32):
    x, b, c, mass = _validate_features(x, b, c, mass)
    n = len(x)
    if similarity_block < 1:
        raise ValueError("similarity_block must be positive")
    if capacity < 1 or not 0 < anchor_ratio <= 1 or not -1 <= threshold <= 1 or lambda_size < 0 or not 0 <= acceptance_threshold <= 1:
        raise ValueError("invalid SCRAC parameters")
    if not isinstance(enforce_capacity, (bool, np.bool_)):
        raise ValueError("enforce_capacity must be boolean")
    topology = None if topology_labels is None else np.asarray(topology_labels)
    if topology is not None and topology.shape != (n,):
        raise ValueError("unaligned topology")
    if priority_indices is None:
        budget = max(1, int(np.ceil(n * anchor_ratio)))
        # Leave room for coverage, rarity and diversity selection, not just random seeds.
        selected = select_representatives(x, b, c, ratio=anchor_ratio, seed=seed,
                                          anchors=max(1, min(256, budget // 4)))
        priority = selected["indices"]
    else:
        priority = np.asarray(priority_indices, dtype=np.int64)
        if (priority.ndim != 1 or len(priority) == 0
                or np.any(priority < 0) or np.any(priority >= n)
                or len(np.unique(priority)) != len(priority)):
            raise ValueError("priority_indices must be unique, valid node indices")
    mask = np.ones(n, dtype=bool)
    mask[priority] = False
    order = np.r_[priority, np.flatnonzero(mask)]
    groups, seeds = [], []
    assignment = np.full(n, -1, dtype=np.int64)
    minimums = []
    # Compute only one bounded query block against all input nodes.
    # No n-by-n similarity matrix or cached cross-group state.
    norms = np.linalg.norm(x, axis=1)
    discrete = np.column_stack((b,c))
    seeds_buf = np.empty(n, dtype=np.int64)
    sizes_buf = np.zeros(n, dtype=np.int64)
    member_buf = np.empty(n, dtype=np.int64)
    tol = 1e-10
    boundary_rechecks = 0

    def scalar_choice(i):
        # Original code path for numerically ambiguous boundary or score ties.
        ids = np.asarray(seeds, dtype=np.int64)
        sims = mixed_similarity(x[i:i+1], b[i:i+1], c[i:i+1],
                                x[ids], b[ids], c[ids]).ravel()
        eligible = sims > threshold
        if topology is not None:
            eligible &= topology[ids] == topology[i]
        best = None
        for gid in np.flatnonzero(eligible):
            members = groups[gid]
            size = len(members)+1
            if enforce_capacity and size>capacity:
                continue
            s = mixed_similarity(x[i:i+1], b[i:i+1], c[i:i+1],
                                 x[members], b[members], c[members]).ravel()
            low = float(s.min())
            if low <= threshold:
                continue
            value = .4*sims[gid]+.3*s.mean()+.3*low-size_penalty(size,capacity,lambda_size)
            if value >= acceptance_threshold and (best is None or value > best[0]):
                best=(float(value),int(gid),low)
        return best

    for pos,i in enumerate(order):
        if pos % similarity_block == 0:
            q = order[pos:pos+similarity_block]
            den = norms[q,None]*norms[None,:]
            sim_block = np.divide(x[q] @ x.T, den,
                                  out=np.zeros_like(den), where=den>0)
            count = np.zeros(sim_block.shape, dtype=np.int32)
            for col in range(discrete.shape[1]):
                count += discrete[q,col,None] == discrete[None,:,col]
            sim_block = np.clip(.6*sim_block+.4*(count/discrete.shape[1]),-1.,1.)
        row = sim_block[pos % similarity_block]
        best = None
        m = len(seeds)
        if m:
            ids = seeds_buf[:m]
            sims = row[ids]
            possible = np.ones(m,dtype=bool)
            if topology is not None:
                possible &= topology[ids] == topology[i]
            if enforce_capacity:
                possible &= sizes_buf[:m] < capacity
            # Near threshold, use original arithmetic and tie behavior.
            ambiguous = np.any(possible & (np.abs(sims-threshold)<=tol))
            gids = np.flatnonzero(possible & (sims>threshold))
            if len(gids) and not ambiguous:
                counts = sizes_buf[gids]
                cuts = np.r_[0,np.cumsum(counts)]
                for j,gid in enumerate(gids):
                    member_buf[cuts[j]:cuts[j+1]]=groups[gid]
                ss = row[member_buf[:cuts[-1]]]
                low = np.minimum.reduceat(ss,cuts[:-1])
                avg = np.add.reduceat(ss,cuts[:-1])/counts
                values = .4*sims[gids]+.3*avg+.3*low-lambda_size*((counts+1)/capacity)**3
                feasible = (low>threshold)&(values>=acceptance_threshold)
                ambiguous = bool(np.any(np.abs(low-threshold)<=tol) or
                                 np.any((low>threshold)&(np.abs(values-acceptance_threshold)<=tol)))
                if feasible.any() and not ambiguous:
                    choices = np.flatnonzero(feasible)
                    k = choices[np.argmax(values[choices])]
                    tied = choices[np.abs(values[choices]-values[k])<=tol]
                    # Equal-score singleton groups of identical features may be
                    # common; reference tie rule is first in group order.
                    ambiguous = len(tied)>1
                    if not ambiguous:
                        best=(float(values[k]),int(gids[k]),float(low[k]))
            if ambiguous:
                boundary_rechecks+=1
                best=scalar_choice(i)
        if best is None:
            gid = len(groups)
            groups.append([int(i)])
            seeds.append(int(i))
            seeds_buf[gid]=i
            sizes_buf[gid]=1
            minimums.append(None)
        else:
            _, gid, low = best
            groups[gid].append(int(i))
            sizes_buf[gid]+=1
            minimums[gid] = low if minimums[gid] is None else min(minimums[gid], low)
        assignment[i] = gid
    sizes = [len(g) for g in groups]
    masses = [float(mass[g].sum()) for g in groups]
    if np.any(assignment < 0) or sum(sizes) != n or not np.isclose(sum(masses), mass.sum()):
        raise RuntimeError("SCRAC conservation failure")
    return assignment, {
        "method": "direct_scrac_blocked", "groups": len(groups),
        "similarity_block": int(similarity_block), "boundary_rechecks": boundary_rechecks,
        "priority_representatives": len(priority), "anchor_indices": seeds,
        "group_sizes": sizes, "group_mass_raw_rows": masses,
        "max_group_size": max(sizes), "singleton_groups": sizes.count(1),
        "capacity_violations": sum(s > capacity for s in sizes),
        "hard_capacity_enforced": bool(enforce_capacity),
        "capacity_reference_for_penalty": int(capacity),
        "minimum_pair_similarity": min((v for v in minimums if v is not None), default=None),
        "group_minimum_pair_similarity": minimums,
        "represented_raw_rows": float(mass.sum()),
        "topology_constraint_enabled": topology is not None,
        "lambda_size": lambda_size, "acceptance_threshold": acceptance_threshold,
        "complete_link_threshold": threshold,
    }
