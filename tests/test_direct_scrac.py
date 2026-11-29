import numpy as np
from graph.direct_scrac import direct_scrac
from graph.sc_fagc import mixed_similarity

def test_direct_scrac_conserves_and_respects_complete_link():
    x = np.array([[1.,0.],[.8,.6],[.28,.96],[-1.,0.]])
    b = c = np.zeros((4,1), dtype=int)
    mass = np.array([2,3,5,7])
    labels, stats = direct_scrac(x,b,c,mass,capacity=2,lambda_size=0.)
    assert stats["represented_raw_rows"] == 17
    assert stats["capacity_violations"] == 0
    assert stats["groups"] == 3
    for gid in np.unique(labels):
        ids = np.flatnonzero(labels == gid)
        if len(ids)>1:
            assert mixed_similarity(x[ids],b[ids],c[ids],x[ids],b[ids],c[ids]).min() > .85

def test_direct_scrac_topology_and_capacity():
    x = np.ones((6,2))
    b = c = np.zeros((6,1), dtype=int)
    topology = np.array([0,0,0,1,1,1])
    labels, stats = direct_scrac(x,b,c,np.ones(6),capacity=2,topology_labels=topology)
    assert stats["max_group_size"] <= 2
    assert stats["groups"] == 4
    for gid in np.unique(labels):
        assert len(np.unique(topology[labels == gid])) == 1


def test_cubic_penalty_rejects_otherwise_eligible_pair():
    x = np.array([[1.,0.],[.8,.6]])
    b = c = np.zeros((2,1), dtype=int)
    mass = np.ones(2)
    _, unpenalized = direct_scrac(x,b,c,mass,capacity=2,lambda_size=0.)
    _, penalized = direct_scrac(x,b,c,mass,capacity=2,lambda_size=.20)
    assert unpenalized["groups"] == 1
    assert penalized["groups"] == 2


def test_hard_capacity_can_be_disabled_without_disabling_soft_penalty():
    x = np.ones((6, 2), dtype=float)
    b = c = np.zeros((6, 1), dtype=int)
    mass = np.ones(6, dtype=int)
    topology = np.zeros(6, dtype=int)
    hard_labels, hard = direct_scrac(
        x, b, c, mass, capacity=2, lambda_size=0.0,
        acceptance_threshold=0.0, topology_labels=topology,
        priority_indices=np.array([0]), enforce_capacity=True,
    )
    soft_labels, soft = direct_scrac(
        x, b, c, mass, capacity=2, lambda_size=0.0,
        acceptance_threshold=0.0, topology_labels=topology,
        priority_indices=np.array([0]), enforce_capacity=False,
    )
    assert hard["hard_capacity_enforced"] is True
    assert hard["max_group_size"] <= 2
    assert hard["capacity_violations"] == 0
    assert soft["hard_capacity_enforced"] is False
    assert soft["max_group_size"] == 6
    assert soft["capacity_violations"] == 1
    assert len(np.unique(hard_labels)) > len(np.unique(soft_labels))
    assert sum(soft["group_mass_raw_rows"]) == 6


def test_no_hard_capacity_still_applies_cubic_size_penalty():
    x = np.ones((220, 2), dtype=float)
    b = c = np.zeros((220, 1), dtype=int)
    mass = np.ones(220, dtype=int)
    topology = np.zeros(220, dtype=int)

    hard_labels, hard = direct_scrac(
        x, b, c, mass, capacity=200, lambda_size=.20,
        acceptance_threshold=.75, topology_labels=topology,
        priority_indices=np.array([0]), enforce_capacity=True,
    )
    soft_labels, soft = direct_scrac(
        x, b, c, mass, capacity=200, lambda_size=.20,
        acceptance_threshold=.75, topology_labels=topology,
        priority_indices=np.array([0]), enforce_capacity=False,
    )

    assert hard["max_group_size"] == 200
    assert soft["max_group_size"] > 200
    assert soft["max_group_size"] < 217
    assert soft["capacity_violations"] >= 1
    assert soft["capacity_reference_for_penalty"] == 200
    assert sum(soft["group_mass_raw_rows"]) == 220
