import unittest
import numpy as np
from preprocessing.reduction import select_representatives
class ReductionTest(unittest.TestCase):
    def test_budget_and_mapping(self):
        x=np.random.default_rng(42).normal(size=(100,11))
        b=np.zeros((100,11));c=np.zeros((100,3))
        r=select_representatives(x,b,c,anchors=4)
        self.assertEqual(len(r["indices"]),10)
        self.assertEqual(r["multiplicity"].sum(),100)
        self.assertTrue(np.isin(r["assignment"],r["indices"]).all())
        self.assertTrue(np.array_equal(r["assignment"][r["indices"]],r["indices"]))


def test_scored_selector_is_deterministic_and_conserves_mapping():
    from preprocessing.reduction import select_representatives_scored

    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 5))
    b = rng.integers(0, 3, size=(80, 2))
    c = rng.integers(0, 2, size=(80, 1))
    structural = np.linspace(0, 10, 80)

    first = select_representatives_scored(
        x, b, c, structural_score=structural, ratio=.2,
        seed=19, anchors=4,
    )
    second = select_representatives_scored(
        x, b, c, structural_score=structural, ratio=.2,
        seed=19, anchors=4,
    )
    np.testing.assert_array_equal(first["indices"], second["indices"])
    np.testing.assert_array_equal(first["assignment"], second["assignment"])
    assert len(first["indices"]) == 16
    assert first["multiplicity"].sum() == 80
    assert first["rare_proxy_count"] == 8
    assert 0.0 <= first["rare_proxy_coverage"] <= 1.0
    assert np.isclose(sum(first["component_weights"].values()), 1.0)


def test_scored_selector_renormalizes_enabled_components():
    from preprocessing.reduction import select_representatives_scored

    rng = np.random.default_rng(9)
    x = rng.normal(size=(40, 4))
    b = c = np.zeros((40, 1), dtype=int)
    structural = np.arange(40, dtype=float)
    result = select_representatives_scored(
        x, b, c, structural_score=structural, ratio=.25,
        anchors=2, use_structural=False, use_rarity=True,
        use_diversity=True,
    )
    assert result["component_weights"]["structural"] == 0.0
    assert np.isclose(
        result["component_weights"]["rarity"]
        + result["component_weights"]["diversity"], 1.0
    )
