"""Tests for the revision of 5 December 2026: Sechidis stability, mRMR-G, box coverage, 5400 mM filter,
decomposition of the coefficients into components."""
import numpy as np
import pytest

from halofs.baselines import mrmr, mrmr_groups
from halofs.data.ehaloph_loader import implausible, load_ehaloph
from halofs.evaluation.heldout import box_coverage
from halofs.evaluation.stability_index import (group_indicators, indicators, nogueira_stability,
                                               sechidis_stability, similarity_matrix)
from halofs.scenarios import assemble_coefficients, coefficient_components, scenario_coefficients


def test_sechidis_matches_stabm_example():
    # example from the stabm::stabilitySechidis documentation: feats = list(1:3, 1:4, 1:5),
    # mat = 0.92^abs(outer(1:10, 1:10, "-")), threshold = 0.9  ->  0.5322911
    Z = indicators([list(range(3)), list(range(4)), list(range(5))], 10)
    mat = 0.92 ** np.abs(np.subtract.outer(np.arange(10), np.arange(10)))
    C = np.where(mat >= 0.9, mat, 0.0)
    assert sechidis_stability(Z, C) == pytest.approx(0.5322911, abs=1e-7)


def test_sechidis_with_identity_is_nogueira():
    rng = np.random.default_rng(0)
    Z = (rng.random((12, 7)) < 0.4).astype(float)
    Z[Z.sum(1) == 0, 0] = 1
    assert sechidis_stability(Z, np.eye(7)) == pytest.approx(nogueira_stability(Z), abs=1e-12)


def test_sechidis_rewards_swaps_of_similar_features():
    # 0 and 1 are similar: when they swap, the correlation-aware index is higher than Nogueira's
    Z = indicators([[0, 2], [1, 2], [0, 2], [1, 2]], 4)
    C = similarity_matrix(np.array([[1, .8, 0, 0], [.8, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]]), 0.5)
    assert sechidis_stability(Z, C) > nogueira_stability(Z)


def test_group_indicators_maps_traits_to_reference_groups():
    Z = group_indicators([[0, 5], [5, 2], [0]], [[0, 5], [2], [3]])
    assert Z.tolist() == [[1, 0, 0], [1, 1, 0], [1, 0, 0]]
    with pytest.raises(ValueError):
        group_indicators([[4]], [[0, 5], [2], [3]])


def test_mrmr_groups_selects_k_distinct_representatives():
    rng = np.random.default_rng(1)
    n = 300
    y = rng.integers(0, 3, n)
    base = rng.normal(size=n) + y
    X = np.column_stack([base + 0.1 * rng.normal(size=n), base + 0.1 * rng.normal(size=n),
                         rng.normal(size=n) + 0.5 * y, rng.normal(size=n)])
    reps = [0, 2, 3]          # 0 and 1 are in one group, representative 0
    for k in (1, 2, 3):
        sel = mrmr_groups(X, y, reps, k, 4)
        assert len(sel) == k and set(sel) <= set(reps)
        assert sel == sorted(reps[j] for j in mrmr(X[:, reps], y, k, 4))
    # plain mRMR may take both similar traits, mRMR-G never does
    assert 1 not in mrmr_groups(X, y, reps, 3, 4)


def test_box_coverage_counts():
    L, U = np.zeros((2, 2)), np.full((2, 2), 0.5)
    sc = np.stack([np.full((2, 2), 0.2), np.array([[0.6, 0.2], [0.2, 0.2]])])
    c = box_coverage(sc, L, U)
    assert c["frac_inside"] == 0.5 and c["frac_above"] == pytest.approx(1 / 8) and c["frac_below"] == 0
    assert c["outside_by_group"] == [0.25, 0.0]


def test_cap_5400_excludes_values_above_saturation_molarity(tmp_path):
    cols = ["Genus", "Species", "Family", "Maximum salinity tolerated/tested", "Synonyms"]
    rows = [["Aa", "bb", "F", '"32 %"', ""],            # 5476 mM > 5400 -> excluded (invented value)
            ["Cc", "dd", "F", '"30 % |200 mM"', ""]]    # 30 % = 5134 mM is kept
    f = tmp_path / "eh.tsv"
    f.write_text("\t".join(cols) + "\n" + "\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    df = load_ehaloph(f, "range").set_index("species")
    assert df.loc["Aa bb", "n_excluded"] == 1 and np.isnan(df.loc["Aa bb", "L"])
    assert df.loc["Cc dd", "n_excluded"] == 0 and df.loc["Cc dd", "U"] == pytest.approx(5133.5, abs=1)


def test_ec_limit_excludes_conductivity_above_saturated_brine(tmp_path):
    """EC > 250 dS/m (above the EC of saturated NaCl solution) is excluded even though 2510 mM < 5400."""
    cols = ["Genus", "Species", "Family", "Maximum salinity tolerated/tested", "Synonyms"]
    rows = [["Aa", "bb", "F", '"251 dS/m"', ""],                # invented values on both sides of the limit
            ["Cc", "dd", "F", '"249 dS/m |0.7 g/kg"', ""]]
    f = tmp_path / "eh.tsv"
    f.write_text("\t".join(cols) + "\n" + "\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    df = load_ehaloph(f, "range").set_index("species")
    assert df.loc["Aa bb", "n_excluded"] == 1 and np.isnan(df.loc["Aa bb", "L"])
    assert df.loc["Cc dd", "n_excluded"] == 0 and df.loc["Cc dd", "U"] == pytest.approx(2490)
    off = load_ehaloph(f, "range", max_plausible_native={}).set_index("species")
    assert off.loc["Aa bb", "n_excluded"] == 0 and off.loc["Aa bb", "U"] == pytest.approx(2510)
    assert implausible(251, "dS/m", 2510) == "> 250 dS/m" and implausible(32, "%", 5476) == "> 5400 mM"
    assert implausible(249, "dS/m", 2490) is None


def test_coefficient_parts_equal_scenario_coefficients():
    rng = np.random.default_rng(3)
    X = np.exp(rng.normal(size=(80, 5)))
    X[rng.random(X.shape) < 0.2] = np.nan
    y = rng.integers(0, 3, 80)
    reps, pi = [0, 2, 4], np.array([0.9, 0.5, 0.1])
    for imp in ("median", "knn"):
        A1 = scenario_coefficients(X, y, reps, pi, imp, 4, 7)
        A2 = assemble_coefficients(*coefficient_components(X, y, imp, 4, 7), reps, pi)
        assert np.array_equal(A1, A2)


def test_stability_report_skips_k_seen_in_one_fold():
    """k = m_tr can occur in a single outer training part (mM_only: k = 5 once); no index is defined there."""
    import importlib.util
    import sys
    from pathlib import Path

    import pandas as pd

    path = Path(__file__).resolve().parents[1] / "scripts" / "06_experiments.py"
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))         # 06 imports scripts/_common.py
    spec = importlib.util.spec_from_file_location("exp06", path)
    exp06 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp06)
    sel = pd.DataFrame({"k": [2, 2, 2, 3], "method": ["minimax"] * 4,
                        "features": [[0, 2], [0, 3], [0, 2], [0, 2, 3]]})
    out, extra = exp06.stability_report(sel, 6, [0, 2, 3, 4, 5], np.eye(6), [[0, 5], [2], [3], [4]])
    assert out[3]["minimax"]["n_sets"] == 1 and out[3]["minimax"]["nogueira_d5"] is None
    assert out[2]["minimax"]["n_sets"] == 3 and out[2]["minimax"]["nogueira_d5"] is not None
    assert extra == []
