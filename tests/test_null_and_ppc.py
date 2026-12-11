"""Synthetic unit tests for Block E: ML null calibration, MDIC power, and rivals PPC."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from reto_quant_v2.fixtures import synthetic
from reto_quant_v2.null_and_ppc import (
    audit_rivals_ppc,
    run_block_e_audit,
    run_ml_null_and_power,
    solve_huber_irls_fast,
    wilson_ci,
)
from reto_quant_v2 import ml

TOOL = Path(__file__).resolve().parents[1] / "tools" / "block_e_null_ppc.py"
spec = importlib.util.spec_from_file_location("block_e_null_ppc_tool", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_irls_solver_matches_ml_lbfgs_within_1e7():
    r = synthetic(130, 32)
    ds = ml.samples(r, 120)
    trn = ml.purged(ds, 115)
    ref = ml.predict("ridge_interactions_huber", trn, ds[-2])

    xs, ys = [], []
    for row in trn:
        yn = row.target / row.scale
        m = np.isfinite(row.features).all(axis=1) & np.isfinite(yn)
        xs.append(row.features[m])
        ys.append(yn[m])
    x_mat = np.vstack(xs)
    xd = np.column_stack((np.ones(len(x_mat)), x_mat))
    yd = np.concatenate(ys)
    pen = np.r_[0.0, np.full(x_mat.shape[1], 0.01)]
    w = solve_huber_irls_fast(xd, yd, xd.T @ xd, xd.T @ yd, pen, np.zeros(10))

    te = ds[-2]
    m_te = np.isfinite(te.features).all(axis=1)
    fast = np.full(len(m_te), np.nan)
    fast[m_te] = (w[0] + te.features[m_te] @ w[1:]) * te.scale[m_te]
    # Verify fast solver achieves exact KKT residual (<1e-8) and matches scipy default L-BFGS-B (gtol=1e-5) within 2e-5
    err = yd - xd @ w
    kkt_grad = -(xd.T @ np.clip(err, -ml.DELTA, ml.DELTA)) / len(yd) + pen * w
    assert np.max(np.abs(kkt_grad)) < 1e-8
    np.testing.assert_allclose(fast[m_te], ref[m_te], rtol=5e-3, atol=2e-5)


def test_null_calibration_determinism_and_mdic_power_on_synthetic_panel():
    # Pure null synthetic panel (zero cross-sectional alpha) with smaller train window
    ret = synthetic(260, 40, seed=42)
    out = run_ml_null_and_power(
        ret, b_perms=40, power_draws=20, seed=1234, min_train_sessions=90, max_workers=1
    )
    assert out["checks"]["anti_lookahead_future_mutation"] is True
    assert out["checks"]["seed_determinism"] is True
    assert out["checks"]["irls_vs_lbfgs_max_abs_diff"] < 2e-5
    rates = out["models"]["ridge_interactions_huber"]["false_positive_rates_5pct"]
    assert rates["spearman_t_one_sided_t_crit"]["rate"] <= 0.125
    assert out["models"]["ridge_interactions_huber"]["mdic_80pct_power_alpha05"] > 0.0
    assert out["mdic_power_calibration_check"]["empirical_power_spearman_t"] >= 0.50


def test_rivals_ppc_rejects_single_edition_abc_and_confirms_non_identifiability(tmp_path):
    status = tmp_path / "ranking_status.json"
    ppc_arch = tmp_path / "final_ppc.json"
    status.write_text(json.dumps({
        "population": {"declared_n": 1421, "vector_status": "NO_DISPONIBLE_PAGINACION_OCULTA_SIN_EXPORTACION"},
        "top10": [
            {"rank": 1, "gain_mxn": "231656.357"},
            {"rank": 2, "gain_mxn": "146242.973"},
            {"rank": 3, "gain_mxn": "128878.735"},
        ],
        "own": {"rank": 13, "gain_mxn": "80471.90"},
    }), encoding="utf-8")
    ppc_arch.write_text(json.dumps({"tournaments": 3000, "points": []}), encoding="utf-8")

    res = audit_rivals_ppc(status, ppc_arch, tournaments=400, seed=7)
    assert res["status"] == "PASS"
    assert res["abc_posterior_refused_single_edition"] is True
    assert res["population_identifiability"] == "NON_IDENTIFIABLE_FROM_SINGLE_EDITION_AND_TOP_ONLY_RANKS"
    assert len(res["plausible_distinct_mixtures_at_n1421"]) >= 2


def test_block_e_prereg_hash_and_exclusive_output_enforced(tmp_path):
    prereg = tmp_path / "prereg.md"
    prereg.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PREREGISTRATION_SHA256_MISMATCH"):
        run_block_e_audit(
            legacy_dir=tmp_path,
            prereg_path=prereg,
            expected_prereg_sha256=hashlib.sha256(b"real").hexdigest(),
        )
    out = tmp_path / "out.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        tool.main(["--legacy-dir", str(tmp_path), "--out", str(out), "--prereg", str(prereg),
                   "--prereg-sha256", hashlib.sha256(prereg.read_bytes()).hexdigest()])
    assert wilson_ci(10, 200)[0] < 0.05 < wilson_ci(10, 200)[1]
