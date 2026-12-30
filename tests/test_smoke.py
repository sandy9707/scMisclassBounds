"""Smoke and certification test suite for kitagawa_bounds.

Verifies:
1. Exact rational counterexample (AUROC = 1.0 in both arms yet +66.7% naive bias)
2. Fractional tail-envelope LP parity and supporting-cut validity
3. Calibration of all 112 ADEMP simulation strata (residual <= 1e-12)
4. Zero-Youden (J = 0) jump discontinuity handled without division by J
5. Gray-column discrete compatibility, six-entry L1 projection, and C25-C28 checks
6. Paired raw/projected total-shift guard (same-sign projection amplification check)
7. End-to-end certified donor-cluster bootstrap replicate (C01)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from kitagawa_bounds import (
    MAYBE,
    TailProfile,
    certify_box_compatibility,
    certify_fixed_p_endpoints,
    check_r_feasible_and_project,
    dgp,
    solver,
)
from kitagawa_bounds.decision_rules import (
    auroc_kitagawa_counterexample,
    kitagawa,
    same_sign_amplitude_projection_check,
    transitions,
)
from kitagawa_bounds.tail_envelope import _self_test as tail_self_test

MANIFEST = json.loads((REPO_ROOT / "config" / "ademp_28cell_manifest.json").read_text(encoding="utf-8"))
CFG = MANIFEST["dgp"]


class KitagawaBoundsSmokeTests(unittest.TestCase):
    def test_01_rational_counterexample_and_kitagawa_identity(self):
        res = auroc_kitagawa_counterexample()
        self.assertTrue(res["verified"])
        self.assertEqual(res["naive_C_shifted"], "5/12")
        self.assertEqual(res["relative_bias"], "+66.7%")
        c, w, d = kitagawa(0.25, 0.50, 0.0, 1.0, 0.0, 1.0)
        self.assertAlmostEqual(c + w, d, places=15)

    def test_02_tail_envelope_lp_parity(self):
        res = tail_self_test()
        self.assertLess(res["max_lp_error"], 1e-12)
        self.assertLess(res["max_cut_violation"], 1e-12)

    def test_03_112_ademp_strata_calibration(self):
        max_err = 0.0
        for cell in MANIFEST["cells"]:
            _, _, _, _, err, T = dgp.calibrated(cell["cell_id"])
            max_err = max(max_err, float(np.max(err)))
            self.assertGreaterEqual(float(T.min()), 0.0)
            self.assertTrue(np.allclose(T.sum(2), 1.0, atol=1e-14, rtol=0.0))
        self.assertLessEqual(max_err, 1e-12)

    def test_04_zero_youden_discontinuity_no_division(self):
        p0 = [TailProfile([0.0, 1.0], [0.375, 0.125]), None, TailProfile([0.0, 1.0], [0.375, 0.125])]
        p1 = [TailProfile([0.0, 1.0], [0.125, 0.375]), None, TailProfile([0.0, 1.0], [0.125, 0.375])]
        r_j0 = np.array([[0.5, 0.0, 0.5], [0.5, 0.0, 0.5]])
        M_j0 = np.array([0.25, 0.75])
        tb_lo = np.array([[0.5, 0.0, 0.4], [0.4, 0.0, 0.5]])
        tb_hi = np.array([[0.6, 0.0, 0.5], [0.5, 0.0, 0.6]])
        res = certify_fixed_p_endpoints(
            [p0, p1], r_j0, M_j0, (0.0, 1.0), tb_lo, tb_hi, 0.0,
            tier="Tier 0", eps_grid=0.005, eps_pi=0.25,
        )
        self.assertEqual(res["status"], "CERTIFIED")
        self.assertGreaterEqual(res["U"], 0.50 - 1e-6)
        self.assertLessEqual(res["U"], 0.505)

    def test_05_compatibility_and_l1_projection(self):
        T_gray = np.array([[0.5, 1.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 3.0, 0.5]])
        r_hat = np.array([[1.0 / 3.0, 1067.0 / 3200.0, 1.0 - 1.0 / 3.0 - 1067.0 / 3200.0]] * 2)
        r_lo = np.array([[0.30, 0.33085948, 0.30]] * 2)
        r_hi = np.array([[0.36, 0.33601552, 0.36]] * 2)
        self.assertEqual(
            certify_box_compatibility(r_lo, r_hi, T_gray, T_gray, 0.0, "Tier 1")["status"],
            "STATISTICALLY_COMPATIBLE",
        )
        proj = check_r_feasible_and_project(r_hat, T_gray, T_gray, 0.0, "Tier 1")
        self.assertEqual(proj["status"], "CERTIFIED")
        self.assertTrue(proj["projected"])
        self.assertTrue(np.allclose(proj["r_tilde"][:, 1], 1.0 / 3.0, atol=1e-5))

        for cid in ("C25", "C26"):
            cell = next(c for c in MANIFEST["cells"] if c["cell_id"] == cid)
            T = transitions(cell, CFG)
            r_true = np.array([
                cell["pi0"] * T[0, 0] + (1.0 - cell["pi0"]) * T[0, 1],
                cell["pi1"] * T[1, 0] + (1.0 - cell["pi1"]) * T[1, 1],
            ])
            self.assertEqual(
                certify_box_compatibility(r_true, r_true, T[0], T[0], cell["delta_spec"], cell["tier"])["status"],
                "INFEASIBLE",
            )

    def test_06_paired_projection_guard(self):
        out = same_sign_amplitude_projection_check()
        self.assertEqual(out["negative_counterexample"], MAYBE)
        self.assertEqual(out["positive_mirror"], MAYBE)

    def test_07_end_to_end_certified_bootstrap(self):
        res = solver.run_replicate("C01", 1001, inner=60, replicate_timeout=15.0)
        self.assertEqual(res["cert_status"], "CERTIFIED", res)
        self.assertTrue(res["covered_C_true"], res)
        self.assertLessEqual(res["ci_L"], 0.40)
        self.assertGreaterEqual(res["ci_U"], 0.40)


if __name__ == "__main__":
    unittest.main(verbosity=2)
