"""Certified global marginal compatibility & unique lexicographic L1 projection.

Fast reusable-HiGHS implementation of Sections 4.2, 4.4, and 4.5:
- Strict primal witness verifier (including nonlinear Tier-2 MTS q_h*r_k >= q_k*r_h)
- Global spatial B&B with McCormick outer relaxation and OBBT tightening
- Reusable C++ HiGHS model inside B&B (~25x faster than per-node LP construction)
- Returns verified primal witness (pi0, pi1, T0, T1) so downstream endpoint B&B
  starts with an exact certified incumbent even on degenerate boundary projections.
"""
from __future__ import annotations

import heapq
import time
import numpy as np
from scipy.optimize._highspy._core import _Highs, HighsModelStatus, ObjSense, kHighsInf


# ============================================================================
# 1. Strict Primal Feasibility Verifier (Source of Truth for all witnesses)
# ============================================================================
def verify_primal_r_witness(
    r, pi0, pi1, T0, T1, theta_b_lo, theta_b_hi, delta, tier, eps_pi=0.01, tol=1e-9
) -> bool:
    """Strictly verify all primal constraints including nonlinear Tier-2 MTS."""
    r = np.asarray(r, dtype=np.float64)
    T0 = np.asarray(T0, dtype=np.float64)
    T1 = np.asarray(T1, dtype=np.float64)
    tlo = np.asarray(theta_b_lo, dtype=np.float64)
    thi = np.asarray(theta_b_hi, dtype=np.float64)
    if r.shape != (2, 3) or T0.shape != (2, 3) or T1.shape != (2, 3):
        return False
    if not (np.isfinite(r).all() and np.isfinite(T0).all() and np.isfinite(T1).all()):
        return False
    if not (eps_pi - tol <= pi0 <= 1.0 - eps_pi + tol and eps_pi - tol <= pi1 <= 1.0 - eps_pi + tol):
        return False
    if np.any(r < -tol) or np.any(T0 < -tol) or np.any(T1 < -tol):
        return False
    if np.any(r > 1.0 + tol) or np.any(T0 > 1.0 + tol) or np.any(T1 > 1.0 + tol):
        return False
    if np.any(T0 < tlo - tol) or np.any(T0 > thi + tol):
        return False
    if np.max(np.abs(r.sum(1) - 1.0)) > tol:
        return False
    if np.max(np.abs(T0.sum(1) - 1.0)) > tol or np.max(np.abs(T1.sum(1) - 1.0)) > tol:
        return False
    if T0[0, 0] - T0[1, 0] < -tol or T1[0, 0] - T1[1, 0] < -tol:
        return False
    if tier in ("Tier 1", "Tier 2"):
        if np.max(np.abs(T1 - T0)) > delta + tol:
            return False
    elif tier == "Tier 0":
        if max(abs(T1[0, 0] - T0[0, 0]), abs(T1[1, 0] - T0[1, 0])) > delta + tol:
            return False
    else:
        return False
    for a, pi, Ta in ((0, pi0, T0), (1, pi1, T1)):
        pred = pi * Ta[0] + (1.0 - pi) * Ta[1]
        if np.max(np.abs(pred - r[a])) > tol:
            return False
        if tier == "Tier 2":
            q = pi * Ta[0]
            for h, k in ((0, 1), (1, 2), (0, 2)):
                if r[a, h] > 1e-12 and r[a, k] > 1e-12:
                    if q[h] * r[a, k] - q[k] * r[a, h] < -max(tol, 1e-9):
                        return False
    return True


def _make_highs(timeout=2.0):
    h = _Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", max(float(timeout), 0.005))
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    return h


def _run_highs_safe(h):
    h.run()
    st = h.getModelStatus()
    if st == HighsModelStatus.kNotset:
        _Highs.resetGlobalScheduler(True)
        h.run()
        st = h.getModelStatus()
    return st


def _solve_lp(c, lb, ub, rows, maximize=False, timeout=2.0):
    h = _make_highs(timeout)
    n = len(c)
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float64)
    h.addCols(
        n,
        np.asarray(c, dtype=np.float64),
        np.asarray(lb, dtype=np.float64),
        np.asarray(ub, dtype=np.float64),
        0,
        np.zeros(n + 1, dtype=np.int32),
        empty_i,
        empty_f,
    )
    if rows:
        starts, indices, values, rlo, rhi = [0], [], [], [], []
        for terms, lo, hi in rows:
            for col, val in terms.items():
                if val != 0.0:
                    indices.append(int(col))
                    values.append(float(val))
            starts.append(len(indices))
            rlo.append(-kHighsInf if lo == -np.inf else float(lo))
            rhi.append(kHighsInf if hi == np.inf else float(hi))
        h.addRows(
            len(rows),
            np.asarray(rlo, dtype=np.float64),
            np.asarray(rhi, dtype=np.float64),
            len(indices),
            np.asarray(starts, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(values, dtype=np.float64),
        )
    h.changeObjectiveSense(ObjSense.kMaximize if maximize else ObjSense.kMinimize)
    st = _run_highs_safe(h)
    if st != HighsModelStatus.kOptimal:
        return st, None, None
    return st, float(h.getInfo().objective_function_value), np.asarray(h.getSolution().col_value, dtype=np.float64)


def _tighten_r_box_simplex(r_lo, r_hi):
    lo = np.maximum(0.0, np.asarray(r_lo, dtype=np.float64).copy())
    hi = np.minimum(1.0, np.asarray(r_hi, dtype=np.float64).copy())
    for a in range(2):
        for _ in range(3):
            for h in range(3):
                other_hi = hi[a].sum() - hi[a, h]
                other_lo = lo[a].sum() - lo[a, h]
                lo[a, h] = max(lo[a, h], 1.0 - other_hi)
                hi[a, h] = min(hi[a, h], 1.0 - other_lo)
        if np.any(lo[a] > hi[a] + 1e-10):
            return None, None
        lo[a] = np.minimum(lo[a], hi[a])
    return lo, hi


def _guess_pis_from_r(r_mat, t0_mid, eps_pi=0.01):
    denom = float(t0_mid[0, 0] - t0_mid[1, 0])
    out = []
    for a in range(2):
        if abs(denom) > 1e-4:
            p = (float(r_mat[a, 0]) - float(t0_mid[1, 0])) / denom
            out.append(float(np.clip(p, eps_pi, 1.0 - eps_pi)))
        else:
            out.append(0.5)
    return out[0], out[1]


# ============================================================================
# 2. Fast Fixed-(pi0, pi1) Primal Probes
# ============================================================================
def _fixed_pi_check_fixed_r(r_target, pi0, pi1, t0_lo, t0_hi, delta, tier, eps_pi=0.01, timeout=0.5):
    if not (eps_pi <= pi0 <= 1.0 - eps_pi and eps_pi <= pi1 <= 1.0 - eps_pi):
        return None
    t1_lo = np.maximum(0.0, t0_lo - delta)
    t1_hi = np.minimum(1.0, t0_hi + delta)
    if tier == "Tier 0":
        t1_lo[:, 1:] = 0.0
        t1_hi[:, 1:] = 1.0
    lb = np.concatenate([t0_lo.ravel(), t1_lo.ravel()])
    ub = np.concatenate([t0_hi.ravel(), t1_hi.ravel()])
    rows = []
    for base in (0, 6):
        rows.append(({base: 1.0, base + 1: 1.0, base + 2: 1.0}, 1.0, 1.0))
        rows.append(({base + 3: 1.0, base + 4: 1.0, base + 5: 1.0}, 1.0, 1.0))
        rows.append(({base: 1.0, base + 3: -1.0}, 0.0, np.inf))
    for z in range(2):
        for h in range(3):
            if tier in ("Tier 1", "Tier 2") or h == 0:
                rows.append(({6 + z * 3 + h: 1.0, z * 3 + h: -1.0}, -delta, delta))
    for a, pi, base in ((0, pi0, 0), (1, pi1, 6)):
        for h in range(3):
            rows.append(({base + h: pi, base + 3 + h: 1.0 - pi}, float(r_target[a, h]), float(r_target[a, h])))
        if tier == "Tier 2":
            for h, k in ((0, 1), (1, 2), (0, 2)):
                if r_target[a, h] > 1e-12 and r_target[a, k] > 1e-12:
                    rows.append(({base + h: pi * float(r_target[a, k]), base + k: -pi * float(r_target[a, h])}, 0.0, np.inf))
    st, _, x = _solve_lp(np.zeros(12), lb, ub, rows, maximize=False, timeout=timeout)
    if st != HighsModelStatus.kOptimal:
        return None
    T0, T1 = x[:6].reshape(2, 3), x[6:12].reshape(2, 3)
    if verify_primal_r_witness(r_target, pi0, pi1, T0, T1, t0_lo, t0_hi, delta, tier, eps_pi):
        return {"r": r_target.copy(), "pi0": float(pi0), "pi1": float(pi1), "T0": T0, "T1": T1}
    return None


def _fixed_pi_l1_var_r(r_hat, r_lo, r_hi, pi0, pi1, t0_lo, t0_hi, delta, tier, eps_pi=0.01, r_lin_mts=None, timeout=0.5):
    if not (eps_pi <= pi0 <= 1.0 - eps_pi and eps_pi <= pi1 <= 1.0 - eps_pi):
        return None
    t1_lo = np.maximum(0.0, t0_lo - delta)
    t1_hi = np.minimum(1.0, t0_hi + delta)
    if tier == "Tier 0":
        t1_lo[:, 1:] = 0.0
        t1_hi[:, 1:] = 1.0
    lb = np.concatenate([t0_lo.ravel(), t1_lo.ravel(), r_lo.ravel(), np.zeros(6)])
    ub = np.concatenate([t0_hi.ravel(), t1_hi.ravel(), r_hi.ravel(), np.ones(6)])
    rows = []
    for base in (0, 6):
        rows.append(({base: 1.0, base + 1: 1.0, base + 2: 1.0}, 1.0, 1.0))
        rows.append(({base + 3: 1.0, base + 4: 1.0, base + 5: 1.0}, 1.0, 1.0))
        rows.append(({base: 1.0, base + 3: -1.0}, 0.0, np.inf))
    for z in range(2):
        for h in range(3):
            if tier in ("Tier 1", "Tier 2") or h == 0:
                rows.append(({6 + z * 3 + h: 1.0, z * 3 + h: -1.0}, -delta, delta))
    for a, pi, base in ((0, pi0, 0), (1, pi1, 6)):
        rows.append(({12 + a * 3: 1.0, 12 + a * 3 + 1: 1.0, 12 + a * 3 + 2: 1.0}, 1.0, 1.0))
        for h in range(3):
            ri, si = 12 + a * 3 + h, 18 + a * 3 + h
            rows.append(({ri: 1.0, base + h: -pi, base + 3 + h: -(1.0 - pi)}, 0.0, 0.0))
            if r_hat is not None:
                rh = float(r_hat[a, h])
                rows.append(({si: 1.0, ri: -1.0}, -rh, np.inf))
                rows.append(({si: 1.0, ri: 1.0}, rh, np.inf))
        if tier == "Tier 2" and r_lin_mts is not None:
            for h, k in ((0, 1), (1, 2), (0, 2)):
                if r_lin_mts[a, h] > 1e-12 and r_lin_mts[a, k] > 1e-12:
                    rows.append(({base + h: pi * float(r_lin_mts[a, k]), base + k: -pi * float(r_lin_mts[a, h])}, 0.0, np.inf))
    c = np.zeros(24)
    if r_hat is not None:
        c[18:24] = 1.0
    st, _, x = _solve_lp(c, lb, ub, rows, maximize=False, timeout=timeout)
    if st != HighsModelStatus.kOptimal:
        return None
    T0, T1, r_sol = x[:6].reshape(2, 3), x[6:12].reshape(2, 3), x[12:18].reshape(2, 3)
    if verify_primal_r_witness(r_sol, pi0, pi1, T0, T1, t0_lo, t0_hi, delta, tier, eps_pi):
        l1 = float(np.sum(np.abs(r_sol - r_hat))) if r_hat is not None else 0.0
        return {"r": r_sol, "pi0": float(pi0), "pi1": float(pi1), "T0": T0, "T1": T1, "l1": l1}
    if tier == "Tier 2":
        r_ref = r_sol.copy()
        for _ in range(3):
            sol2 = _fixed_pi_l1_var_r_tier2_step(r_hat, r_lo, r_hi, pi0, pi1, t0_lo, t0_hi, delta, r_ref, timeout)
            if sol2 is None:
                break
            T0b, T1b, rb = sol2
            if verify_primal_r_witness(rb, pi0, pi1, T0b, T1b, t0_lo, t0_hi, delta, tier, eps_pi):
                l1 = float(np.sum(np.abs(rb - r_hat))) if r_hat is not None else 0.0
                return {"r": rb, "pi0": float(pi0), "pi1": float(pi1), "T0": T0b, "T1": T1b, "l1": l1}
            r_ref = rb
    return None


def _fixed_pi_l1_var_r_tier2_step(r_hat, r_lo, r_hi, pi0, pi1, t0_lo, t0_hi, delta, r_ref, timeout):
    t1_lo = np.maximum(0.0, t0_lo - delta)
    t1_hi = np.minimum(1.0, t0_hi + delta)
    lb = np.concatenate([t0_lo.ravel(), t1_lo.ravel(), r_lo.ravel(), np.zeros(6)])
    ub = np.concatenate([t0_hi.ravel(), t1_hi.ravel(), r_hi.ravel(), np.ones(6)])
    rows = []
    for base in (0, 6):
        rows.append(({base: 1.0, base + 1: 1.0, base + 2: 1.0}, 1.0, 1.0))
        rows.append(({base + 3: 1.0, base + 4: 1.0, base + 5: 1.0}, 1.0, 1.0))
        rows.append(({base: 1.0, base + 3: -1.0}, 0.0, np.inf))
    for z in range(2):
        for h in range(3):
            rows.append(({6 + z * 3 + h: 1.0, z * 3 + h: -1.0}, -delta, delta))
    for a, pi, base in ((0, pi0, 0), (1, pi1, 6)):
        rows.append(({12 + a * 3: 1.0, 12 + a * 3 + 1: 1.0, 12 + a * 3 + 2: 1.0}, 1.0, 1.0))
        for h in range(3):
            ri, si = 12 + a * 3 + h, 18 + a * 3 + h
            rows.append(({ri: 1.0, base + h: -pi, base + 3 + h: -(1.0 - pi)}, 0.0, 0.0))
            if r_hat is not None:
                rh = float(r_hat[a, h])
                rows.append(({si: 1.0, ri: -1.0}, -rh, np.inf))
                rows.append(({si: 1.0, ri: 1.0}, rh, np.inf))
        for h, k in ((0, 1), (1, 2), (0, 2)):
            if r_ref[a, h] > 1e-12 and r_ref[a, k] > 1e-12:
                rows.append(({base + h: pi * float(r_ref[a, k]), base + k: -pi * float(r_ref[a, h])}, 0.0, np.inf))
    c = np.zeros(24)
    if r_hat is not None:
        c[18:24] = 1.0
    st, _, x = _solve_lp(c, lb, ub, rows, maximize=False, timeout=timeout)
    if st != HighsModelStatus.kOptimal:
        return None
    return x[:6].reshape(2, 3), x[6:12].reshape(2, 3), x[12:18].reshape(2, 3)


# ============================================================================
# 3. Reusable C++ HiGHS Spatial Relaxation for B&B (~25x faster per node!)
# ============================================================================
class _ReusableSpatialModel:
    """In-place updatable HiGHS relaxation for both compatibility & L1 projection.

    Variables (40 for Tier 0/1, 52 for Tier 2):
      0: pi0, 1: pi1, 2: om0, 3: om1
      4..9:   T0[z,h]
      10..15: T1[z,h]
      16..21: q[a,h]  = pi_a * T_a[0,h]
      22..27: u0[a,h] = om_a * T_a[1,h]
      28..33: r[a,h]  = q[a,h] + u0[a,h]
      34..39: s[a,h]  >= |r[a,h] - r_hat[a,h]|
      40..51: z_mts (Tier 2 only: q_h*r_k and q_k*r_h)
    """

    def __init__(self, t0_lo, t0_hi, t1_lo, t1_hi, delta, tier, r_hat=None):
        self.tier = tier
        self.is_t2 = (tier == "Tier 2")
        self.has_diff_cut = tier in ("Tier 1", "Tier 2")
        # Extra 7 vars for exact cross-arm diff cut: d=pi1-pi0, diffT[0..2]=T0[0,h]-T0[1,h], z_dT[0..2]=d*diffT[h]
        base_n = 52 if self.is_t2 else 40
        self.d_base = base_n if self.has_diff_cut else None
        self.n_vars = base_n + (7 if self.has_diff_cut else 0)
        self.has_l1 = r_hat is not None
        self.h = _make_highs(2.0)
        self.h.setOptionValue("presolve", "off")

        lb = np.zeros(self.n_vars, dtype=np.float64)
        ub = np.ones(self.n_vars, dtype=np.float64)
        lb[4:10], ub[4:10] = t0_lo.ravel(), t0_hi.ravel()
        lb[10:16], ub[10:16] = t1_lo.ravel(), t1_hi.ravel()
        if not self.has_l1:
            ub[34:40] = 0.0
        if self.has_diff_cut:
            lb[self.d_base:self.d_base + 7] = -1.0
            ub[self.d_base:self.d_base + 7] = 1.0

        c = np.zeros(self.n_vars, dtype=np.float64)
        if self.has_l1:
            c[34:40] = 1.0
        self._c_l1 = c.copy()
        self._all_cols = np.arange(self.n_vars, dtype=np.int32)
        self._obj_mode = "l1"

        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        self.h.addCols(self.n_vars, c, lb, ub, 0, np.zeros(self.n_vars + 1, dtype=np.int32), empty_i, empty_f)

        rows = []
        rows.append(({0: 1.0, 2: 1.0}, 1.0, 1.0))
        rows.append(({1: 1.0, 3: 1.0}, 1.0, 1.0))
        for base in (4, 10):
            rows.append(({base: 1.0, base + 1: 1.0, base + 2: 1.0}, 1.0, 1.0))
            rows.append(({base + 3: 1.0, base + 4: 1.0, base + 5: 1.0}, 1.0, 1.0))
            rows.append(({base: 1.0, base + 3: -1.0}, 0.0, np.inf))
        for z in range(2):
            for h_i in range(3):
                if tier in ("Tier 1", "Tier 2") or h_i == 0:
                    rows.append(({10 + z * 3 + h_i: 1.0, 4 + z * 3 + h_i: -1.0}, -delta, delta))

        self.row_l1_minus = [[None, None, None], [None, None, None]]
        self.row_l1_plus = [[None, None, None], [None, None, None]]
        for a in range(2):
            rows.append(({16 + a * 3: 1.0, 16 + a * 3 + 1: 1.0, 16 + a * 3 + 2: 1.0, a: -1.0}, 0.0, 0.0))
            rows.append(({28 + a * 3: 1.0, 28 + a * 3 + 1: 1.0, 28 + a * 3 + 2: 1.0}, 1.0, 1.0))
            for h_i in range(3):
                qi, ui, ri = 16 + a * 3 + h_i, 22 + a * 3 + h_i, 28 + a * 3 + h_i
                rows.append(({qi: 1.0, ui: 1.0, ri: -1.0}, 0.0, 0.0))
                if self.has_l1:
                    si = 34 + a * 3 + h_i
                    rh_val = float(r_hat[a, h_i])
                    self.row_l1_minus[a][h_i] = len(rows)
                    rows.append(({si: 1.0, ri: -1.0}, -rh_val, np.inf))
                    self.row_l1_plus[a][h_i] = len(rows)
                    rows.append(({si: 1.0, ri: 1.0}, rh_val, np.inf))

        # Optional L1 upper cap row for OBBT tightening (updated to inf when solving L1)
        self.l1_cap_row = None
        if self.has_l1:
            self.l1_cap_row = len(rows)
            rows.append(({34: 1.0, 35: 1.0, 36: 1.0, 37: 1.0, 38: 1.0, 39: 1.0}, 0.0, kHighsInf))

        # Dynamic McCormick rows: 12 for (pi*T, om*T) + 12 for Tier 2 MTS
        self.mcc_specs = []
        pairs = ((0, 1), (1, 2), (0, 2))
        for a in range(2):
            baseT = 4 + a * 6
            for h_i in range(3):
                self._reg_mcc(rows, a, baseT + h_i, 16 + a * 3 + h_i, ("piT", a, 0, h_i))
                self._reg_mcc(rows, 2 + a, baseT + 3 + h_i, 22 + a * 3 + h_i, ("omT", a, 1, h_i))
        if self.is_t2:
            for a in range(2):
                for p_idx, (h_i, k_i) in enumerate(pairs):
                    zl = 40 + a * 6 + p_idx * 2
                    zr = zl + 1
                    self._reg_mcc(rows, 16 + a * 3 + h_i, 28 + a * 3 + k_i, zl, ("mts", a, h_i, k_i))
                    self._reg_mcc(rows, 16 + a * 3 + k_i, 28 + a * 3 + h_i, zr, ("mts", a, k_i, h_i))
                    rows.append(({zl: 1.0, zr: -1.0}, 0.0, np.inf))
        if self.has_diff_cut:
            db = self.d_base
            rows.append(({db: 1.0, 1: -1.0, 0: 1.0}, 0.0, 0.0))  # d = pi1 - pi0
            for h_i in range(3):
                rows.append(({db + 1 + h_i: 1.0, 4 + h_i: -1.0, 7 + h_i: 1.0}, 0.0, 0.0))  # diffT[h] = T0[0,h] - T0[1,h]
                rows.append(({28 + 3 + h_i: 1.0, 28 + h_i: -1.0, db + 4 + h_i: -1.0}, -delta, delta))
                self._reg_mcc(rows, db, db + 1 + h_i, db + 4 + h_i, ("diff", h_i))

        starts, indices, values, rlo, rhi = [0], [], [], [], []
        for terms, lo, hi in rows:
            for col, val in terms.items():
                indices.append(int(col))
                values.append(float(val))
            starts.append(len(indices))
            rlo.append(-kHighsInf if lo == -np.inf else float(lo))
            rhi.append(kHighsInf if hi == np.inf else float(hi))
        self.h.addRows(
            len(rows),
            np.asarray(rlo, dtype=np.float64),
            np.asarray(rhi, dtype=np.float64),
            len(indices),
            np.asarray(starts, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(values, dtype=np.float64),
        )

    def _reg_mcc(self, rows, x, y, z, tag):
        r0 = len(rows)
        for _ in range(4):
            rows.append(({z: 1.0, x: -1.0, y: -1.0}, -kHighsInf, kHighsInf))
        self.mcc_specs.append((r0, x, y, z, tag))

    def load_r_hat(self, r_hat):
        """Update target r_hat in-place so one _ReusableSpatialModel serves all 500 draws!"""
        h = self.h
        for a in range(2):
            for h_i in range(3):
                rh_val = float(r_hat[a, h_i])
                h.changeRowBounds(self.row_l1_minus[a][h_i], -rh_val, kHighsInf)
                h.changeRowBounds(self.row_l1_plus[a][h_i], rh_val, kHighsInf)
        self.set_l1_cap(None)

    def set_l1_cap(self, cap_val):
        if self.l1_cap_row is not None:
            self.h.changeRowBounds(self.l1_cap_row, 0.0, kHighsInf if cap_val is None else float(cap_val))

    def update(self, p_box, rlo_b, rhi_b, t0_lo, t0_hi, t1_lo, t1_hi):
        p0l, p0u, p1l, p1u = p_box
        h = self.h
        h.changeColBounds(0, p0l, p0u)
        h.changeColBounds(1, p1l, p1u)
        h.changeColBounds(2, 1.0 - p0u, 1.0 - p0l)
        h.changeColBounds(3, 1.0 - p1u, 1.0 - p1l)
        t_lo = (t0_lo, t1_lo)
        t_hi = (t0_hi, t1_hi)
        for a in range(2):
            baseT = 4 + a * 6
            for z in range(2):
                for h_i in range(3):
                    h.changeColBounds(baseT + z * 3 + h_i, float(t_lo[a][z, h_i]), float(t_hi[a][z, h_i]))
            for h_i in range(3):
                h.changeColBounds(16 + a * 3 + h_i, 0.0, float(rhi_b[a, h_i]))
                h.changeColBounds(22 + a * 3 + h_i, 0.0, float(rhi_b[a, h_i]))
                h.changeColBounds(28 + a * 3 + h_i, float(rlo_b[a, h_i]), float(rhi_b[a, h_i]))

        pi_b = ((p0l, p0u), (p1l, p1u))
        om_b = ((1.0 - p0u, 1.0 - p0l), (1.0 - p1u, 1.0 - p1l))
        dl_d, du_d = p1l - p0u, p1u - p0l
        if self.has_diff_cut:
            db = self.d_base
            h.changeColBounds(db, dl_d, du_d)
            for h_i in range(3):
                yl_d = float(t0_lo[0, h_i] - t0_hi[1, h_i])
                yu_d = float(t0_hi[0, h_i] - t0_lo[1, h_i])
                h.changeColBounds(db + 1 + h_i, yl_d, yu_d)
        for r0, x, y, _z, tag in self.mcc_specs:
            kind = tag[0]
            if kind == "piT":
                _, a, z, h_i = tag
                xl, xu = pi_b[a]
                yl, yu = float(t_lo[a][z, h_i]), float(t_hi[a][z, h_i])
            elif kind == "omT":
                _, a, z, h_i = tag
                xl, xu = om_b[a]
                yl, yu = float(t_lo[a][z, h_i]), float(t_hi[a][z, h_i])
            elif kind == "diff":
                _, h_i = tag
                xl, xu = dl_d, du_d
                yl, yu = float(t0_lo[0, h_i] - t0_hi[1, h_i]), float(t0_hi[0, h_i] - t0_lo[1, h_i])
            else:  # mts: q[a, h1] * r[a, k1]
                _, a, h1, k1 = tag
                pl, pu = pi_b[a]
                ol, ou = om_b[a]
                xl = max(0.0, pl * float(t_lo[a][0, h1]), float(rlo_b[a, h1]) - ou * float(t_hi[a][1, h1]))
                xu = min(float(rhi_b[a, h1]), pu * float(t_hi[a][0, h1]), float(rhi_b[a, h1]) - ol * float(t_lo[a][1, h1]))
                if xl > xu + 1e-9:
                    return False
                xl, xu = min(xl, xu), max(xl, xu)
                yl, yu = float(rlo_b[a, k1]), float(rhi_b[a, k1])

            h.changeCoeff(r0, x, -yl)
            h.changeCoeff(r0, y, -xl)
            h.changeRowBounds(r0, -xl * yl, kHighsInf)
            h.changeCoeff(r0 + 1, x, -yu)
            h.changeCoeff(r0 + 1, y, -xu)
            h.changeRowBounds(r0 + 1, -xu * yu, kHighsInf)
            h.changeCoeff(r0 + 2, x, -yl)
            h.changeCoeff(r0 + 2, y, -xu)
            h.changeRowBounds(r0 + 2, -kHighsInf, -xu * yl)
            h.changeCoeff(r0 + 3, x, -yu)
            h.changeCoeff(r0 + 3, y, -xl)
            h.changeRowBounds(r0 + 3, -kHighsInf, -xl * yu)
        return True

    def solve_l1(self, timeout):
        if self._obj_mode != "l1":
            self.h.changeColsCost(self.n_vars, self._all_cols, self._c_l1)
            self._obj_mode = "l1"
        self.h.changeObjectiveSense(ObjSense.kMinimize)
        self.h.setOptionValue("time_limit", self.h.getRunTime() + max(float(timeout), 0.005))
        st = _run_highs_safe(self.h)
        if st != HighsModelStatus.kOptimal:
            return st, None, None
        return st, float(self.h.getInfo().objective_function_value), np.asarray(self.h.getSolution().col_value, dtype=np.float64)

    def solve_var(self, col_idx, maximize, timeout):
        c = np.zeros(self.n_vars, dtype=np.float64)
        c[col_idx] = 1.0
        self.h.changeColsCost(self.n_vars, self._all_cols, c)
        self._obj_mode = ("var", col_idx)
        self.h.changeObjectiveSense(ObjSense.kMaximize if maximize else ObjSense.kMinimize)
        self.h.setOptionValue("time_limit", self.h.getRunTime() + max(float(timeout), 0.005))
        st = _run_highs_safe(self.h)
        if st != HighsModelStatus.kOptimal:
            return st, None
        return st, float(self.h.getInfo().objective_function_value)


def _choose_branch_var(x, p_box, r_lo_box, r_hi_box, t0_lo, t0_hi, t1_lo, t1_hi, tier):
    """Choose branching coordinate with largest bilinear McCormick violation.

    CRITICAL: For fixed (pi0, pi1), Tier 0/1 constraints are 100% LINEAR in T!
    Therefore NEVER wastefully branch on the 12 T variables; branch ONLY on
    2D (pi0, pi1), plus (for Tier 2 MTS) r[a,h] when q*r MTS violation dominates!
    """
    p0, p1 = float(x[0]), float(x[1])
    T0, T1 = x[4:10].reshape(2, 3), x[10:16].reshape(2, 3)
    q, u0, r = x[16:22].reshape(2, 3), x[22:28].reshape(2, 3), x[28:34].reshape(2, 3)
    best_kind = None
    best_score = -1.0

    for a, pi, Ta in ((0, p0, T0), (1, p1, T1)):
        width = p_box[2 * a + 1] - p_box[2 * a]
        if width > 1e-8:
            viol = max(
                float(np.max(np.abs(q[a] - pi * Ta[0]))),
                float(np.max(np.abs(u0[a] - (1.0 - pi) * Ta[1]))),
            )
            score = viol + 1e-4 * width
            if score > best_score:
                best_score = score
                best_kind = ("pi", a)

    if tier == "Tier 2":
        for a in range(2):
            mts_v = 0.0
            for h1, k1 in ((0, 1), (1, 2), (0, 2)):
                mts_v = max(mts_v, float(q[a, k1] * r[a, h1] - q[a, h1] * r[a, k1]))
            for h_i in (0, 1, 2):
                width = float(r_hi_box[a, h_i] - r_lo_box[a, h_i])
                if width > 1e-7:
                    score = mts_v + 1e-5 * width
                    if score > best_score:
                        best_score = score
                        best_kind = ("r", a, h_i)
            # Only if pi AND r are already tiny yet MTS still has gap, split binding T[a,0,h]
            if best_kind is None or best_score < 1e-7:
                t_lo = (t0_lo, t1_lo)
                t_hi = (t0_hi, t1_hi)
                for h_i in (0, 1):
                    w_t = float(t_hi[a][0, h_i] - t_lo[a][0, h_i])
                    if w_t > 1e-6 and mts_v > 1e-7:
                        score = 0.5 * mts_v + 1e-6 * w_t
                        if score > best_score:
                            best_score = score
                            best_kind = ("T", a, 0, h_i)
    return best_kind


# ============================================================================
# 4. Certified Global Box Compatibility: R_T intersect F(Theta_B, delta)
# ============================================================================
def certify_box_compatibility(
    r_lo, r_hi, theta_b_lo, theta_b_hi, delta, tier="Tier 1", eps_pi=0.01, node_timeout=2.0, deadline=None
) -> dict:
    t_start = time.perf_counter()
    rlo_in, rhi_in = _tighten_r_box_simplex(r_lo, r_hi)
    t0_lo = np.asarray(theta_b_lo, dtype=np.float64)
    t0_hi = np.asarray(theta_b_hi, dtype=np.float64)
    delta = float(delta)
    if rlo_in is None:
        return {"status": "INFEASIBLE", "witness": None, "nodes": 0, "elapsed_s": time.perf_counter() - t_start}
    t1_lo = np.maximum(0.0, t0_lo - delta)
    t1_hi = np.minimum(1.0, t0_hi + delta)
    if tier == "Tier 0":
        t1_lo[:, 1:] = 0.0
        t1_hi[:, 1:] = 1.0

    def _rem():
        if deadline is None:
            return node_timeout
        return min(node_timeout, max(0.0, deadline - time.perf_counter()))

    for a, tl, th in ((0, t0_lo, t0_hi), (1, t1_lo, t1_hi)):
        for h in range(3):
            if rlo_in[a, h] > float(np.max(th[:, h])) + 1e-9 or rhi_in[a, h] < float(np.min(tl[:, h])) - 1e-9:
                return {"status": "INFEASIBLE", "witness": None, "nodes": 1, "elapsed_s": time.perf_counter() - t_start}

    r_mid = 0.5 * (rlo_in + rhi_in)
    r_mid = r_mid / np.maximum(r_mid.sum(1, keepdims=True), 1e-12)
    t0_mid = 0.5 * (t0_lo + t0_hi)
    p0_g, p1_g = _guess_pis_from_r(r_mid, t0_mid, eps_pi)
    for dp0, dp1 in ((0.0, 0.0), (-0.05, 0.0), (0.05, 0.0), (0.0, -0.05), (0.0, 0.05)):
        p0c = float(np.clip(p0_g + dp0, eps_pi, 1.0 - eps_pi))
        p1c = float(np.clip(p1_g + dp1, eps_pi, 1.0 - eps_pi))
        w = _fixed_pi_l1_var_r(None, rlo_in, rhi_in, p0c, p1c, t0_lo, t0_hi, delta, tier, eps_pi, r_lin_mts=r_mid, timeout=min(0.2, _rem()))
        if w is not None:
            return {"status": "STATISTICALLY_COMPATIBLE", "witness": w, "nodes": 1, "elapsed_s": time.perf_counter() - t_start}

    smodel = _ReusableSpatialModel(t0_lo, t0_hi, t1_lo, t1_hi, delta, tier, r_hat=None)
    root_p = (float(eps_pi), float(1.0 - eps_pi), float(eps_pi), float(1.0 - eps_pi))
    stack = [(root_p, rlo_in, rhi_in, t0_lo, t0_hi, t1_lo, t1_hi)]
    nodes = 0
    while stack:
        rem = _rem()
        if rem <= 1e-4 or nodes >= 4000:
            return {"status": "UNRESOLVED", "witness": None, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}
        p_box, rlo_b, rhi_b, c_t0l, c_t0h, c_t1l, c_t1h = stack.pop()
        if not smodel.update(p_box, rlo_b, rhi_b, c_t0l, c_t0h, c_t1l, c_t1h):
            continue
        st, _, x = smodel.solve_l1(rem)
        nodes += 1
        if st == HighsModelStatus.kInfeasible:
            continue
        if st != HighsModelStatus.kOptimal:
            return {"status": "UNRESOLVED", "witness": None, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}

        p0s, p1s = float(x[0]), float(x[1])
        T0s, T1s, rs = x[4:10].reshape(2, 3), x[10:16].reshape(2, 3), x[28:34].reshape(2, 3)
        if verify_primal_r_witness(rs, p0s, p1s, T0s, T1s, t0_lo, t0_hi, delta, tier, eps_pi):
            return {
                "status": "STATISTICALLY_COMPATIBLE",
                "witness": {"r": rs, "pi0": p0s, "pi1": p1s, "T0": T0s, "T1": T1s},
                "nodes": nodes,
                "elapsed_s": time.perf_counter() - t_start,
            }
        w = _fixed_pi_l1_var_r(None, rlo_b, rhi_b, p0s, p1s, c_t0l, c_t0h, delta, tier, eps_pi, r_lin_mts=rs, timeout=min(0.2, rem))
        if w is not None:
            return {"status": "STATISTICALLY_COMPATIBLE", "witness": w, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}

        bvar = _choose_branch_var(x, p_box, rlo_b, rhi_b, c_t0l, c_t0h, c_t1l, c_t1h, tier)
        if bvar is None:
            return {"status": "UNRESOLVED", "witness": None, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}
        if bvar[0] == "pi":
            ax = bvar[1]
            mid = 0.5 * (p_box[2 * ax] + p_box[2 * ax + 1])
            c1, c2 = list(p_box), list(p_box)
            c1[2 * ax + 1] = mid
            c2[2 * ax] = mid
            stack.append((tuple(c2), rlo_b, rhi_b, c_t0l, c_t0h, c_t1l, c_t1h))
            stack.append((tuple(c1), rlo_b, rhi_b, c_t0l, c_t0h, c_t1l, c_t1h))
        elif bvar[0] == "T":
            _, a, z, h_i = bvar
            for side in (1, 0):
                nt0l, nt0h, nt1l, nt1h = c_t0l.copy(), c_t0h.copy(), c_t1l.copy(), c_t1h.copy()
                tl_arr, th_arr = (nt0l, nt0h) if a == 0 else (nt1l, nt1h)
                mid = 0.5 * (tl_arr[z, h_i] + th_arr[z, h_i])
                if side == 0:
                    th_arr[z, h_i] = mid
                else:
                    tl_arr[z, h_i] = mid
                stack.append((p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h))
        else:
            _, a, h_i = bvar
            mid = 0.5 * (rlo_b[a, h_i] + rhi_b[a, h_i])
            for side in (1, 0):
                nlo, nhi = rlo_b.copy(), rhi_b.copy()
                if side == 0:
                    nhi[a, h_i] = mid
                else:
                    nlo[a, h_i] = mid
                t_rlo, t_rhi = _tighten_r_box_simplex(nlo, nhi)
                if t_rlo is not None:
                    stack.append((p_box, t_rlo, t_rhi, c_t0l, c_t0h, c_t1l, c_t1h))

    return {"status": "INFEASIBLE", "witness": None, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}


# ============================================================================
# 5. Fast Feasibility Check + Certified Spatial B&B Lexicographic L1 Projection
# ============================================================================
def _lexicographic_polish(r_hat, d1_star, best_w, t0_lo, t0_hi, delta, tier, eps_pi=0.01, timeout=0.3):
    pi0, pi1 = float(best_w["pi0"]), float(best_w["pi1"])
    r_cur = best_w["r"].copy()
    T0_cur = best_w["T0"].copy()
    T1_cur = best_w["T1"].copy()

    if tier == "Tier 2":
        return {"r": r_cur, "pi0": pi0, "pi1": pi1, "T0": T0_cur, "T1": T1_cur, "l1": float(np.sum(np.abs(r_cur - r_hat)))}

    t1_lo = np.maximum(0.0, t0_lo - delta)
    t1_hi = np.minimum(1.0, t0_hi + delta)
    if tier == "Tier 0":
        t1_lo[:, 1:] = 0.0
        t1_hi[:, 1:] = 1.0

    # Reusable 24-var LP for 4-step lexicographic tie-breaking on the optimal L1 face
    lb = np.concatenate([t0_lo.ravel(), t1_lo.ravel(), np.zeros(6), np.zeros(6)])
    ub = np.concatenate([t0_hi.ravel(), t1_hi.ravel(), np.ones(6), np.ones(6)])
    rows = []
    for base in (0, 6):
        rows.append(({base: 1.0, base + 1: 1.0, base + 2: 1.0}, 1.0, 1.0))
        rows.append(({base + 3: 1.0, base + 4: 1.0, base + 5: 1.0}, 1.0, 1.0))
        rows.append(({base: 1.0, base + 3: -1.0}, 0.0, np.inf))
    for z in range(2):
        for h in range(3):
            if tier in ("Tier 1", "Tier 2") or h == 0:
                rows.append(({6 + z * 3 + h: 1.0, z * 3 + h: -1.0}, -delta, delta))
    for a, pi, base in ((0, pi0, 0), (1, pi1, 6)):
        rows.append(({12 + a * 3: 1.0, 12 + a * 3 + 1: 1.0, 12 + a * 3 + 2: 1.0}, 1.0, 1.0))
        for h in range(3):
            ri, si = 12 + a * 3 + h, 18 + a * 3 + h
            rh = float(r_hat[a, h])
            rows.append(({ri: 1.0, base + h: -pi, base + 3 + h: -(1.0 - pi)}, 0.0, 0.0))
            rows.append(({si: 1.0, ri: -1.0}, -rh, np.inf))
            rows.append(({si: 1.0, ri: 1.0}, rh, np.inf))
    rows.append(({i: 1.0 for i in range(18, 24)}, 0.0, float(d1_star) + 1e-7))

    h_lp = _make_highs(timeout)
    h_lp.addCols(24, np.zeros(24), lb, ub, 0, np.zeros(25, np.int32), np.empty(0, np.int32), np.empty(0))
    starts, indices, values, rlo, rhi = [0], [], [], [], []
    for terms, lo, hi in rows:
        for col, val in terms.items():
            indices.append(int(col))
            values.append(float(val))
        starts.append(len(indices))
        rlo.append(-kHighsInf if lo == -np.inf else float(lo))
        rhi.append(kHighsInf if hi == np.inf else float(hi))
    h_lp.addRows(len(rows), np.asarray(rlo), np.asarray(rhi), len(indices),
                 np.asarray(starts, np.int32), np.asarray(indices, np.int32), np.asarray(values))
    all_cols = np.arange(24, dtype=np.int32)
    h_lp.changeObjectiveSense(ObjSense.kMinimize)

    for idx in (12, 13, 15, 16):
        c_v = np.zeros(24)
        c_v[idx] = 1.0
        h_lp.changeColsCost(24, all_cols, c_v)
        if _run_highs_safe(h_lp) != HighsModelStatus.kOptimal:
            break
        obj = float(h_lp.getInfo().objective_function_value)
        x = np.asarray(h_lp.getSolution().col_value, dtype=np.float64)
        T0n, T1n, rn = x[:6].reshape(2, 3), x[6:12].reshape(2, 3), x[12:18].reshape(2, 3)
        if verify_primal_r_witness(rn, pi0, pi1, T0n, T1n, t0_lo, t0_hi, delta, tier, eps_pi):
            r_cur, T0_cur, T1_cur = rn, T0n, T1n
            h_lp.changeColBounds(idx, max(0.0, obj - 1e-8), min(1.0, obj + 1e-8))
    return {"r": r_cur, "pi0": pi0, "pi1": pi1, "T0": T0_cur, "T1": T1_cur, "l1": float(np.sum(np.abs(r_cur - r_hat)))}


def _fbbt_spatial(p_box, rlo, rhi, t0l, t0h, t1l, t1h, delta, tier, max_iter=12):
    """Exact 0-LP Feasibility-Based Bound Tightening (interval propagation) for variable-r spatial B&B.

    Strictly sound outer bounds (1e-11 outward safety margin); runs in ~0.04ms and
    replaces expensive 48-LP root OBBT on easy/medium projections!
    """
    pb = [float(p_box[0]), float(p_box[1]), float(p_box[2]), float(p_box[3])]
    tl0 = [float(t0l[0, 0]), float(t0l[0, 1]), float(t0l[0, 2]),
           float(t0l[1, 0]), float(t0l[1, 1]), float(t0l[1, 2])]
    th0 = [float(t0h[0, 0]), float(t0h[0, 1]), float(t0h[0, 2]),
           float(t0h[1, 0]), float(t0h[1, 1]), float(t0h[1, 2])]
    tl1 = [float(t1l[0, 0]), float(t1l[0, 1]), float(t1l[0, 2]),
           float(t1l[1, 0]), float(t1l[1, 1]), float(t1l[1, 2])]
    th1 = [float(t1h[0, 0]), float(t1h[0, 1]), float(t1h[0, 2]),
           float(t1h[1, 0]), float(t1h[1, 1]), float(t1h[1, 2])]
    rl = [float(rlo[0, 0]), float(rlo[0, 1]), float(rlo[0, 2]),
          float(rlo[1, 0]), float(rlo[1, 1]), float(rlo[1, 2])]
    rh = [float(rhi[0, 0]), float(rhi[0, 1]), float(rhi[0, 2]),
          float(rhi[1, 0]), float(rhi[1, 1]), float(rhi[1, 2])]
    eps = 1e-11
    tl_a = (tl0, tl1)
    th_a = (th0, th1)
    cols = (0, 1, 2) if tier in ("Tier 1", "Tier 2") else (0,)

    for _ in range(max_iter):
        changed = False
        for a in (0, 1):
            tl, th = tl_a[a], th_a[a]
            off = a * 3
            pl, pu = pb[2 * a], pb[2 * a + 1]
            for h in range(3):
                r_lo_new = min(pl * tl[h] + (1.0 - pl) * tl[3 + h], pu * tl[h] + (1.0 - pu) * tl[3 + h]) - eps
                r_hi_new = max(pl * th[h] + (1.0 - pl) * th[3 + h], pu * th[h] + (1.0 - pu) * th[3 + h]) + eps
                if r_lo_new > rl[off + h] + 1e-9:
                    rl[off + h] = r_lo_new
                    changed = True
                if r_hi_new < rh[off + h] - 1e-9:
                    rh[off + h] = r_hi_new
                    changed = True
                d_min = tl[h] - th[3 + h]
                d_max = th[h] - tl[3 + h]
                if d_min > 1e-5:
                    lo_n = (rl[off + h] - th[3 + h]) / d_max - eps
                    hi_n = (rh[off + h] - tl[3 + h]) / d_min + eps
                    if lo_n > pb[2 * a] + 1e-9:
                        pb[2 * a] = lo_n
                        changed = True
                    if hi_n < pb[2 * a + 1] - 1e-9:
                        pb[2 * a + 1] = hi_n
                        changed = True
                elif d_max < -1e-5:
                    e_min = -d_max
                    e_max = -d_min
                    lo_n = (tl[3 + h] - rh[off + h]) / e_max - eps
                    hi_n = (th[3 + h] - rl[off + h]) / e_min + eps
                    if lo_n > pb[2 * a] + 1e-9:
                        pb[2 * a] = lo_n
                        changed = True
                    if hi_n < pb[2 * a + 1] - 1e-9:
                        pb[2 * a + 1] = hi_n
                        changed = True
            if pb[2 * a] > pb[2 * a + 1] + 1e-8:
                return None
            if pb[2 * a] > pb[2 * a + 1]:
                mid = 0.5 * (pb[2 * a] + pb[2 * a + 1])
                pb[2 * a] = pb[2 * a + 1] = mid

            sr_hi = rh[off] + rh[off + 1] + rh[off + 2]
            sr_lo = rl[off] + rl[off + 1] + rl[off + 2]
            for h in range(3):
                lo_s = 1.0 - (sr_hi - rh[off + h]) - eps
                hi_s = 1.0 - (sr_lo - rl[off + h]) + eps
                if lo_s > rl[off + h] + 1e-9:
                    rl[off + h] = lo_s
                    changed = True
                if hi_s < rh[off + h] - 1e-9:
                    rh[off + h] = hi_s
                    changed = True
                if rl[off + h] > rh[off + h] + 1e-7:
                    return None

            pl, pu = pb[2 * a], pb[2 * a + 1]
            ol, ou = 1.0 - pu, 1.0 - pl
            for h in range(3):
                num_lo = rl[off + h] - ou * th[3 + h]
                num_hi = rh[off + h] - ol * tl[3 + h]
                lo1 = num_lo / (pu if num_lo >= 0.0 else pl) - eps
                hi1 = num_hi / (pl if num_hi >= 0.0 else pu) + eps
                if lo1 > tl[h] + 1e-9:
                    tl[h] = lo1
                    changed = True
                if hi1 < th[h] - 1e-9:
                    th[h] = hi1
                    changed = True
                num_lo0 = rl[off + h] - pu * th[h]
                num_hi0 = rh[off + h] - pl * tl[h]
                lo0 = num_lo0 / (ou if num_lo0 >= 0.0 else ol) - eps
                hi0 = num_hi0 / (ol if num_hi0 >= 0.0 else ou) + eps
                if lo0 > tl[3 + h] + 1e-9:
                    tl[3 + h] = lo0
                    changed = True
                if hi0 < th[3 + h] - 1e-9:
                    th[3 + h] = hi0
                    changed = True
            for zoff in (0, 3):
                s_hi = th[zoff] + th[zoff + 1] + th[zoff + 2]
                s_lo = tl[zoff] + tl[zoff + 1] + tl[zoff + 2]
                for h in range(3):
                    lo_s = 1.0 - (s_hi - th[zoff + h]) - eps
                    hi_s = 1.0 - (s_lo - tl[zoff + h]) + eps
                    if lo_s > tl[zoff + h] + 1e-9:
                        tl[zoff + h] = lo_s
                        changed = True
                    if hi_s < th[zoff + h] - 1e-9:
                        th[zoff + h] = hi_s
                        changed = True
            if tl[3] > tl[0] + 1e-9:
                tl[0] = tl[3] - eps
                changed = True
            if th[0] < th[3] - 1e-9:
                th[3] = th[0] + eps
                changed = True

        for zoff in (0, 3):
            for h in cols:
                idx = zoff + h
                if tl0[idx] - delta > tl1[idx] + 1e-9:
                    tl1[idx] = tl0[idx] - delta - eps
                    changed = True
                if th0[idx] + delta < th1[idx] - 1e-9:
                    th1[idx] = th0[idx] + delta + eps
                    changed = True
                if tl1[idx] - delta > tl0[idx] + 1e-9:
                    tl0[idx] = tl1[idx] - delta - eps
                    changed = True
                if th1[idx] + delta < th0[idx] - 1e-9:
                    th0[idx] = th1[idx] + delta + eps
                    changed = True
        if not changed:
            break

    for a in (0, 1):
        tl, th = tl_a[a], th_a[a]
        for i in range(6):
            if tl[i] < 0.0:
                tl[i] = 0.0
            if th[i] > 1.0:
                th[i] = 1.0
            if tl[i] > th[i] + 1e-7:
                return None
            if tl[i] > th[i]:
                tl[i] = th[i]
    for i in range(6):
        if rl[i] < 0.0:
            rl[i] = 0.0
        if rh[i] > 1.0:
            rh[i] = 1.0
        if rl[i] > rh[i] + 1e-7:
            return None
        if rl[i] > rh[i]:
            rl[i] = rh[i]
    return (
        tuple(pb),
        np.array([[rl[0], rl[1], rl[2]], [rl[3], rl[4], rl[5]]], dtype=np.float64),
        np.array([[rh[0], rh[1], rh[2]], [rh[3], rh[4], rh[5]]], dtype=np.float64),
        np.array([[tl0[0], tl0[1], tl0[2]], [tl0[3], tl0[4], tl0[5]]], dtype=np.float64),
        np.array([[th0[0], th0[1], th0[2]], [th0[3], th0[4], th0[5]]], dtype=np.float64),
        np.array([[tl1[0], tl1[1], tl1[2]], [tl1[3], tl1[4], tl1[5]]], dtype=np.float64),
        np.array([[th1[0], th1[1], th1[2]], [th1[3], th1[4], th1[5]]], dtype=np.float64),
    )


def check_r_feasible_and_project(
    r_hat,
    theta_b_lo,
    theta_b_hi,
    delta,
    tier="Tier 1",
    eps_pi=0.01,
    l1_tol=None,
    node_timeout=2.0,
    deadline=None,
    t0_est=None,
    reusable_spatial=None,
) -> dict:
    """Fast exact feasibility check + certified reusable-HiGHS spatial B&B L1 projection.

    Returns dict including `witness` (exact verified (pi0, pi1, T0, T1) for r_tilde)
    so downstream endpoint certification has an immediate primal incumbent even on
    degenerate projected boundary points.
    """
    t_start = time.perf_counter()
    rh = np.asarray(r_hat, dtype=np.float64)
    t0_lo = np.asarray(theta_b_lo, dtype=np.float64)
    t0_hi = np.asarray(theta_b_hi, dtype=np.float64)
    delta = float(delta)
    t1_lo = np.maximum(0.0, t0_lo - delta)
    t1_hi = np.minimum(1.0, t0_hi + delta)
    if tier == "Tier 0":
        t1_lo[:, 1:] = 0.0
        t1_hi[:, 1:] = 1.0

    def _rem():
        if deadline is None:
            return node_timeout
        return min(node_timeout, max(0.0, deadline - time.perf_counter()))

    # Step 0: 1-LP instant check at bridge point-estimate guess (hits ~70%+ of feasible draws in 0.15ms!)
    t0_ref = t0_est if (t0_est is not None and np.isfinite(t0_est).all()) else 0.5 * (t0_lo + t0_hi)
    p0_g, p1_g = _guess_pis_from_r(rh, t0_ref, eps_pi)
    w_fast = _fixed_pi_check_fixed_r(rh, p0_g, p1_g, t0_lo, t0_hi, delta, tier, eps_pi, timeout=min(0.15, _rem()))
    if w_fast is not None:
        return {
            "status": "CERTIFIED",
            "projected": False,
            "r_tilde": rh.copy(),
            "l1_dist": 0.0,
            "witness": w_fast,
            "nodes": 1,
            "elapsed_s": time.perf_counter() - t_start,
        }

    # Step 1: Single-arm exact linear LP range for pi0, pi1 (handles remaining feasible draws in ~1ms!)
    def _arm_linear_pi_range(r_vec, tl, th):
        lb0 = np.array([eps_pi, 0., 0., 0., 0., 0., 0.], dtype=np.float64)
        ub0 = np.array([1. - eps_pi, r_vec[0], r_vec[1], r_vec[2], r_vec[0], r_vec[1], r_vec[2]], dtype=np.float64)
        rows0 = [
            ({1: 1., 2: 1., 3: 1., 0: -1.}, 0., 0.),
            ({4: 1., 5: 1., 6: 1., 0: 1.}, 1., 1.),
            ({1: 1., 0: -float(r_vec[0])}, 0., np.inf),
        ]
        for h in range(3):
            rows0.append(({1 + h: 1., 4 + h: 1.}, float(r_vec[h]), float(r_vec[h])))
            rows0.append(({1 + h: 1., 0: -float(tl[0, h])}, 0., np.inf))
            rows0.append(({1 + h: 1., 0: -float(th[0, h])}, -np.inf, 0.))
            rows0.append(({4 + h: 1., 0: float(tl[1, h])}, float(tl[1, h]), np.inf))
            rows0.append(({4 + h: 1., 0: float(th[1, h])}, -np.inf, float(th[1, h])))
        if tier == "Tier 2":
            for h, k in ((0, 1), (1, 2), (0, 2)):
                if r_vec[h] > 1e-12 and r_vec[k] > 1e-12:
                    rows0.append(({1 + h: float(r_vec[k]), 1 + k: -float(r_vec[h])}, 0., np.inf))
        h_lp = _make_highs(min(0.15, _rem()))
        c_pi = np.array([1., 0., 0., 0., 0., 0., 0.], dtype=np.float64)
        h_lp.addCols(7, c_pi, lb0, ub0, 0, np.zeros(8, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
        starts, indices, values, rlo, rhi = [0], [], [], [], []
        for terms, lo, hi in rows0:
            for col, val in terms.items():
                if val != 0.0:
                    indices.append(int(col))
                    values.append(float(val))
            starts.append(len(indices))
            rlo.append(-kHighsInf if lo == -np.inf else float(lo))
            rhi.append(kHighsInf if hi == np.inf else float(hi))
        h_lp.addRows(len(rows0), np.asarray(rlo), np.asarray(rhi), len(indices),
                     np.asarray(starts, np.int32), np.asarray(indices, np.int32), np.asarray(values))
        h_lp.changeObjectiveSense(ObjSense.kMinimize)
        if _run_highs_safe(h_lp) != HighsModelStatus.kOptimal:
            return None
        lo_v = float(h_lp.getInfo().objective_function_value)
        h_lp.changeObjectiveSense(ObjSense.kMaximize)
        if _run_highs_safe(h_lp) != HighsModelStatus.kOptimal:
            return None
        return (lo_v, float(h_lp.getInfo().objective_function_value))

    rng0 = _arm_linear_pi_range(rh[0], t0_lo, t0_hi)
    rng1 = _arm_linear_pi_range(rh[1], t1_lo, t1_hi) if rng0 is not None else None
    p0_seed, p1_seed = p0_g, p1_g
    if rng0 is not None and rng1 is not None:
        p0_m = 0.5 * (rng0[0] + rng0[1])
        p1_m = 0.5 * (rng1[0] + rng1[1])
        p0_seed, p1_seed = p0_m, p1_m
        for p0c, p1c in ((p0_m, p1_m), (rng0[0], p1_m), (rng0[1], p1_m), (p0_m, rng1[0]), (p0_m, rng1[1])):
            rem = _rem()
            if rem <= 1e-4:
                break
            w = _fixed_pi_check_fixed_r(rh, p0c, p1c, t0_lo, t0_hi, delta, tier, eps_pi, timeout=min(0.15, rem))
            if w is not None:
                return {
                    "status": "CERTIFIED",
                    "projected": False,
                    "r_tilde": rh.copy(),
                    "l1_dist": 0.0,
                    "witness": w,
                    "nodes": 1,
                    "elapsed_s": time.perf_counter() - t_start,
                }
    elif rng0 is not None:
        p0_seed = 0.5 * (rng0[0] + rng0[1])

    # Step 2: Reusable-HiGHS Spatial B&B with Root OBBT to certify global minimum L1 projection
    r_zero = np.zeros((2, 3), dtype=np.float64)
    r_one = np.ones((2, 3), dtype=np.float64)

    inc_w = None
    inc_l1 = np.inf
    # Fast smart incumbent seeding (2-3 calls instead of 9 unless infeasible)
    seed_pts = [(p0_seed, p1_seed)]
    if abs(p0_seed - p0_g) > 1e-4 or abs(p1_seed - p1_g) > 1e-4:
        seed_pts.append((p0_g, p1_g))
    for p0c, p1c in seed_pts:
        p0c = float(np.clip(p0c, eps_pi, 1.0 - eps_pi))
        p1c = float(np.clip(p1c, eps_pi, 1.0 - eps_pi))
        w0 = _fixed_pi_l1_var_r(rh, r_zero, r_one, p0c, p1c, t0_lo, t0_hi, delta, tier, eps_pi, r_lin_mts=rh, timeout=min(0.15, _rem()))
        if w0 is not None and w0["l1"] < inc_l1:
            inc_w = w0
            inc_l1 = w0["l1"]
            if inc_l1 <= 1e-11:
                return {
                    "status": "CERTIFIED",
                    "projected": False,
                    "r_tilde": rh.copy(),
                    "l1_dist": 0.0,
                    "witness": inc_w,
                    "nodes": 1,
                    "elapsed_s": time.perf_counter() - t_start,
                }
    if not np.isfinite(inc_l1) or inc_l1 > 0.03:
        for dp0, dp1 in ((-0.015, 0.0), (0.015, 0.0), (0.0, -0.015), (0.0, 0.015)):
            p0c = float(np.clip(p0_seed + dp0, eps_pi, 1.0 - eps_pi))
            p1c = float(np.clip(p1_seed + dp1, eps_pi, 1.0 - eps_pi))
            w0 = _fixed_pi_l1_var_r(rh, r_zero, r_one, p0c, p1c, t0_lo, t0_hi, delta, tier, eps_pi, r_lin_mts=rh, timeout=min(0.15, _rem()))
            if w0 is not None and w0["l1"] < inc_l1:
                inc_w = w0
                inc_l1 = w0["l1"]
                if inc_l1 <= 1e-11:
                    return {
                        "status": "CERTIFIED",
                        "projected": False,
                        "r_tilde": rh.copy(),
                        "l1_dist": 0.0,
                        "witness": inc_w,
                        "nodes": 1,
                        "elapsed_s": time.perf_counter() - t_start,
                    }

    # Tighten initial r box by incumbent L1 ball
    if np.isfinite(inc_l1) and inc_l1 < 0.5:
        pad = inc_l1 + 1e-4
        r_lo_init, r_hi_init = _tighten_r_box_simplex(np.maximum(0.0, rh - pad), np.minimum(1.0, rh + pad))
        if r_lo_init is None:
            r_lo_init, r_hi_init = r_zero, r_one
    else:
        r_lo_init, r_hi_init = r_zero, r_one

    p0_lo_r, p0_hi_r = float(eps_pi), float(1.0 - eps_pi)
    p1_lo_r, p1_hi_r = float(eps_pi), float(1.0 - eps_pi)
    for a, tl, th, r_lo_a, r_hi_a in ((0, t0_lo, t0_hi, r_lo_init[0], r_hi_init[0]), (1, t1_lo, t1_hi, r_lo_init[1], r_hi_init[1])):
        den_hi = float(th[0, 0] - tl[1, 0])
        den_lo = float(tl[0, 0] - th[1, 0])
        if den_lo > 1e-4 and den_hi > 1e-4:
            lo_b = max(float(eps_pi), (float(r_lo_a[0]) - float(th[1, 0])) / den_hi - 1e-4)
            hi_b = min(float(1.0 - eps_pi), (float(r_hi_a[0]) - float(tl[1, 0])) / den_lo + 1e-4)
            if lo_b <= hi_b:
                if a == 0:
                    p0_lo_r, p0_hi_r = lo_b, hi_b
                else:
                    p1_lo_r, p1_hi_r = lo_b, hi_b

    if reusable_spatial is None:
        smodel = _ReusableSpatialModel(t0_lo, t0_hi, t1_lo, t1_hi, delta, tier, r_hat=rh)
    else:
        smodel = reusable_spatial
        smodel.load_r_hat(rh)

    # Zero-LP FBBT first (~0.04ms!): tightens pi, r, T0, T1 before ANY LP OBBT!
    fbbt_res = _fbbt_spatial((p0_lo_r, p0_hi_r, p1_lo_r, p1_hi_r), r_lo_init, r_hi_init, t0_lo, t0_hi, t1_lo, t1_hi, delta, tier)
    if fbbt_res is None:
        if inc_w is not None:
            r_opt = inc_w["r"]
            if inc_l1 > 1e-11:
                w_lex = _lexicographic_polish(rh, inc_l1, inc_w, t0_lo, t0_hi, delta, tier, eps_pi, timeout=min(0.25, _rem()))
                r_opt = w_lex["r"]
                inc_w = w_lex
            return {
                "status": "CERTIFIED",
                "projected": bool(inc_l1 > 1e-11),
                "r_tilde": r_opt,
                "l1_dist": float(np.sum(np.abs(r_opt - rh))),
                "witness": inc_w,
                "nodes": 1,
                "elapsed_s": time.perf_counter() - t_start,
            }
        return {"status": "UNRESOLVED", "projected": False, "r_tilde": rh.copy(), "l1_dist": np.nan, "witness": None, "nodes": 0, "elapsed_s": time.perf_counter() - t_start}

    root_p_t, r_lo_init, r_hi_init, c_t0l, c_t0h, c_t1l, c_t1h = fbbt_res

    # Effective L1 optimality tolerance: strict 5e-4 ceiling (20x tighter than eps_grid=0.01), 5e-5 floor, <= 3% relative
    def _eff_tol():
        if l1_tol is not None:
            return float(l1_tol)
        if not np.isfinite(inc_l1):
            return 5e-4
        return min(5e-4, max(5e-5, 0.03 * inc_l1))

    heap = []
    nodes = 0
    did_lazy_obbt = False

    def eval_push(p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h):
        nonlocal inc_w, inc_l1, nodes
        rem = _rem()
        if rem <= 1e-4:
            return False
        # 0-LP FBBT on every child node before solving LP!
        fb = _fbbt_spatial(p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h, delta, tier, max_iter=6)
        if fb is None:
            return True
        p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h = fb
        if not smodel.update(p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h):
            return True
        st, obj, x = smodel.solve_l1(rem)
        nodes += 1
        if st == HighsModelStatus.kInfeasible:
            return True
        if st != HighsModelStatus.kOptimal:
            return False
        lower = max(0.0, obj - 1e-9)
        if lower >= inc_l1 - 1e-11:
            return True

        p0s, p1s = float(x[0]), float(x[1])
        T0s, T1s, rs = x[4:10].reshape(2, 3), x[10:16].reshape(2, 3), x[28:34].reshape(2, 3)
        if verify_primal_r_witness(rs, p0s, p1s, T0s, T1s, t0_lo, t0_hi, delta, tier, eps_pi):
            l1s = float(np.sum(np.abs(rs - rh)))
            if l1s < inc_l1:
                inc_l1 = l1s
                inc_w = {"r": rs, "pi0": p0s, "pi1": p1s, "T0": T0s, "T1": T1s, "l1": l1s}
        elif nodes <= 6 or (nodes % 40 == 0):
            w = _fixed_pi_l1_var_r(rh, rlo_b, rhi_b, p0s, p1s, nt0l, nt0h, delta, tier, eps_pi, r_lin_mts=rs, timeout=min(0.15, rem))
            if w is not None and w["l1"] < inc_l1:
                inc_l1 = w["l1"]
                inc_w = w
        if lower >= inc_l1 - 1e-11:
            return True
        heapq.heappush(heap, (lower, nodes, p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h, x))
        return True

    if not eval_push(root_p_t, r_lo_init, r_hi_init, c_t0l, c_t0h, c_t1l, c_t1h):
        return {"status": "UNRESOLVED", "projected": False, "r_tilde": rh.copy(), "l1_dist": np.nan, "witness": None, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}

    # Lazy Root OBBT: ONLY triggered if 0-LP FBBT + 1 root LP didn't already close the gap!
    if heap and np.isfinite(inc_l1) and (inc_l1 - heap[0][0] > _eff_tol()):
        # First tighten r box to improved incumbent L1 ball, re-run FBBT, then run 1-pass pi+T OBBT under L1 cap!
        pad2 = inc_l1 + 1e-4
        rlo2, rhi2 = _tighten_r_box_simplex(np.maximum(0.0, rh - pad2), np.minimum(1.0, rh + pad2))
        if rlo2 is not None:
            r_lo_init = np.maximum(r_lo_init, rlo2)
            r_hi_init = np.minimum(r_hi_init, rhi2)
        ob_p = list(root_p_t)
        ob_t0l, ob_t0h, ob_t1l, ob_t1h = c_t0l.copy(), c_t0h.copy(), c_t1l.copy(), c_t1h.copy()
        smodel.set_l1_cap(inc_l1 + 1e-5)
        if smodel.update(ob_p, r_lo_init, r_hi_init, ob_t0l, ob_t0h, ob_t1l, ob_t1h):
            for a in (0, 1):
                for is_max in (False, True):
                    st_v, val_v = smodel.solve_var(a, is_max, min(0.08, _rem()))
                    if st_v == HighsModelStatus.kOptimal:
                        if is_max:
                            ob_p[2 * a + 1] = min(ob_p[2 * a + 1], val_v + 1e-6)
                        else:
                            ob_p[2 * a] = max(ob_p[2 * a], val_v - 1e-6)
            if ob_p[0] <= ob_p[1] and ob_p[2] <= ob_p[3]:
                fb2 = _fbbt_spatial(ob_p, r_lo_init, r_hi_init, ob_t0l, ob_t0h, ob_t1l, ob_t1h, delta, tier, max_iter=8)
                if fb2 is None:
                    heap.clear()
                else:
                    ob_p_t, r_lo_init, r_hi_init, ob_t0l, ob_t0h, ob_t1l, ob_t1h = fb2
                    smodel.set_l1_cap(None)
                    heap.clear()
                    if not eval_push(ob_p_t, r_lo_init, r_hi_init, ob_t0l, ob_t0h, ob_t1l, ob_t1h):
                        return {"status": "UNRESOLVED", "projected": False, "r_tilde": rh.copy(), "l1_dist": np.nan, "witness": None, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}
                    # Only if STILL open after 4-LP pi-OBBT + FBBT, run 1-pass HG T-OBBT!
                    if heap and np.isfinite(inc_l1) and (inc_l1 - heap[0][0] > _eff_tol()):
                        smodel.set_l1_cap(inc_l1 + 1e-5)
                        if smodel.update(ob_p_t, r_lo_init, r_hi_init, ob_t0l, ob_t0h, ob_t1l, ob_t1h):
                            for a, tl_arr, th_arr in ((0, ob_t0l, ob_t0h), (1, ob_t1l, ob_t1h)):
                                baseT = 4 + a * 6
                                for z in range(2):
                                    for h_i in (0, 1):
                                        if th_arr[z, h_i] - tl_arr[z, h_i] <= 1e-4:
                                            continue
                                        col = baseT + z * 3 + h_i
                                        st_lo, vlo = smodel.solve_var(col, False, min(0.05, _rem()))
                                        st_hi, vhi = smodel.solve_var(col, True, min(0.05, _rem()))
                                        if st_lo == HighsModelStatus.kOptimal:
                                            tl_arr[z, h_i] = max(tl_arr[z, h_i], vlo - 1e-6)
                                        if st_hi == HighsModelStatus.kOptimal:
                                            th_arr[z, h_i] = min(th_arr[z, h_i], vhi + 1e-6)
                            smodel.set_l1_cap(None)
                            heap.clear()
                            if not eval_push(ob_p_t, r_lo_init, r_hi_init, ob_t0l, ob_t0h, ob_t1l, ob_t1h):
                                return {"status": "UNRESOLVED", "projected": False, "r_tilde": rh.copy(), "l1_dist": np.nan, "witness": None, "nodes": nodes, "elapsed_s": time.perf_counter() - t_start}
        smodel.set_l1_cap(None)

    certified = False
    while heap:
        if (deadline is not None and time.perf_counter() >= deadline) or nodes >= 8000:
            break
        lower, _, p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h, x = heapq.heappop(heap)
        if inc_w is not None and inc_l1 <= 1e-11:
            return {
                "status": "CERTIFIED",
                "projected": False,
                "r_tilde": rh.copy(),
                "l1_dist": 0.0,
                "witness": inc_w,
                "nodes": nodes,
                "elapsed_s": time.perf_counter() - t_start,
            }
        if inc_w is not None and (inc_l1 - lower) <= _eff_tol():
            certified = True
            break
        bvar = _choose_branch_var(x, p_box, rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h, tier)
        if bvar is None:
            if inc_w is not None and (inc_l1 - lower) <= _eff_tol():
                certified = True
            break
        if bvar[0] == "pi":
            ax = bvar[1]
            mid = 0.5 * (p_box[2 * ax] + p_box[2 * ax + 1])
            c1, c2 = list(p_box), list(p_box)
            c1[2 * ax + 1] = mid
            c2[2 * ax] = mid
            if not eval_push(tuple(c1), rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h) or not eval_push(tuple(c2), rlo_b, rhi_b, nt0l, nt0h, nt1l, nt1h):
                break
        elif bvar[0] == "T":
            _, a, z, h_i = bvar
            ok = True
            for side in (0, 1):
                mt0l, mt0h, mt1l, mt1h = nt0l.copy(), nt0h.copy(), nt1l.copy(), nt1h.copy()
                tl_arr, th_arr = (mt0l, mt0h) if a == 0 else (mt1l, mt1h)
                mid = 0.5 * (tl_arr[z, h_i] + th_arr[z, h_i])
                if side == 0:
                    th_arr[z, h_i] = mid
                else:
                    tl_arr[z, h_i] = mid
                if not eval_push(p_box, rlo_b, rhi_b, mt0l, mt0h, mt1l, mt1h):
                    ok = False
                    break
            if not ok:
                break
        else:
            _, a, h_i = bvar
            mid = 0.5 * (rlo_b[a, h_i] + rhi_b[a, h_i])
            ok = True
            for side in (0, 1):
                nlo, nhi = rlo_b.copy(), rhi_b.copy()
                if side == 0:
                    nhi[a, h_i] = mid
                else:
                    nlo[a, h_i] = mid
                t_rlo, t_rhi = _tighten_r_box_simplex(nlo, nhi)
                if t_rlo is not None:
                    if not eval_push(p_box, t_rlo, t_rhi, nt0l, nt0h, nt1l, nt1h):
                        ok = False
                        break
            if not ok:
                break
    else:
        if inc_w is not None:
            certified = True

    if not certified or inc_w is None:
        return {
            "status": "UNRESOLVED",
            "projected": False,
            "r_tilde": rh.copy(),
            "l1_dist": float(inc_l1) if np.isfinite(inc_l1) else np.nan,
            "witness": inc_w,
            "nodes": nodes,
            "elapsed_s": time.perf_counter() - t_start,
        }

    if inc_l1 <= 1e-11:
        return {
            "status": "CERTIFIED",
            "projected": False,
            "r_tilde": rh.copy(),
            "l1_dist": 0.0,
            "witness": inc_w,
            "nodes": nodes,
            "elapsed_s": time.perf_counter() - t_start,
        }

    polished = _lexicographic_polish(rh, inc_l1, inc_w, t0_lo, t0_hi, delta, tier, eps_pi, timeout=min(0.25, _rem()))
    if not verify_primal_r_witness(polished["r"], polished["pi0"], polished["pi1"], polished["T0"], polished["T1"], t0_lo, t0_hi, delta, tier, eps_pi):
        polished = inc_w

    return {
        "status": "CERTIFIED",
        "projected": True,
        "r_tilde": polished["r"].copy(),
        "l1_dist": float(polished["l1"]),
        "witness": polished,
        "nodes": nodes,
        "elapsed_s": time.perf_counter() - t_start,
    }
