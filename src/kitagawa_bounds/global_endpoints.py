"""Certified global 2D prevalence B&B with McCormick outer relaxation for Kitagawa C.

Fast, mathematically certified implementation using SciPy's bundled C++ HiGHS
solver with in-place model reuse (O(0.02 ms/LP)) and tight McCormick envelopes
for mu_az and d*mu_az. Zero approximation in inner bounds; strictly valid outer
bounds; never divides by J = Se + Sp - 1.
"""
from __future__ import annotations

import heapq
import time
import numpy as np
from scipy.optimize._highspy._core import _Highs, HighsModelStatus, ObjSense, kHighsInf

from .tail_envelope import TailProfile


# 47-variable node relaxation LP:
#   0: pi0,  1: pi1,  2: d = pi1 - pi0
#   3: om0 = 1 - pi0,  4: om1 = 1 - pi1
#   5..10:  T0[z,h] (z=0 -> Z=1, z=1 -> Z=0; h=0,1,2 -> H,G,L)
#   11..16: T1[z,h]
#   17..22: q[a,h]  (= u_{a,1,h} = pi_a * T_a[0,h])
#   23..28: u0[a,h] (= r[a,h] - q[a,h] = om_a * T_a[1,h])
#   29..34: m[a,h]  (first moment mass in tier (a,h) assigned to Z=1)
#   35..36: m1[a]   (= sum_h m[a,h])
#   37..38: m0[a]   (= M[a] - m1[a])
#   39..42: mu[a,z] (a=0,1; z=0 -> Z=1, z=1 -> Z=0)
#   43..46: w[a,z]  (= d * mu[a,z])
N_VARS = 47
IDX_PI0, IDX_PI1, IDX_D, IDX_OM0, IDX_OM1 = 0, 1, 2, 3, 4


def _iT(a, z, h):
    return (5 if a == 0 else 11) + z * 3 + h


def _iq(a, h):
    return 17 + a * 3 + h


def _iu0(a, h):
    return 23 + a * 3 + h


def _im(a, h):
    return 29 + a * 3 + h


def _im1(a):
    return 35 + a


def _im0(a):
    return 37 + a


def _imu(a, z):
    return 39 + a * 2 + z


def _iw(a, z):
    return 43 + a * 2 + z


def _make_highs(timeout=2.0):
    h = _Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", max(float(timeout), 0.005))
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)
    return h


def _run_highs_safe(h):
    """Run HiGHS; if scipy.optimize.linprog locked global scheduler to >1 threads, reset once and retry."""
    h.run()
    st = h.getModelStatus()
    if st == HighsModelStatus.kNotset:
        _Highs.resetGlobalScheduler(True)
        h.run()
        st = h.getModelStatus()
    return st


def _solve_lp(c, lb, ub, rows, maximize=False, timeout=2.0):
    """Solve sparse LP via direct C++ HiGHS; returns (status, obj, x)."""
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
        starts = [0]
        indices = []
        values = []
        rlo = []
        rhi = []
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
    status = _run_highs_safe(h)
    if status != HighsModelStatus.kOptimal:
        return status, None, None
    return status, float(h.getInfo().objective_function_value), np.asarray(h.getSolution().col_value, dtype=np.float64)


class _ReusableNodeRelaxation:
    """Reusable C++ HiGHS LP instance whose r, M, tail cuts, McCormick rows & box bounds
    can all be updated in-place across BOTH B&B nodes AND all 500 bootstrap draws!
    """

    K_INIT_CUTS = 5

    def __init__(self, yb, t0_lo, t0_hi, t1_lo, t1_hi, delta, tier):
        self.ly = float(yb[0])
        self.uy = float(yb[1])
        self.base_t_lo = (np.asarray(t0_lo, dtype=np.float64).copy(), np.asarray(t1_lo, dtype=np.float64).copy())
        self.base_t_hi = (np.asarray(t0_hi, dtype=np.float64).copy(), np.asarray(t1_hi, dtype=np.float64).copy())
        self.t_lo = [self.base_t_lo[0].copy(), self.base_t_lo[1].copy()]
        self.t_hi = [self.base_t_hi[0].copy(), self.base_t_hi[1].copy()]
        self.tier = tier
        self.h = _make_highs(2.0)
        self.h.setOptionValue("presolve", "off")

        lb = np.empty(N_VARS, dtype=np.float64)
        ub = np.empty(N_VARS, dtype=np.float64)
        lb[0:5] = [0.0, 0.0, -1.0, 0.0, 0.0]
        ub[0:5] = [1.0, 1.0, 1.0, 1.0, 1.0]
        for a in range(2):
            for z in range(2):
                for h_i in range(3):
                    idx = _iT(a, z, h_i)
                    lb[idx] = float(self.t_lo[a][z, h_i])
                    ub[idx] = float(self.t_hi[a][z, h_i])
        for a in range(2):
            for h_i in range(3):
                lb[_iq(a, h_i)], ub[_iq(a, h_i)] = 0.0, 1.0
                lb[_iu0(a, h_i)], ub[_iu0(a, h_i)] = 0.0, 1.0
                lb[_im(a, h_i)], ub[_im(a, h_i)] = min(0.0, self.ly), max(0.0, self.uy)
            lb[_im1(a)], ub[_im1(a)] = min(0.0, self.ly), max(0.0, self.uy)
            lb[_im0(a)], ub[_im0(a)] = min(0.0, self.ly), max(0.0, self.uy)
            for z in range(2):
                lb[_imu(a, z)], ub[_imu(a, z)] = self.ly, self.uy
                lb[_iw(a, z)], ub[_iw(a, z)] = -kHighsInf, kHighsInf

        c_zero = np.zeros(N_VARS, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float64)
        self.h.addCols(N_VARS, c_zero, lb, ub, 0, np.zeros(N_VARS + 1, dtype=np.int32), empty_i, empty_f)

        rows = []
        # Static linear constraints
        rows.append(({IDX_D: 1.0, IDX_PI1: -1.0, IDX_PI0: 1.0}, 0.0, 0.0))
        rows.append(({IDX_OM0: 1.0, IDX_PI0: 1.0}, 1.0, 1.0))
        rows.append(({IDX_OM1: 1.0, IDX_PI1: 1.0}, 1.0, 1.0))
        for a in range(2):
            for z in range(2):
                rows.append(({_iT(a, z, 0): 1.0, _iT(a, z, 1): 1.0, _iT(a, z, 2): 1.0}, 1.0, 1.0))
            rows.append(({_iT(a, 0, 0): 1.0, _iT(a, 1, 0): -1.0}, 0.0, np.inf))
        for z in range(2):
            for h_i in range(3):
                if tier in ("Tier 1", "Tier 2") or h_i == 0:
                    rows.append(({_iT(1, z, h_i): 1.0, _iT(0, z, h_i): -1.0}, -delta, delta))

        pi_idx = (IDX_PI0, IDX_PI1)
        self.row_m0_sum = [0, 0]
        self.row_qu_sum = [[0, 0, 0], [0, 0, 0]]
        self.row_tail_lo = [[[] for _ in range(3)] for _ in range(2)]
        self.row_tail_hi = [[[] for _ in range(3)] for _ in range(2)]
        self.row_mts = []  # (row_idx, a, h_i, k_i)

        for a in range(2):
            rows.append(({_iq(a, 0): 1.0, _iq(a, 1): 1.0, _iq(a, 2): 1.0, pi_idx[a]: -1.0}, 0.0, 0.0))
            rows.append(({_im1(a): 1.0, _im(a, 0): -1.0, _im(a, 1): -1.0, _im(a, 2): -1.0}, 0.0, 0.0))
            self.row_m0_sum[a] = len(rows)
            rows.append(({_im0(a): 1.0, _im1(a): 1.0}, 0.0, 0.0))
            for h_i in range(3):
                self.row_qu_sum[a][h_i] = len(rows)
                rows.append(({_iq(a, h_i): 1.0, _iu0(a, h_i): 1.0}, 0.0, 0.0))
                # Pre-allocate K_INIT_CUTS lower + K_INIT_CUTS upper tail cut slots
                for _ in range(self.K_INIT_CUTS):
                    self.row_tail_lo[a][h_i].append(len(rows))
                    rows.append(({_im(a, h_i): 1.0, _iq(a, h_i): -1.0}, -kHighsInf, kHighsInf))
                for _ in range(self.K_INIT_CUTS):
                    self.row_tail_hi[a][h_i].append(len(rows))
                    rows.append(({_im(a, h_i): 1.0, _iq(a, h_i): -1.0}, -kHighsInf, kHighsInf))
            if tier == "Tier 2":
                for h_i, k_i in ((0, 1), (1, 2), (0, 2)):
                    ridx = len(rows)
                    rows.append(({_iq(a, h_i): 1.0, _iq(a, k_i): -1.0}, -kHighsInf, kHighsInf))
                    self.row_mts.append((ridx, a, h_i, k_i))

        # Dynamic McCormick rows: 20 bilinear products x 4 planes = 80 dynamic rows
        self.mcc_specs = []
        om_idx = (IDX_OM0, IDX_OM1)
        for a in range(2):
            for h_i in range(3):
                self._register_mcc(rows, pi_idx[a], _iT(a, 0, h_i), _iq(a, h_i), ("piT", a, 0, h_i))
                self._register_mcc(rows, om_idx[a], _iT(a, 1, h_i), _iu0(a, h_i), ("omT", a, 1, h_i))
            self._register_mcc(rows, pi_idx[a], _imu(a, 0), _im1(a), ("pimu", a, 0))
            self._register_mcc(rows, om_idx[a], _imu(a, 1), _im0(a), ("ommu", a, 1))
            self._register_mcc(rows, IDX_D, _imu(a, 0), _iw(a, 0), ("dmu", a, 0))
            self._register_mcc(rows, IDX_D, _imu(a, 1), _iw(a, 1), ("dmu", a, 1))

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
        self.base_num_rows = len(rows)
        self._c_kitagawa = np.zeros(N_VARS, dtype=np.float64)
        self._c_kitagawa[_iw(1, 0)] = 0.5
        self._c_kitagawa[_iw(1, 1)] = -0.5
        self._c_kitagawa[_iw(0, 0)] = 0.5
        self._c_kitagawa[_iw(0, 1)] = -0.5
        self._all_cols = np.arange(N_VARS, dtype=np.int32)
        self._cur_obj_mode = None
        # Also create ONE reusable 24-var fixed-pi HiGHS model per replicate (eliminates 500x rebuild!)
        self._fixed_h = None
        self._fixed_pi_specs = None
        self._fixed_row_u_rhs = None
        self._fixed_row_tail_lo = None
        self._fixed_row_tail_hi = None
        self._fixed_row_mts = None
        self._fixed_base_rows = 0
        self._fixed_cols = np.arange(24, dtype=np.int32)
        self._delta = float(delta)
        self._last_col_b = {}
        self._last_mcc_b = [None] * len(self.mcc_specs)

    def ensure_fixed_pi_model(self):
        if self._fixed_h is not None:
            return self._fixed_h
        fh = _make_highs(2.0)
        fh.setOptionValue("presolve", "off")
        flb = np.empty(24, dtype=np.float64)
        fub = np.empty(24, dtype=np.float64)
        for z in range(2):
            for h_i in range(3):
                flb[z * 3 + h_i], fub[z * 3 + h_i] = float(self.base_t_lo[0][z, h_i]), float(self.base_t_hi[0][z, h_i])
                flb[6 + z * 3 + h_i], fub[6 + z * 3 + h_i] = float(self.base_t_lo[1][z, h_i]), float(self.base_t_hi[1][z, h_i])
        for a in range(2):
            for h_i in range(3):
                flb[12 + a * 3 + h_i], fub[12 + a * 3 + h_i] = 0.0, 1.0
                flb[18 + a * 3 + h_i], fub[18 + a * 3 + h_i] = min(0.0, self.ly), max(0.0, self.uy)
        fh.addCols(24, np.zeros(24), flb, fub, 0, np.zeros(25, np.int32), np.empty(0, np.int32), np.empty(0))
        frows = []
        for a, base in ((0, 0), (1, 6)):
            for z in range(2):
                frows.append(({base + z * 3: 1.0, base + z * 3 + 1: 1.0, base + z * 3 + 2: 1.0}, 1.0, 1.0))
            frows.append(({base: 1.0, base + 3: -1.0}, 0.0, np.inf))
        for z in range(2):
            for h_i in range(3):
                if self.tier in ("Tier 1", "Tier 2") or h_i == 0:
                    frows.append(({6 + z * 3 + h_i: 1.0, z * 3 + h_i: -1.0}, -self._delta, self._delta))
        pi_row_specs = []
        u_rhs_rows = [[0, 0, 0], [0, 0, 0]]
        f_tail_lo = [[[] for _ in range(3)] for _ in range(2)]
        f_tail_hi = [[[] for _ in range(3)] for _ in range(2)]
        f_mts = []
        for a in range(2):
            base = 6 * a
            for h_i in range(3):
                qi = 12 + a * 3 + h_i
                mi = 18 + a * 3 + h_i
                r_q = len(frows)
                frows.append(({qi: 1.0, base + h_i: -0.5}, 0.0, 0.0))
                r_u = len(frows)
                frows.append(({qi: 1.0, base + 3 + h_i: 0.5}, 0.0, 0.0))
                pi_row_specs.append((a, r_q, base + h_i, r_u, base + 3 + h_i))
                u_rhs_rows[a][h_i] = r_u
                for _ in range(self.K_INIT_CUTS):
                    f_tail_lo[a][h_i].append(len(frows))
                    frows.append(({mi: 1.0, qi: -1.0}, -kHighsInf, kHighsInf))
                for _ in range(self.K_INIT_CUTS):
                    f_tail_hi[a][h_i].append(len(frows))
                    frows.append(({mi: 1.0, qi: -1.0}, -kHighsInf, kHighsInf))
            if self.tier == "Tier 2":
                for h_i, k_i in ((0, 1), (1, 2), (0, 2)):
                    ridx = len(frows)
                    frows.append(({12 + a * 3 + h_i: 1.0, 12 + a * 3 + k_i: -1.0}, -kHighsInf, kHighsInf))
                    f_mts.append((ridx, a, h_i, k_i))
        starts, indices, values, rlo, rhi = [0], [], [], [], []
        for terms, lo, hi in frows:
            for col, val in terms.items():
                indices.append(int(col))
                values.append(float(val))
            starts.append(len(indices))
            rlo.append(-kHighsInf if lo == -np.inf else float(lo))
            rhi.append(kHighsInf if hi == np.inf else float(hi))
        fh.addRows(len(frows), np.asarray(rlo), np.asarray(rhi), len(indices),
                   np.asarray(starts, np.int32), np.asarray(indices, np.int32), np.asarray(values))
        self._fixed_h = fh
        self._fixed_pi_specs = pi_row_specs
        self._fixed_row_u_rhs = u_rhs_rows
        self._fixed_row_tail_lo = f_tail_lo
        self._fixed_row_tail_hi = f_tail_hi
        self._fixed_row_mts = f_mts
        self._fixed_base_rows = len(frows)
        return fh

    def sync_fixed_pi_draw(self, r, cuts):
        """Update the reusable 24-var fixed-pi model in-place for the current draw."""
        fh = self._fixed_h
        if fh is None:
            return
        cur_rows = fh.getNumRow()
        if cur_rows > self._fixed_base_rows:
            del_idx = np.arange(self._fixed_base_rows, cur_rows, dtype=np.int32)
            fh.deleteRows(len(del_idx), del_idx)
        for a in range(2):
            for h_i in range(3):
                rh = float(r[a, h_i])
                qi = 12 + a * 3 + h_i
                mi = 18 + a * 3 + h_i
                fh.changeColBounds(qi, 0.0, rh)
                if rh <= 0.0:
                    fh.changeColBounds(mi, 0.0, 0.0)
                else:
                    fh.changeColBounds(mi, rh * self.ly, rh * self.uy)
                fh.changeRowBounds(self._fixed_row_u_rhs[a][h_i], rh, rh)
                lo_cuts = cuts[a][h_i]["lower"]
                hi_cuts = cuts[a][h_i]["upper"]
                for idx_c, ridx in enumerate(self._fixed_row_tail_lo[a][h_i]):
                    if rh > 0.0 and idx_c < len(lo_cuts):
                        slope, intercept = lo_cuts[idx_c]
                        fh.changeCoeff(ridx, qi, -float(slope))
                        fh.changeRowBounds(ridx, float(intercept), kHighsInf)
                    else:
                        fh.changeRowBounds(ridx, -kHighsInf, kHighsInf)
                for idx_c, ridx in enumerate(self._fixed_row_tail_hi[a][h_i]):
                    if rh > 0.0 and idx_c < len(hi_cuts):
                        slope, intercept = hi_cuts[idx_c]
                        fh.changeCoeff(ridx, qi, -float(slope))
                        fh.changeRowBounds(ridx, -kHighsInf, float(intercept))
                    else:
                        fh.changeRowBounds(ridx, -kHighsInf, kHighsInf)
        for ridx, a, h_i, k_i in self._fixed_row_mts:
            if r[a, h_i] > 0.0 and r[a, k_i] > 0.0:
                fh.changeCoeff(ridx, 12 + a * 3 + h_i, float(r[a, k_i]))
                fh.changeCoeff(ridx, 12 + a * 3 + k_i, -float(r[a, h_i]))
                fh.changeRowBounds(ridx, 0.0, kHighsInf)
            else:
                fh.changeRowBounds(ridx, -kHighsInf, kHighsInf)

    def _set_col_bounds(self, col, lo, hi):
        lo = float(lo)
        hi = float(hi)
        prev = self._last_col_b.get(col)
        if prev is not None and abs(prev[0] - lo) <= 1e-13 and abs(prev[1] - hi) <= 1e-13:
            return
        self._last_col_b[col] = (lo, hi)
        self.h.changeColBounds(col, lo, hi)

    def load_draw(self, r, M, cuts):
        """Reset any lazy cuts & tightened T bounds from previous draw and update r, M, MTS, and initial tail cuts in-place."""
        h = self.h
        self._last_col_b.clear()
        self._last_mcc_b = [None] * len(self.mcc_specs)
        cur_rows = h.getNumRow()
        if cur_rows > self.base_num_rows:
            del_idx = np.arange(self.base_num_rows, cur_rows, dtype=np.int32)
            h.deleteRows(len(del_idx), del_idx)
        for a in range(2):
            self.t_lo[a][:] = self.base_t_lo[a]
            self.t_hi[a][:] = self.base_t_hi[a]
            for z in range(2):
                for h_i in range(3):
                    h.changeColBounds(_iT(a, z, h_i), float(self.t_lo[a][z, h_i]), float(self.t_hi[a][z, h_i]))
            h.changeRowBounds(self.row_m0_sum[a], float(M[a]), float(M[a]))
            for h_i in range(3):
                rh = float(r[a, h_i])
                h.changeColBounds(_iq(a, h_i), 0.0, rh)
                h.changeColBounds(_iu0(a, h_i), 0.0, rh)
                if rh <= 0.0:
                    h.changeColBounds(_im(a, h_i), 0.0, 0.0)
                else:
                    h.changeColBounds(_im(a, h_i), rh * self.ly, rh * self.uy)
                h.changeRowBounds(self.row_qu_sum[a][h_i], rh, rh)
                lo_cuts = cuts[a][h_i]["lower"]
                hi_cuts = cuts[a][h_i]["upper"]
                for idx_c, ridx in enumerate(self.row_tail_lo[a][h_i]):
                    if rh > 0.0 and idx_c < len(lo_cuts):
                        slope, intercept = lo_cuts[idx_c]
                        h.changeCoeff(ridx, _iq(a, h_i), -float(slope))
                        h.changeRowBounds(ridx, float(intercept), kHighsInf)
                    else:
                        h.changeRowBounds(ridx, -kHighsInf, kHighsInf)
                for idx_c, ridx in enumerate(self.row_tail_hi[a][h_i]):
                    if rh > 0.0 and idx_c < len(hi_cuts):
                        slope, intercept = hi_cuts[idx_c]
                        h.changeCoeff(ridx, _iq(a, h_i), -float(slope))
                        h.changeRowBounds(ridx, -kHighsInf, float(intercept))
                    else:
                        h.changeRowBounds(ridx, -kHighsInf, kHighsInf)
        for ridx, a, h_i, k_i in self.row_mts:
            if r[a, h_i] > 0.0 and r[a, k_i] > 0.0:
                h.changeCoeff(ridx, _iq(a, h_i), float(r[a, k_i]))
                h.changeCoeff(ridx, _iq(a, k_i), -float(r[a, h_i]))
                h.changeRowBounds(ridx, 0.0, kHighsInf)
            else:
                h.changeRowBounds(ridx, -kHighsInf, kHighsInf)

    def _register_mcc(self, rows, x, y, z, tag):
        r0 = len(rows)
        # Placeholder non-zero coefficients so HiGHS registers sparsity slots
        for _ in range(4):
            rows.append(({z: 1.0, x: -1.0, y: -1.0}, -kHighsInf, kHighsInf))
        self.mcc_specs.append((r0, x, y, z, tag))

    def add_tail_cut(self, a, h_i, slope, intercept, is_upper):
        cols = np.array([_im(a, h_i), _iq(a, h_i)], dtype=np.int32)
        vals = np.array([1.0, -float(slope)], dtype=np.float64)
        if is_upper:
            self.h.addRow(-kHighsInf, float(intercept), 2, cols, vals)
        else:
            self.h.addRow(float(intercept), kHighsInf, 2, cols, vals)

    def set_t_bounds(self, a, z, h_i, lo, hi):
        self.t_lo[a][z, h_i] = float(lo)
        self.t_hi[a][z, h_i] = float(hi)
        self._set_col_bounds(_iT(a, z, h_i), float(lo), float(hi))

    def update_box(self, box, mu_lo=None, mu_hi=None, d_bounds=None, t0_lo=None, t0_hi=None, t1_lo=None, t1_hi=None):
        """Update prevalence box, optional per-node T bounds, and tightened mu_az & d bounds in place (differential)."""
        p0l, p0u, p1l, p1u = box
        d_lo, d_hi = p1l - p0u, p1u - p0l
        if d_bounds is not None:
            cand_lo = max(d_lo, float(d_bounds[0]))
            cand_hi = min(d_hi, float(d_bounds[1]))
            if cand_lo <= cand_hi + 1e-12:
                d_lo, d_hi = min(cand_lo, cand_hi), max(cand_lo, cand_hi)
        if mu_lo is None:
            mu_lo = np.full((2, 2), self.ly, dtype=np.float64)
            mu_hi = np.full((2, 2), self.uy, dtype=np.float64)
        cur_t_lo = (self.t_lo[0] if t0_lo is None else t0_lo, self.t_lo[1] if t1_lo is None else t1_lo)
        cur_t_hi = (self.t_hi[0] if t0_hi is None else t0_hi, self.t_hi[1] if t1_hi is None else t1_hi)

        h = self.h
        set_cb = self._set_col_bounds
        set_cb(IDX_PI0, p0l, p0u)
        set_cb(IDX_PI1, p1l, p1u)
        set_cb(IDX_D, d_lo, d_hi)
        set_cb(IDX_OM0, 1.0 - p0u, 1.0 - p0l)
        set_cb(IDX_OM1, 1.0 - p1u, 1.0 - p1l)
        if t0_lo is not None or t1_lo is not None:
            for a in range(2):
                tl_a = cur_t_lo[a]
                th_a = cur_t_hi[a]
                for z in range(2):
                    for h_i in range(3):
                        set_cb(_iT(a, z, h_i), float(tl_a[z, h_i]), float(th_a[z, h_i]))
        for a in range(2):
            for z in range(2):
                ml, mh = float(mu_lo[a, z]), float(mu_hi[a, z])
                set_cb(_imu(a, z), ml, mh)
                wl = min(d_lo * ml, d_lo * mh, d_hi * ml, d_hi * mh)
                wh = max(d_lo * ml, d_lo * mh, d_hi * ml, d_hi * mh)
                set_cb(_iw(a, z), wl, wh)

        pi_b = ((p0l, p0u), (p1l, p1u))
        om_b = ((1.0 - p0u, 1.0 - p0l), (1.0 - p1u, 1.0 - p1l))
        last_mcc = self._last_mcc_b
        for m_idx, (r0, x, y, _z, tag) in enumerate(self.mcc_specs):
            kind = tag[0]
            if kind == "piT":
                _, a, z, h_i = tag
                xl, xu = pi_b[a]
                yl, yu = float(cur_t_lo[a][z, h_i]), float(cur_t_hi[a][z, h_i])
            elif kind == "omT":
                _, a, z, h_i = tag
                xl, xu = om_b[a]
                yl, yu = float(cur_t_lo[a][z, h_i]), float(cur_t_hi[a][z, h_i])
            elif kind == "pimu":
                _, a, z = tag
                xl, xu = pi_b[a]
                yl, yu = float(mu_lo[a, z]), float(mu_hi[a, z])
            elif kind == "ommu":
                _, a, z = tag
                xl, xu = om_b[a]
                yl, yu = float(mu_lo[a, z]), float(mu_hi[a, z])
            else:  # dmu
                _, a, z = tag
                xl, xu = d_lo, d_hi
                yl, yu = float(mu_lo[a, z]), float(mu_hi[a, z])

            prev = last_mcc[m_idx]
            if (prev is not None and abs(prev[0] - xl) <= 1e-13 and abs(prev[1] - xu) <= 1e-13 and
                    abs(prev[2] - yl) <= 1e-13 and abs(prev[3] - yu) <= 1e-13):
                continue
            last_mcc[m_idx] = (xl, xu, yl, yu)

            # Plane 0: z - yl*x - xl*y >= -xl*yl
            h.changeCoeff(r0, x, -yl)
            h.changeCoeff(r0, y, -xl)
            h.changeRowBounds(r0, -xl * yl, kHighsInf)
            # Plane 1: z - yu*x - xu*y >= -xu*yu
            h.changeCoeff(r0 + 1, x, -yu)
            h.changeCoeff(r0 + 1, y, -xu)
            h.changeRowBounds(r0 + 1, -xu * yu, kHighsInf)
            # Plane 2: z - yl*x - xu*y <= -xu*yl
            h.changeCoeff(r0 + 2, x, -yl)
            h.changeCoeff(r0 + 2, y, -xu)
            h.changeRowBounds(r0 + 2, -kHighsInf, -xu * yl)
            # Plane 3: z - yu*x - xl*y <= -xl*yu
            h.changeCoeff(r0 + 3, x, -yu)
            h.changeCoeff(r0 + 3, y, -xl)
            h.changeRowBounds(r0 + 3, -kHighsInf, -xl * yu)

    def solve_kitagawa(self, maximize, timeout):
        if self._cur_obj_mode != "kitagawa":
            self.h.changeColsCost(N_VARS, self._all_cols, self._c_kitagawa)
            self._cur_obj_mode = "kitagawa"
        self.h.changeObjectiveSense(ObjSense.kMaximize if maximize else ObjSense.kMinimize)
        self.h.setOptionValue("time_limit", self.h.getRunTime() + max(float(timeout), 0.005))
        st = _run_highs_safe(self.h)
        if st != HighsModelStatus.kOptimal:
            return st, None, None
        return st, float(self.h.getInfo().objective_function_value), np.asarray(self.h.getSolution().col_value, dtype=np.float64)

    def solve_single_var(self, col_idx, maximize, timeout):
        c = np.zeros(N_VARS, dtype=np.float64)
        c[col_idx] = 1.0
        self.h.changeColsCost(N_VARS, self._all_cols, c)
        self._cur_obj_mode = ("var", col_idx)
        self.h.changeObjectiveSense(ObjSense.kMaximize if maximize else ObjSense.kMinimize)
        self.h.setOptionValue("time_limit", self.h.getRunTime() + max(float(timeout), 0.005))
        st = _run_highs_safe(self.h)
        if st != HighsModelStatus.kOptimal:
            return st, None
        return st, float(self.h.getInfo().objective_function_value)


def _verify_fixed_pi_primal(q, T0, T1, r, t0_lo, t0_hi, delta, tier, pi0, pi1, eps_pi, tol=1e-8):
    """Strictly check nonlinear primal feasibility before accepting an inner bound."""
    if not (eps_pi - tol <= pi0 <= 1.0 - eps_pi + tol and eps_pi - tol <= pi1 <= 1.0 - eps_pi + tol):
        return False
    if T0.min() < -tol or T1.min() < -tol or T0.max() > 1.0 + tol or T1.max() > 1.0 + tol:
        return False
    if (T0 - t0_lo).min() < -tol or (t0_hi - T0).min() < -tol:
        return False
    if (abs(float(T0[0, 0] + T0[0, 1] + T0[0, 2]) - 1.0) > tol or
            abs(float(T0[1, 0] + T0[1, 1] + T0[1, 2]) - 1.0) > tol or
            abs(float(T1[0, 0] + T1[0, 1] + T1[0, 2]) - 1.0) > tol or
            abs(float(T1[1, 0] + T1[1, 1] + T1[1, 2]) - 1.0) > tol):
        return False
    if T0[0, 0] - T0[1, 0] < -tol or T1[0, 0] - T1[1, 0] < -tol:
        return False
    if tier in ("Tier 1", "Tier 2"):
        if float(np.abs(T1 - T0).max()) > delta + tol:
            return False
    else:
        if max(abs(float(T1[0, 0] - T0[0, 0])), abs(float(T1[1, 0] - T0[1, 0]))) > delta + tol:
            return False
    for a, pi, Ta in ((0, pi0, T0), (1, pi1, T1)):
        om = 1.0 - pi
        for h in range(3):
            qh = float(q[a, h])
            rh = float(r[a, h])
            if qh < -tol or qh > rh + tol:
                return False
            if abs(qh - pi * float(Ta[0, h])) > tol:
                return False
            if abs((rh - qh) - om * float(Ta[1, h])) > tol:
                return False
        if tier == "Tier 2":
            for h, k in ((0, 1), (1, 2), (0, 2)):
                rh, rk = float(r[a, h]), float(r[a, k])
                if rh > 1e-12 and rk > 1e-12:
                    if float(q[a, h]) * rk - float(q[a, k]) * rh < -tol:
                        return False
    return True


def _safe_exact_C_interval(profiles, q, r, M, pi0, pi1):
    """Exact C interval supporting empty tiers (r[a,h] == 0 or profiles[a][h] is None)."""
    d = pi1 - pi0
    if abs(d) < 1e-15:
        return (0.0, 0.0)
    ends = []
    for upper in (False, True):
        m1 = [0.0, 0.0]
        for a in range(2):
            total = 0.0
            for h in range(3):
                if r[a, h] > 0.0 and profiles[a][h] is not None:
                    val, _ = profiles[a][h].eval_max(q[a, h]) if upper else profiles[a][h].eval_min(q[a, h])
                    total += val
            m1[a] = total
        tau0 = (m1[0] - pi0 * M[0]) / (pi0 * (1.0 - pi0))
        tau1 = (m1[1] - pi1 * M[1]) / (pi1 * (1.0 - pi1))
        ends.append(float(d * (tau0 + tau1) / 2.0))
    return (min(ends), max(ends))


def _fixed_pi_exact_bound(profiles, r, M, yb, t0_lo, t0_hi, t1_lo, t1_hi, delta, tier,
                          pi0, pi1, cuts, model, maximize, eps_pi, timeout):
    """Solve exact fixed-(pi0, pi1) LP to obtain certified primal inner bound for C."""
    if not (eps_pi - 1e-12 <= pi0 <= 1.0 - eps_pi + 1e-12 and eps_pi - 1e-12 <= pi1 <= 1.0 - eps_pi + 1e-12):
        return None
    pi0 = float(min(1.0 - eps_pi, max(eps_pi, pi0)))
    pi1 = float(min(1.0 - eps_pi, max(eps_pi, pi1)))
    ly, uy = float(yb[0]), float(yb[1])

    lb = np.empty(24, dtype=np.float64)
    ub = np.empty(24, dtype=np.float64)
    for z in range(2):
        for h in range(3):
            lb[z * 3 + h], ub[z * 3 + h] = float(t0_lo[z, h]), float(t0_hi[z, h])
            lb[6 + z * 3 + h], ub[6 + z * 3 + h] = float(t1_lo[z, h]), float(t1_hi[z, h])
    for a in range(2):
        for h in range(3):
            rh = float(r[a, h])
            lb[12 + a * 3 + h], ub[12 + a * 3 + h] = 0.0, rh
            if rh == 0.0:
                lb[18 + a * 3 + h], ub[18 + a * 3 + h] = 0.0, 0.0
            else:
                lb[18 + a * 3 + h], ub[18 + a * 3 + h] = rh * ly, rh * uy

    rows = []
    for a, base in ((0, 0), (1, 6)):
        for z in range(2):
            rows.append(({base + z * 3: 1.0, base + z * 3 + 1: 1.0, base + z * 3 + 2: 1.0}, 1.0, 1.0))
        rows.append(({base: 1.0, base + 3: -1.0}, 0.0, np.inf))
    for z in range(2):
        for h in range(3):
            if tier in ("Tier 1", "Tier 2") or h == 0:
                rows.append(({6 + z * 3 + h: 1.0, z * 3 + h: -1.0}, -delta, delta))

    for a, pi in ((0, pi0), (1, pi1)):
        base = 6 * a
        for h in range(3):
            rh = float(r[a, h])
            qi = 12 + a * 3 + h
            mi = 18 + a * 3 + h
            rows.append(({qi: 1.0, base + h: -pi}, 0.0, 0.0))
            rows.append(({qi: 1.0, base + 3 + h: 1.0 - pi}, rh, rh))
            if rh > 0.0:
                for slope, intercept in cuts[a][h]["lower"]:
                    rows.append(({mi: 1.0, qi: -slope}, intercept, np.inf))
                for slope, intercept in cuts[a][h]["upper"]:
                    rows.append(({mi: 1.0, qi: -slope}, -np.inf, intercept))
        if tier == "Tier 2":
            for h, k in ((0, 1), (1, 2), (0, 2)):
                if r[a, h] > 0.0 and r[a, k] > 0.0:
                    rows.append(({12 + a * 3 + h: float(r[a, k]), 12 + a * 3 + k: -float(r[a, h])}, 0.0, np.inf))

    d = pi1 - pi0
    c_obj = np.zeros(24, dtype=np.float64)
    if abs(d) > 1e-14:
        c0 = d / (2.0 * pi0 * (1.0 - pi0))
        c1 = d / (2.0 * pi1 * (1.0 - pi1))
        for h in range(3):
            c_obj[18 + h] = c0
            c_obj[21 + h] = c1

    best_val = None
    for _ in range(2):
        st, _, x = _solve_lp(c_obj, lb, ub, rows, maximize=maximize, timeout=timeout)
        if st != HighsModelStatus.kOptimal:
            break
        T0 = x[0:6].reshape(2, 3)
        T1 = x[6:12].reshape(2, 3)
        q = np.clip(x[12:18].reshape(2, 3), 0.0, r)
        if not _verify_fixed_pi_primal(q, T0, T1, r, t0_lo, t0_hi, delta, tier, pi0, pi1, eps_pi):
            break
        c_lo, c_hi = _safe_exact_C_interval(profiles, q, r, M, pi0, pi1)
        cand = c_hi if maximize else c_lo
        if best_val is None or (maximize and cand > best_val) or (not maximize and cand < best_val):
            best_val = cand

        added = False
        for a in range(2):
            for h in range(3):
                if r[a, h] <= 0.0 or profiles[a][h] is None:
                    continue
                qh = float(q[a, h])
                mh = float(x[18 + a * 3 + h])
                fmin, gmin = profiles[a][h].eval_min(qh)
                fmax, gmax = profiles[a][h].eval_max(qh)
                if mh < fmin - 1e-6:
                    b_int = float(fmin - gmin * qh)
                    cuts[a][h]["lower"].append((float(gmin), b_int))
                    model.add_tail_cut(a, h, gmin, b_int, is_upper=False)
                    rows.append(({18 + a * 3 + h: 1.0, 12 + a * 3 + h: -float(gmin)}, b_int, np.inf))
                    added = True
                if mh > fmax + 1e-6:
                    b_int = float(fmax - gmax * qh)
                    cuts[a][h]["upper"].append((float(gmax), b_int))
                    model.add_tail_cut(a, h, gmax, b_int, is_upper=True)
                    rows.append(({18 + a * 3 + h: 1.0, 12 + a * 3 + h: -float(gmax)}, -np.inf, b_int))
                    added = True
        if not added:
            break
    return best_val


def _tolerance(inner, eps_grid):
    scale = abs(float(inner))
    return min(eps_grid, eps_grid * scale) if scale >= 0.05 else eps_grid


def _fbbt_3d(r, pb_in, db_in, t0_lo, t0_hi, t1_lo, t1_hi, delta, tier, eps_pi=0.01, max_iter=10):
    """Exact 0-LP Feasibility-Based Bound Tightening coupling (pi0, pi1, d=pi1-pi0, T0, T1, Tier-2 MTS).

    Strictly sound outer bounds (outward safety margin on every tightened bound).
    Runs in ~0.04 ms pure Python floats at root and every B&B child node!
    """
    pb = [
        max(float(eps_pi), float(pb_in[0])),
        min(float(1.0 - eps_pi), float(pb_in[1])),
        max(float(eps_pi), float(pb_in[2])),
        min(float(1.0 - eps_pi), float(pb_in[3])),
    ]
    if pb[0] > pb[1] + 1e-8 or pb[2] > pb[3] + 1e-8:
        return None
    if pb[0] > pb[1]:
        pb[0] = pb[1] = 0.5 * (pb[0] + pb[1])
    if pb[2] > pb[3]:
        pb[2] = pb[3] = 0.5 * (pb[2] + pb[3])

    dl = max(float(db_in[0]), pb[2] - pb[1])
    du = min(float(db_in[1]), pb[3] - pb[0])
    if dl > du + 1e-8:
        return None
    if dl > du:
        dl = du = 0.5 * (dl + du)

    tl0 = [float(t0_lo[0, 0]), float(t0_lo[0, 1]), float(t0_lo[0, 2]),
           float(t0_lo[1, 0]), float(t0_lo[1, 1]), float(t0_lo[1, 2])]
    th0 = [float(t0_hi[0, 0]), float(t0_hi[0, 1]), float(t0_hi[0, 2]),
           float(t0_hi[1, 0]), float(t0_hi[1, 1]), float(t0_hi[1, 2])]
    tl1 = [float(t1_lo[0, 0]), float(t1_lo[0, 1]), float(t1_lo[0, 2]),
           float(t1_lo[1, 0]), float(t1_lo[1, 1]), float(t1_lo[1, 2])]
    th1 = [float(t1_hi[0, 0]), float(t1_hi[0, 1]), float(t1_hi[0, 2]),
           float(t1_hi[1, 0]), float(t1_hi[1, 1]), float(t1_hi[1, 2])]
    rv = (
        (float(r[0, 0]), float(r[0, 1]), float(r[0, 2])),
        (float(r[1, 0]), float(r[1, 1]), float(r[1, 2])),
    )
    tl_a = (tl0, tl1)
    th_a = (th0, th1)
    cols = (0, 1, 2) if tier in ("Tier 1", "Tier 2") else (0,)
    is_t2 = (tier == "Tier 2")
    eps = 1e-11
    eps_mts = 1e-9

    for _ in range(max_iter):
        changed = False
        # 1. Propagate d = pi1 - pi0
        n_dl = pb[2] - pb[1] - eps
        n_du = pb[3] - pb[0] + eps
        if n_dl > dl + 1e-9:
            dl = n_dl
            changed = True
        if n_du < du - 1e-9:
            du = n_du
            changed = True
        if dl > du + 1e-8:
            return None
        if dl > du:
            dl = du = 0.5 * (dl + du)

        for idx_lo, idx_hi, cand_lo, cand_hi in (
            (2, 3, pb[0] + dl - eps, pb[1] + du + eps),
            (0, 1, pb[2] - du - eps, pb[3] - dl + eps),
        ):
            if cand_lo > pb[idx_lo] + 1e-9:
                pb[idx_lo] = cand_lo
                changed = True
            if cand_hi < pb[idx_hi] - 1e-9:
                pb[idx_hi] = cand_hi
                changed = True
            if pb[idx_lo] > pb[idx_hi] + 1e-8:
                return None
            if pb[idx_lo] > pb[idx_hi]:
                pb[idx_lo] = pb[idx_hi] = 0.5 * (pb[idx_lo] + pb[idx_hi])

        # 2. Propagate r[a,h] = pi_a*T_a[0,h] + (1-pi_a)*T_a[1,h], simplex, J>=0, and Tier-2 MTS
        for a in (0, 1):
            tl, th = tl_a[a], th_a[a]
            ra = rv[a]
            for h in range(3):
                d_min = tl[h] - th[3 + h]
                d_max = th[h] - tl[3 + h]
                rh = ra[h]
                if d_min > 1e-5:
                    lo_n = (rh - th[3 + h]) / d_max - eps
                    hi_n = (rh - tl[3 + h]) / d_min + eps
                    if lo_n > pb[2 * a] + 1e-9:
                        pb[2 * a] = lo_n
                        changed = True
                    if hi_n < pb[2 * a + 1] - 1e-9:
                        pb[2 * a + 1] = hi_n
                        changed = True
                elif d_max < -1e-5:
                    e_min = -d_max
                    e_max = -d_min
                    lo_n = (tl[3 + h] - rh) / e_max - eps
                    hi_n = (th[3 + h] - rh) / e_min + eps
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

            pl, pu = pb[2 * a], pb[2 * a + 1]
            ol, ou = 1.0 - pu, 1.0 - pl
            for h in range(3):
                rh = ra[h]
                num_lo = rh - ou * th[3 + h]
                num_hi = rh - ol * tl[3 + h]
                lo1 = num_lo / (pu if num_lo >= 0.0 else pl) - eps
                hi1 = num_hi / (pl if num_hi >= 0.0 else pu) + eps
                if lo1 > tl[h] + 1e-9:
                    tl[h] = lo1
                    changed = True
                if hi1 < th[h] - 1e-9:
                    th[h] = hi1
                    changed = True
                num_lo0 = rh - pu * th[h]
                num_hi0 = rh - pl * tl[h]
                lo0 = num_lo0 / (ou if num_lo0 >= 0.0 else ol) - eps
                hi0 = num_hi0 / (ol if num_hi0 >= 0.0 else ou) + eps
                if lo0 > tl[3 + h] + 1e-9:
                    tl[3 + h] = lo0
                    changed = True
                if hi0 < th[3 + h] - 1e-9:
                    th[3 + h] = hi0
                    changed = True

            if is_t2:
                for h_i, k_i in ((0, 1), (1, 2), (0, 2)):
                    rh_i, rk_i = ra[h_i], ra[k_i]
                    if rh_i > 1e-12 and rk_i > 1e-12:
                        lo_h = tl[k_i] * (rh_i / rk_i) - eps_mts
                        hi_k = th[h_i] * (rk_i / rh_i) + eps_mts
                        if lo_h > tl[h_i] + 1e-9:
                            tl[h_i] = lo_h
                            changed = True
                        if hi_k < th[k_i] - 1e-9:
                            th[k_i] = hi_k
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

    # Final d sync
    dl = max(dl, pb[2] - pb[1])
    du = min(du, pb[3] - pb[0])
    if dl > du + 1e-8:
        return None
    if dl > du:
        dl = du = 0.5 * (dl + du)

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

    return (
        (pb[0], pb[1], pb[2], pb[3]),
        (dl, du),
        np.array([[tl0[0], tl0[1], tl0[2]], [tl0[3], tl0[4], tl0[5]]], dtype=np.float64),
        np.array([[th0[0], th0[1], th0[2]], [th0[3], th0[4], th0[5]]], dtype=np.float64),
        np.array([[tl1[0], tl1[1], tl1[2]], [tl1[3], tl1[4], tl1[5]]], dtype=np.float64),
        np.array([[th1[0], th1[1], th1[2]], [th1[3], th1[4], th1[5]]], dtype=np.float64),
    )


def _fbbt_fixed_r(r, t0_lo, t0_hi, t1_lo, t1_hi, delta, tier, eps_pi=0.01, max_iter=15):
    """Backward-compatible wrapper around _fbbt_3d starting from full prevalence box."""
    res = _fbbt_3d(
        r,
        (eps_pi, 1.0 - eps_pi, eps_pi, 1.0 - eps_pi),
        (-(1.0 - 2.0 * eps_pi), 1.0 - 2.0 * eps_pi),
        t0_lo, t0_hi, t1_lo, t1_hi, delta, tier, eps_pi=eps_pi, max_iter=max_iter,
    )
    if res is None:
        return None
    pb, _db, a0, b0, a1, b1 = res
    return list(pb), a0, b0, a1, b1


def _build_arm_profiles(profiles):
    """Build pooled exact arm-level TailProfiles (union of the 3 tiers) for monotone mean bounds."""
    arm_profs = [None, None]
    for a in range(2):
        ys = [profiles[a][h].y for h in range(3) if profiles[a][h] is not None and profiles[a][h].r > 0.0]
        ps = [profiles[a][h].p for h in range(3) if profiles[a][h] is not None and profiles[a][h].r > 0.0]
        if ys:
            arm_profs[a] = TailProfile(np.concatenate(ys), np.concatenate(ps), presorted=False)
    return arm_profs


def _apply_monotone_arm_bounds(arm_profiles, pb, ly, uy, mlo, mhi):
    """Exact 0-LP Monotone Arm-Tail Theorem:
    For any 0 <= q <= p_a of mass pi_a >= pl, E_q[Y|Z=1] in [F_arm_min(pl)/pl, F_arm_max(pl)/pl];
    symmetrically for q^0 = p_a - q of mass 1-pi_a >= ol = 1-pu."""
    for a in range(2):
        ap = arm_profiles[a]
        if ap is None or ap.r <= 1e-12:
            continue
        pl, pu = pb[2 * a], pb[2 * a + 1]
        ol = 1.0 - pu
        q1 = min(pl, ap.r)
        if q1 > 1e-12:
            lo1 = max(ly, ap.eval_min(q1)[0] / q1 - 1e-6)
            hi1 = min(uy, ap.eval_max(q1)[0] / q1 + 1e-6)
            if lo1 <= hi1:
                if lo1 > mlo[a, 0]:
                    mlo[a, 0] = lo1
                if hi1 < mhi[a, 0]:
                    mhi[a, 0] = hi1
        q0 = min(ol, ap.r)
        if q0 > 1e-12:
            lo0 = max(ly, ap.eval_min(q0)[0] / q0 - 1e-6)
            hi0 = min(uy, ap.eval_max(q0)[0] / q0 + 1e-6)
            if lo0 <= hi0:
                if lo0 > mlo[a, 1]:
                    mlo[a, 1] = lo0
                if hi0 < mhi[a, 1]:
                    mhi[a, 1] = hi0


def _analytic_mu_bounds(profiles, r, M, pb, t0_lo, t0_hi, t1_lo, t1_hi, ly, uy, parent_lo=None, parent_hi=None, arm_profiles=None):
    """Zero-LP sound child mu[a,z] bounds via TailProfile min/max + Monotone Arm-Tail Theorem."""
    mlo = np.full((2, 2), ly, dtype=np.float64) if parent_lo is None else parent_lo.copy()
    mhi = np.full((2, 2), uy, dtype=np.float64) if parent_hi is None else parent_hi.copy()
    if arm_profiles is not None:
        _apply_monotone_arm_bounds(arm_profiles, pb, ly, uy, mlo, mhi)
    for a, tl, th in ((0, t0_lo, t0_hi), (1, t1_lo, t1_hi)):
        pl, pu = pb[2 * a], pb[2 * a + 1]
        ol, ou = 1.0 - pu, 1.0 - pl
        ql = [0.0, 0.0, 0.0]
        qh = [0.0, 0.0, 0.0]
        for h_i in range(3):
            rh = float(r[a, h_i])
            if rh <= 0.0 or profiles[a][h_i] is None:
                continue
            lo_q = max(0.0, pl * float(tl[0, h_i]) - 1e-9, rh - ou * float(th[1, h_i]) - 1e-9)
            hi_q = min(rh, pu * float(th[0, h_i]) + 1e-9, rh - ol * float(tl[1, h_i]) + 1e-9)
            if lo_q > hi_q:
                lo_q, hi_q = 0.0, rh
            ql[h_i], qh[h_i] = lo_q, hi_q
        # Couple via sum_h q[a,h] = pi_a
        s_lo = ql[0] + ql[1] + ql[2]
        s_hi = qh[0] + qh[1] + qh[2]
        m1_lo = 0.0
        m1_hi = 0.0
        for h_i in range(3):
            rh = float(r[a, h_i])
            if rh <= 0.0 or profiles[a][h_i] is None:
                continue
            lo_q = max(ql[h_i], pl - (s_hi - qh[h_i]) - 1e-9)
            hi_q = min(qh[h_i], pu - (s_lo - ql[h_i]) + 1e-9)
            if lo_q > hi_q:
                lo_q, hi_q = ql[h_i], qh[h_i]
            lo_q = max(0.0, min(rh, lo_q))
            hi_q = max(lo_q, min(rh, hi_q))
            m1_lo += profiles[a][h_i].min_on_interval(lo_q, hi_q)
            m1_hi += profiles[a][h_i].max_on_interval(lo_q, hi_q)
        m1_lo -= 1e-6
        m1_hi += 1e-6
        c1 = (m1_lo / pl, m1_lo / pu, m1_hi / pl, m1_hi / pu)
        n_lo1 = max(ly, min(c1) - 1e-6)
        n_hi1 = min(uy, max(c1) + 1e-6)
        if n_lo1 <= n_hi1:
            if n_lo1 > mlo[a, 0]:
                mlo[a, 0] = n_lo1
            if n_hi1 < mhi[a, 0]:
                mhi[a, 0] = n_hi1
        m0_lo = float(M[a]) - m1_hi
        m0_hi = float(M[a]) - m1_lo
        c0 = (m0_lo / ol, m0_lo / ou, m0_hi / ol, m0_hi / ou)
        n_lo0 = max(ly, min(c0) - 1e-6)
        n_hi0 = min(uy, max(c0) + 1e-6)
        if n_lo0 <= n_hi0:
            if n_lo0 > mlo[a, 1]:
                mlo[a, 1] = n_lo0
            if n_hi0 < mhi[a, 1]:
                mhi[a, 1] = n_hi0
        for z in (0, 1):
            if mlo[a, z] > mhi[a, z]:
                mlo[a, z] = ly if parent_lo is None else float(parent_lo[a, z])
                mhi[a, z] = uy if parent_hi is None else float(parent_hi[a, z])
    return mlo, mhi


def certify_fixed_p_endpoints(
    profiles,
    r_2x3,
    M_2,
    y_bounds,
    theta_b_lo,
    theta_b_hi,
    delta,
    tier="Tier 1",
    eps_grid=0.01,
    eps_pi=0.01,
    node_timeout=2.0,
    deadline=None,
    seed_witness=None,
    reusable_model=None,
    tight_obbt=False,
) -> dict:
    """Certified global 3D (pi0, pi1, d=pi1-pi0) prevalence B&B endpoints [L, U] for symmetric Kitagawa C."""
    t_start = time.perf_counter()
    r = np.asarray(r_2x3, dtype=np.float64)
    M = np.asarray(M_2, dtype=np.float64)
    t0_lo = np.asarray(theta_b_lo, dtype=np.float64)
    t0_hi = np.asarray(theta_b_hi, dtype=np.float64)
    delta = float(delta)
    if r.shape != (2, 3) or M.shape != (2,) or t0_lo.shape != (2, 3) or t0_hi.shape != (2, 3):
        raise ValueError("Invalid input array shapes")
    if tier not in ("Tier 0", "Tier 1", "Tier 2") or np.any(r < -1e-12) or np.any(t0_lo > t0_hi + 1e-12):
        raise ValueError("Invalid tier, margins, or bridge box bounds")
    r = np.maximum(r, 0.0)
    t1_lo = np.maximum(0.0, t0_lo - delta)
    t1_hi = np.minimum(1.0, t0_hi + delta)
    if tier == "Tier 0":
        t1_lo[:, 1:] = 0.0
        t1_hi[:, 1:] = 1.0

    # 1. Exact 0-LP FBBT FIRST (~0.04 ms!) so we get the tight feasible [q_lo, q_hi] interval per tier
    #    BEFORE generating the 5 globally-valid tangent cuts!
    fbbt = _fbbt_3d(
        r,
        (eps_pi, 1.0 - eps_pi, eps_pi, 1.0 - eps_pi),
        (-(1.0 - 2.0 * eps_pi), 1.0 - 2.0 * eps_pi),
        t0_lo, t0_hi, t1_lo, t1_hi, delta, tier, eps_pi=eps_pi, max_iter=15,
    )
    if fbbt is None:
        return {
            "status": "INFEASIBLE", "L": np.nan, "U": np.nan,
            "L_inner": np.nan, "U_inner": np.nan,
            "gap_L": np.nan, "gap_U": np.nan,
            "nodes_L": 0, "nodes_U": 0,
            "elapsed_s": time.perf_counter() - t_start,
        }
    box_t, db_t, ft0l, ft0h, ft1l, ft1h = fbbt
    box = list(box_t)
    ft_lo = (ft0l, ft1l)
    ft_hi = (ft0h, ft1h)

    cuts = [[None, None, None], [None, None, None]]
    for a in range(2):
        pl, pu = box[2 * a], box[2 * a + 1]
        for h in range(3):
            rh = float(r[a, h])
            if rh <= 0.0 or profiles[a][h] is None:
                cuts[a][h] = {"lower": [], "upper": []}
            else:
                ql = max(0.0, pl * float(ft_lo[a][0, h]), rh - (1.0 - pl) * float(ft_hi[a][1, h]))
                qh = min(rh, pu * float(ft_hi[a][0, h]), rh - (1.0 - pu) * float(ft_lo[a][1, h]))
                if ql > qh + 1e-12:
                    ql, qh = 0.0, rh
                else:
                    ql, qh = min(ql, qh), max(ql, qh)
                cuts[a][h] = profiles[a][h].tangent_cuts(_ReusableNodeRelaxation.K_INIT_CUTS, q_lo=ql, q_hi=qh)

    if reusable_model is None:
        model = _ReusableNodeRelaxation(y_bounds, t0_lo, t0_hi, t1_lo, t1_hi, delta, tier)
    else:
        model = reusable_model
    model.load_draw(r, M, cuts)
    for a, ftl, fth in ((0, ft0l, ft0h), (1, ft1l, ft1h)):
        for z in range(2):
            for h_i in range(3):
                model.set_t_bounds(a, z, h_i, float(ftl[z, h_i]), float(fth[z, h_i]))
    ly, uy = float(y_bounds[0]), float(y_bounds[1])
    arm_profiles = _build_arm_profiles(profiles)

    # Instant zero-LP certified seed incumbent from projection/feasibility witness
    seed_L, seed_U = None, None
    if seed_witness is not None:
        sp0 = float(seed_witness["pi0"])
        sp1 = float(seed_witness["pi1"])
        sT0 = np.asarray(seed_witness["T0"], dtype=np.float64)
        sT1 = np.asarray(seed_witness["T1"], dtype=np.float64)
        sq = np.clip(np.vstack((sp0 * sT0[0], sp1 * sT1[0])), 0.0, r)
        if _verify_fixed_pi_primal(sq, sT0, sT1, r, t0_lo, t0_hi, delta, tier, sp0, sp1, eps_pi, tol=1e-7):
            seed_L, seed_U = _safe_exact_C_interval(profiles, sq, r, M, sp0, sp1)

    def _rem_time():
        if deadline is None:
            return node_timeout
        return min(node_timeout, max(0.0, deadline - time.perf_counter()))

    mu_lo = np.full((2, 2), ly, dtype=np.float64)
    mu_hi = np.full((2, 2), uy, dtype=np.float64)

    def _compute_d_and_mu_bounds(cur_box, cur_db, cur_t0l, cur_t0h, cur_t1l, cur_t1h, tighten_d=True):
        model.update_box(cur_box, mu_lo, mu_hi, d_bounds=cur_db,
                         t0_lo=cur_t0l, t0_hi=cur_t0h, t1_lo=cur_t1l, t1_hi=cur_t1h)
        d_b = [max(cur_db[0], cur_box[2] - cur_box[1]), min(cur_db[1], cur_box[3] - cur_box[0])]
        if tighten_d:
            rem_d = _rem_time()
            if rem_d > 1e-4:
                st_dl, v_dl = model.solve_single_var(IDX_D, False, rem_d)
                if st_dl == HighsModelStatus.kInfeasible:
                    return None, None, None
                st_du, v_du = model.solve_single_var(IDX_D, True, _rem_time())
                if st_dl == HighsModelStatus.kOptimal:
                    d_b[0] = max(d_b[0], v_dl - 1e-7)
                if st_du == HighsModelStatus.kOptimal:
                    d_b[1] = min(d_b[1], v_du + 1e-7)
                if d_b[0] > d_b[1] + 1e-8:
                    return None, None, None
        d_bt = (min(d_b[0], d_b[1]), max(d_b[0], d_b[1]))
        mlo = np.full((2, 2), ly, dtype=np.float64)
        mhi = np.full((2, 2), uy, dtype=np.float64)
        for a in range(2):
            rem = _rem_time()
            if rem <= 1e-4:
                break
            st_lo, m1_lo = model.solve_single_var(_im1(a), False, rem)
            if st_lo == HighsModelStatus.kInfeasible:
                return None, None, None
            st_hi, m1_hi = model.solve_single_var(_im1(a), True, _rem_time())
            if st_lo == HighsModelStatus.kOptimal and st_hi == HighsModelStatus.kOptimal:
                m1_lo_s = m1_lo - 1e-6
                m1_hi_s = m1_hi + 1e-6
                pl, pu = cur_box[2 * a], cur_box[2 * a + 1]
                cands1 = (m1_lo_s / pl, m1_lo_s / pu, m1_hi_s / pl, m1_hi_s / pu)
                mlo[a, 0] = max(ly, min(cands1) - 1e-6)
                mhi[a, 0] = min(uy, max(cands1) + 1e-6)
                m0_lo_s = float(M[a]) - m1_hi_s
                m0_hi_s = float(M[a]) - m1_lo_s
                ol, ou = 1.0 - pu, 1.0 - pl
                cands0 = (m0_lo_s / ol, m0_lo_s / ou, m0_hi_s / ol, m0_hi_s / ou)
                mlo[a, 1] = max(ly, min(cands0) - 1e-6)
                mhi[a, 1] = min(uy, max(cands0) + 1e-6)
                if mlo[a, 0] > mhi[a, 0]:
                    mlo[a, 0], mhi[a, 0] = ly, uy
                if mlo[a, 1] > mhi[a, 1]:
                    mlo[a, 1], mhi[a, 1] = ly, uy
        _apply_monotone_arm_bounds(arm_profiles, cur_box, ly, uy, mlo, mhi)
        return d_bt, mlo, mhi

    # Tighten coupled (pi0, pi1) via 4 warm-started LPs if FBBT box width > 0.025
    if (box[1] - box[0] > 0.025) or (box[3] - box[2] > 0.025):
        model.update_box(box, mu_lo, mu_hi, d_bounds=db_t, t0_lo=ft0l, t0_hi=ft0h, t1_lo=ft1l, t1_hi=ft1h)
        for a in (0, 1):
            for is_max in (False, True):
                rem = _rem_time()
                if rem <= 1e-4:
                    return {
                        "status": "UNRESOLVED", "L": np.nan, "U": np.nan,
                        "L_inner": np.nan, "U_inner": np.nan,
                        "gap_L": np.nan, "gap_U": np.nan,
                        "nodes_L": 0, "nodes_U": 0,
                        "elapsed_s": time.perf_counter() - t_start,
                    }
                st, obj = model.solve_single_var(a, is_max, rem)
                if st == HighsModelStatus.kInfeasible:
                    return {
                        "status": "INFEASIBLE", "L": np.nan, "U": np.nan,
                        "L_inner": np.nan, "U_inner": np.nan,
                        "gap_L": np.nan, "gap_U": np.nan,
                        "nodes_L": 0, "nodes_U": 0,
                        "elapsed_s": time.perf_counter() - t_start,
                    }
                if st == HighsModelStatus.kOptimal:
                    if is_max:
                        box[2 * a + 1] = min(box[2 * a + 1], obj + 1e-7)
                    else:
                        box[2 * a] = max(box[2 * a], obj - 1e-7)
                    if box[2 * a] > box[2 * a + 1] + 1e-8:
                        return {
                            "status": "INFEASIBLE", "L": np.nan, "U": np.nan,
                            "L_inner": np.nan, "U_inner": np.nan,
                            "gap_L": np.nan, "gap_U": np.nan,
                            "nodes_L": 0, "nodes_U": 0,
                            "elapsed_s": time.perf_counter() - t_start,
                        }
        did_pi_init = True
    else:
        did_pi_init = False

    root_d_init, mu_lo_init, mu_hi_init = _compute_d_and_mu_bounds(
        box, db_t, ft0l, ft0h, ft1l, ft1h, tighten_d=True
    )
    if root_d_init is None:
        return {
            "status": "INFEASIBLE", "L": np.nan, "U": np.nan,
            "L_inner": np.nan, "U_inner": np.nan,
            "gap_L": np.nan, "gap_U": np.nan,
            "nodes_L": 0, "nodes_U": 0,
            "elapsed_s": time.perf_counter() - t_start,
        }
    fb_root = _fbbt_3d(r, box, root_d_init, ft0l, ft0h, ft1l, ft1h, delta, tier, eps_pi=eps_pi, max_iter=10)
    if fb_root is None:
        return {
            "status": "INFEASIBLE", "L": np.nan, "U": np.nan,
            "L_inner": np.nan, "U_inner": np.nan,
            "gap_L": np.nan, "gap_U": np.nan,
            "nodes_L": 0, "nodes_U": 0,
            "elapsed_s": time.perf_counter() - t_start,
        }
    r_pb, r_db, r_t0l, r_t0h, r_t1l, r_t1h = fb_root
    # [pb, db, t0l, t0h, t1l, t1h, mlo, mhi, did_pi_obbt, did_t_obbt]
    root_state = [r_pb, r_db, r_t0l, r_t0h, r_t1l, r_t1h, mu_lo_init, mu_hi_init, did_pi_init, False]

    def _run_lazy_pi_obbt():
        if root_state[8]:
            return True
        root_state[8] = True
        cbox = list(root_state[0])
        model.update_box(cbox, root_state[6], root_state[7], d_bounds=root_state[1],
                         t0_lo=root_state[2], t0_hi=root_state[3], t1_lo=root_state[4], t1_hi=root_state[5])
        for a in (0, 1):
            for is_max in (False, True):
                rem = _rem_time()
                if rem <= 1e-4:
                    return True
                st, obj = model.solve_single_var(a, is_max, rem)
                if st == HighsModelStatus.kInfeasible:
                    return False
                if st != HighsModelStatus.kOptimal:
                    continue
                if is_max:
                    cbox[2 * a + 1] = min(cbox[2 * a + 1], obj + 1e-7)
                else:
                    cbox[2 * a] = max(cbox[2 * a], obj - 1e-7)
                if cbox[2 * a] > cbox[2 * a + 1] + 1e-8:
                    return False
        d_bt, mlo, mhi = _compute_d_and_mu_bounds(
            cbox, root_state[1], root_state[2], root_state[3], root_state[4], root_state[5], tighten_d=True
        )
        if d_bt is None:
            return False
        fb2 = _fbbt_3d(r, cbox, d_bt, root_state[2], root_state[3], root_state[4], root_state[5],
                       delta, tier, eps_pi=eps_pi, max_iter=10)
        if fb2 is None:
            return False
        root_state[0], root_state[1], root_state[2], root_state[3], root_state[4], root_state[5] = fb2
        root_state[6], root_state[7] = mlo, mhi
        return True

    def _run_lazy_t_obbt():
        """Stage-2 lazy T+pi+d OBBT: triggered ONCE per draw ONLY on deep trees (>= 48 nodes)."""
        if root_state[9]:
            return True
        root_state[9] = True
        root_state[8] = True
        cbox = list(root_state[0])
        ct0l, ct0h = root_state[2].copy(), root_state[3].copy()
        ct1l, ct1h = root_state[4].copy(), root_state[5].copy()
        ct_l = (ct0l, ct1l)
        ct_h = (ct0h, ct1h)
        model.update_box(cbox, root_state[6], root_state[7], d_bounds=root_state[1],
                         t0_lo=ct0l, t0_hi=ct0h, t1_lo=ct1l, t1_hi=ct1h)
        for a in range(2):
            for z in range(2):
                for h_i in range(3):
                    rem = _rem_time()
                    if rem <= 1e-4:
                        return True
                    cur_lo = float(ct_l[a][z, h_i])
                    cur_hi = float(ct_h[a][z, h_i])
                    if cur_hi - cur_lo <= 1e-5:
                        continue
                    col = _iT(a, z, h_i)
                    st_l, v_l = model.solve_single_var(col, False, rem)
                    if st_l == HighsModelStatus.kInfeasible:
                        return False
                    st_u, v_u = model.solve_single_var(col, True, _rem_time())
                    new_lo = max(cur_lo, v_l - 1e-7) if st_l == HighsModelStatus.kOptimal else cur_lo
                    new_hi = min(cur_hi, v_u + 1e-7) if st_u == HighsModelStatus.kOptimal else cur_hi
                    if new_lo > new_hi + 1e-7:
                        return False
                    ct_l[a][z, h_i], ct_h[a][z, h_i] = min(new_lo, new_hi), max(new_lo, new_hi)
                    model._set_col_bounds(col, ct_l[a][z, h_i], ct_h[a][z, h_i])
        model.update_box(cbox, root_state[6], root_state[7], d_bounds=root_state[1],
                         t0_lo=ct0l, t0_hi=ct0h, t1_lo=ct1l, t1_hi=ct1h)
        for a in (0, 1):
            for is_max in (False, True):
                rem = _rem_time()
                if rem <= 1e-4:
                    return True
                st, obj = model.solve_single_var(a, is_max, rem)
                if st == HighsModelStatus.kInfeasible:
                    return False
                if st == HighsModelStatus.kOptimal:
                    if is_max:
                        cbox[2 * a + 1] = min(cbox[2 * a + 1], obj + 1e-7)
                    else:
                        cbox[2 * a] = max(cbox[2 * a], obj - 1e-7)
                    if cbox[2 * a] > cbox[2 * a + 1] + 1e-8:
                        return False
        d_bt, mlo, mhi = _compute_d_and_mu_bounds(cbox, root_state[1], ct0l, ct0h, ct1l, ct1h, tighten_d=True)
        if d_bt is None:
            return False
        fb2 = _fbbt_3d(r, cbox, d_bt, ct0l, ct0h, ct1l, ct1h, delta, tier, eps_pi=eps_pi, max_iter=10)
        if fb2 is None:
            return False
        root_state[0], root_state[1], root_state[2], root_state[3], root_state[4], root_state[5] = fb2
        root_state[6], root_state[7] = mlo, mhi
        return True

    # Reuse ONE 24-var fixed-pi HiGHS model across all 500 draws (synced lazily only if called!)
    fixed_synced = [False]

    def _fast_fixed_pi(p0, p1, maximize, timeout):
        if not (eps_pi - 1e-12 <= p0 <= 1.0 - eps_pi + 1e-12 and eps_pi - 1e-12 <= p1 <= 1.0 - eps_pi + 1e-12):
            return None
        fh = model.ensure_fixed_pi_model()
        if not fixed_synced[0]:
            model.sync_fixed_pi_draw(r, cuts)
            fixed_synced[0] = True
        p0 = float(min(1.0 - eps_pi, max(eps_pi, p0)))
        p1 = float(min(1.0 - eps_pi, max(eps_pi, p1)))
        pis = (p0, p1)
        for a, r_q, c_t1, r_u, c_t0 in model._fixed_pi_specs:
            fh.changeCoeff(r_q, c_t1, -pis[a])
            fh.changeCoeff(r_u, c_t0, 1.0 - pis[a])
        d = p1 - p0
        c_obj = np.zeros(24, dtype=np.float64)
        if abs(d) > 1e-14:
            c0 = d / (2.0 * p0 * (1.0 - p0))
            c1 = d / (2.0 * p1 * (1.0 - p1))
            c_obj[18:21] = c0
            c_obj[21:24] = c1
        fh.changeColsCost(24, model._fixed_cols, c_obj)
        fh.changeObjectiveSense(ObjSense.kMaximize if maximize else ObjSense.kMinimize)
        fh.setOptionValue("time_limit", fh.getRunTime() + max(float(timeout), 0.005))
        if _run_highs_safe(fh) != HighsModelStatus.kOptimal:
            return None
        x = np.asarray(fh.getSolution().col_value, dtype=np.float64)
        T0 = x[0:6].reshape(2, 3)
        T1 = x[6:12].reshape(2, 3)
        q = np.clip(x[12:18].reshape(2, 3), 0.0, r)
        if not _verify_fixed_pi_primal(q, T0, T1, r, t0_lo, t0_hi, delta, tier, p0, p1, eps_pi):
            return None
        c_lo, c_hi = _safe_exact_C_interval(profiles, q, r, M, p0, p1)
        return c_hi if maximize else c_lo

    def _mcc_scores(x):
        p0, p1, dv = float(x[0]), float(x[1]), float(x[2])
        o0, o1 = 1.0 - p0, 1.0 - p1
        s0 = (
            abs(float(x[35]) - p0 * float(x[39])) + abs(float(x[37]) - o0 * float(x[40])) +
            0.15 * (
                abs(float(x[17]) - p0 * float(x[5])) + abs(float(x[18]) - p0 * float(x[6])) + abs(float(x[19]) - p0 * float(x[7])) +
                abs(float(x[23]) - o0 * float(x[8])) + abs(float(x[24]) - o0 * float(x[9])) + abs(float(x[25]) - o0 * float(x[10]))
            )
        )
        s1 = (
            abs(float(x[36]) - p1 * float(x[41])) + abs(float(x[38]) - o1 * float(x[42])) +
            0.15 * (
                abs(float(x[20]) - p1 * float(x[11])) + abs(float(x[21]) - p1 * float(x[12])) + abs(float(x[22]) - p1 * float(x[13])) +
                abs(float(x[26]) - o1 * float(x[14])) + abs(float(x[27]) - o1 * float(x[15])) + abs(float(x[28]) - o1 * float(x[16]))
            )
        )
        sd = 0.5 * (
            abs(float(x[43]) - dv * float(x[39])) + abs(float(x[44]) - dv * float(x[40])) +
            abs(float(x[45]) - dv * float(x[41])) + abs(float(x[46]) - dv * float(x[42]))
        )
        return (s0, s1, sd, p0, p1, dv)

    def _solve_direction(maximize: bool):
        inc = seed_U if maximize else seed_L
        nodes = 0
        heap = []
        had_uncertified = False

        def eval_and_push(pb_in, db_in, t0l_in, t0h_in, t1l_in, t1h_in, p_mlo, p_mhi, run_fbbt=True):
            nonlocal inc, nodes, had_uncertified
            rem = _rem_time()
            if rem <= 1e-4:
                had_uncertified = True
                return False

            if run_fbbt:
                fb = _fbbt_3d(r, pb_in, db_in, t0l_in, t0h_in, t1l_in, t1h_in, delta, tier, eps_pi=eps_pi, max_iter=8)
                if fb is None:
                    return True
                pb, db, t0l, t0h, t1l, t1h = fb
            else:
                pb, db, t0l, t0h, t1l, t1h = pb_in, db_in, t0l_in, t0h_in, t1l_in, t1h_in

            cur_mlo, cur_mhi = _analytic_mu_bounds(profiles, r, M, pb, t0l, t0h, t1l, t1h, ly, uy, p_mlo, p_mhi, arm_profiles=arm_profiles)
            model.update_box(pb, cur_mlo, cur_mhi, d_bounds=db, t0_lo=t0l, t0_hi=t0h, t1_lo=t1l, t1_hi=t1h)
            st, obj, x = model.solve_kitagawa(maximize, rem)
            nodes += 1
            if st == HighsModelStatus.kInfeasible:
                return True
            if st != HighsModelStatus.kOptimal:
                had_uncertified = True
                return False

            # Lazy tail cut check (tight 1e-6 threshold prevents unclosable gap when pi is near eps_pi!)
            added_lazy = False
            for a in range(2):
                for h_i in range(3):
                    if r[a, h_i] <= 0.0 or profiles[a][h_i] is None:
                        continue
                    qh = float(np.clip(x[_iq(a, h_i)], 0.0, r[a, h_i]))
                    mh = float(x[_im(a, h_i)])
                    fmin, gmin = profiles[a][h_i].eval_min(qh)
                    fmax, gmax = profiles[a][h_i].eval_max(qh)
                    if mh < fmin - 1e-6:
                        b_int = float(fmin - gmin * qh)
                        cuts[a][h_i]["lower"].append((float(gmin), b_int))
                        model.add_tail_cut(a, h_i, gmin, b_int, is_upper=False)
                        if fixed_synced[0] and model._fixed_h is not None:
                            model._fixed_h.addRow(b_int, kHighsInf, 2, np.array([18 + a * 3 + h_i, 12 + a * 3 + h_i], np.int32), np.array([1.0, -float(gmin)]))
                        added_lazy = True
                    if mh > fmax + 1e-6:
                        b_int = float(fmax - gmax * qh)
                        cuts[a][h_i]["upper"].append((float(gmax), b_int))
                        model.add_tail_cut(a, h_i, gmax, b_int, is_upper=True)
                        if fixed_synced[0] and model._fixed_h is not None:
                            model._fixed_h.addRow(-kHighsInf, b_int, 2, np.array([18 + a * 3 + h_i, 12 + a * 3 + h_i], np.int32), np.array([1.0, -float(gmax)]))
                        added_lazy = True
            if added_lazy:
                rem2 = _rem_time()
                if rem2 > 1e-4:
                    st2, obj2, x2 = model.solve_kitagawa(maximize, rem2)
                    nodes += 1
                    if st2 == HighsModelStatus.kInfeasible:
                        return True
                    if st2 == HighsModelStatus.kOptimal:
                        obj, x = obj2, x2

            outer = obj + 1e-9 if maximize else obj - 1e-9

            if inc is not None:
                if (maximize and outer <= inc + 1e-12) or (not maximize and outer >= inc - 1e-12):
                    return True

            # Fast zero-LP primal check first!
            p0s, p1s = float(x[IDX_PI0]), float(x[IDX_PI1])
            T0s = x[5:11].reshape(2, 3)
            T1s = x[11:17].reshape(2, 3)
            qs = np.clip(x[17:23].reshape(2, 3), 0.0, r)
            if _verify_fixed_pi_primal(qs, T0s, T1s, r, t0_lo, t0_hi, delta, tier, p0s, p1s, eps_pi, tol=1e-7):
                c_lo, c_hi = _safe_exact_C_interval(profiles, qs, r, M, p0s, p1s)
                cand = c_hi if maximize else c_lo
                if inc is None or (maximize and cand > inc) or (not maximize and cand < inc):
                    inc = cand
                if (maximize and outer - inc <= _tolerance(inc, eps_grid)) or (not maximize and inc - outer <= _tolerance(inc, eps_grid)):
                    key = -outer if maximize else outer
                    heapq.heappush(heap, (key, nodes, pb, db, t0l, t0h, t1l, t1h, cur_mlo, cur_mhi, outer, _mcc_scores(x)))
                    return True

            # Root corner probing for instant tight incumbent on wide boxes
            if nodes == 1:
                for cp0, cp1 in ((pb[0], pb[3]), (pb[1], pb[2]), (pb[0], pb[2]), (pb[1], pb[3])):
                    rem_p = _rem_time()
                    if rem_p <= 1e-4:
                        break
                    val = _fast_fixed_pi(cp0, cp1, maximize=maximize, timeout=rem_p)
                    if val is not None:
                        if inc is None or (maximize and val > inc) or (not maximize and val < inc):
                            inc = val

            # Sparse fixed-pi LP incumbent search (always probe when box is very small!)
            if inc is None or nodes <= 8 or (nodes % 4 == 0) or max(pb[1] - pb[0], pb[3] - pb[2]) <= 1e-5:
                pts = [(p0s, p1s)]
                if inc is None:
                    pts.append((0.5 * (pb[0] + pb[1]), 0.5 * (pb[2] + pb[3])))
                for p0, p1 in pts:
                    rem_p = _rem_time()
                    if rem_p <= 1e-4:
                        break
                    val = _fast_fixed_pi(p0, p1, maximize=maximize, timeout=rem_p)
                    if val is not None:
                        if inc is None or (maximize and val > inc) or (not maximize and val < inc):
                            inc = val

            if inc is not None:
                if (maximize and outer <= inc + 1e-12) or (not maximize and outer >= inc - 1e-12):
                    return True

            key = -outer if maximize else outer
            heapq.heappush(heap, (key, nodes, pb, db, t0l, t0h, t1l, t1h, cur_mlo, cur_mhi, outer, _mcc_scores(x)))
            return True

        def _push_root():
            rpb, rdb, rt0l, rt0h, rt1l, rt1h, rmlo, rmhi = root_state[0:8]
            if rdb[0] < -1e-6 and rdb[1] > 1e-6:
                ok1 = eval_and_push(rpb, (rdb[0], 0.0), rt0l, rt0h, rt1l, rt1h, rmlo, rmhi, run_fbbt=True)
                ok2 = ok1 and eval_and_push(rpb, (0.0, rdb[1]), rt0l, rt0h, rt1l, rt1h, rmlo, rmhi, run_fbbt=True)
                return ok2
            return eval_and_push(rpb, rdb, rt0l, rt0h, rt1l, rt1h, rmlo, rmhi, run_fbbt=False)

        _push_root()
        if had_uncertified:
            return "UNRESOLVED", np.nan, inc, np.nan, nodes
        if not heap:
            if inc is None:
                return "INFEASIBLE", np.nan, np.nan, np.nan, nodes
            return "CERTIFIED", inc, inc, 0.0, nodes

        while heap:
            if deadline is not None and time.perf_counter() >= deadline:
                best_outer = heap[0][10]
                gap = (best_outer - inc) if (maximize and inc is not None) else ((inc - best_outer) if inc is not None else np.nan)
                return "UNRESOLVED", best_outer, inc, gap, nodes

            # Lazy Stage-1 pi OBBT only if root skipped it (small initial box that stayed open)
            if nodes >= 16 and not root_state[8]:
                if not _run_lazy_pi_obbt():
                    if inc is None:
                        return "INFEASIBLE", np.nan, np.nan, np.nan, nodes
                    return "CERTIFIED", inc, inc, 0.0, nodes
                heap.clear()
                if not _push_root():
                    return "UNRESOLVED", np.nan, inc, np.nan, nodes
                if not heap:
                    if inc is None:
                        return "INFEASIBLE", np.nan, np.nan, np.nan, nodes
                    return "CERTIFIED", inc, inc, 0.0, nodes
                continue

            _, _, pb, db, t0l, t0h, t1l, t1h, mlo, mhi, outer, scores = heapq.heappop(heap)
            if inc is not None:
                gap = (outer - inc) if maximize else (inc - outer)
                if gap <= _tolerance(inc, eps_grid):
                    return "CERTIFIED", outer, inc, max(0.0, gap), nodes

            w0 = pb[1] - pb[0]
            w1 = pb[3] - pb[2]
            wd = db[1] - db[0]
            widths = (w0, w1, wd)
            if max(widths) <= 1e-11:
                rem_leaf = _rem_time()
                if rem_leaf > 1e-4:
                    val = _fast_fixed_pi(0.5 * (pb[0] + pb[1]), 0.5 * (pb[2] + pb[3]), maximize=maximize, timeout=rem_leaf)
                    if val is not None:
                        if inc is None or (maximize and val > inc) or (not maximize and val < inc):
                            inc = val
                if inc is not None:
                    gap = (outer - inc) if maximize else (inc - outer)
                    if gap <= _tolerance(inc, eps_grid):
                        return "CERTIFIED", outer, inc, max(0.0, gap), nodes
                return "UNRESOLVED", outer, inc, np.nan, nodes

            # Choose branching axis among (pi0, pi1, d) weighted by objective McCormick violation
            best_ax = -1
            best_val = -1.0
            for ax_i in (0, 1, 2):
                if widths[ax_i] <= 1e-9:
                    continue
                val = scores[ax_i] + 1e-6 * widths[ax_i]
                if val > best_val:
                    best_val = val
                    best_ax = ax_i
            if best_ax < 0:
                best_ax = int(np.argmax(widths))

            x_val = scores[3 + best_ax]
            if best_ax == 2:
                mid = 0.5 * (db[0] + db[1])
                mid = min(db[1] - 0.25 * wd, max(db[0] + 0.25 * wd, 0.5 * (mid + x_val)))
                ok = (
                    eval_and_push(pb, (db[0], mid), t0l, t0h, t1l, t1h, mlo, mhi, run_fbbt=True) and
                    eval_and_push(pb, (mid, db[1]), t0l, t0h, t1l, t1h, mlo, mhi, run_fbbt=True)
                )
            else:
                lo_a, hi_a = pb[2 * best_ax], pb[2 * best_ax + 1]
                wa = widths[best_ax]
                mid = 0.5 * (lo_a + hi_a)
                mid = min(hi_a - 0.25 * wa, max(lo_a + 0.25 * wa, 0.5 * (mid + x_val)))
                c1 = list(pb)
                c1[2 * best_ax + 1] = mid
                c2 = list(pb)
                c2[2 * best_ax] = mid
                ok = (
                    eval_and_push(tuple(c1), db, t0l, t0h, t1l, t1h, mlo, mhi, run_fbbt=True) and
                    eval_and_push(tuple(c2), db, t0l, t0h, t1l, t1h, mlo, mhi, run_fbbt=True)
                )

            if not ok:
                cur_outer = heap[0][10] if heap else outer
                gap = (cur_outer - inc) if (maximize and inc is not None) else ((inc - cur_outer) if inc is not None else np.nan)
                return "UNRESOLVED", cur_outer, inc, gap, nodes

        if inc is None:
            return "INFEASIBLE", np.nan, np.nan, np.nan, nodes
        return "CERTIFIED", inc, inc, 0.0, nodes

    st_L, L_out, L_in, gap_L, n_L = _solve_direction(False)
    if st_L == "INFEASIBLE":
        return {
            "status": "INFEASIBLE", "L": np.nan, "U": np.nan,
            "L_inner": np.nan, "U_inner": np.nan,
            "gap_L": np.nan, "gap_U": np.nan,
            "nodes_L": n_L, "nodes_U": 0,
            "elapsed_s": time.perf_counter() - t_start,
        }
    st_U, U_out, U_in, gap_U, n_U = _solve_direction(True)
    if st_U == "INFEASIBLE":
        return {
            "status": "INFEASIBLE", "L": np.nan, "U": np.nan,
            "L_inner": np.nan, "U_inner": np.nan,
            "gap_L": np.nan, "gap_U": np.nan,
            "nodes_L": n_L, "nodes_U": n_U,
            "elapsed_s": time.perf_counter() - t_start,
        }
    status = "CERTIFIED" if (st_L == "CERTIFIED" and st_U == "CERTIFIED" and L_out <= U_out + 1e-9) else "UNRESOLVED"
    return {
        "status": status,
        "L": float(L_out) if np.isfinite(L_out) else np.nan,
        "U": float(U_out) if np.isfinite(U_out) else np.nan,
        "L_inner": float(L_in) if L_in is not None and np.isfinite(L_in) else np.nan,
        "U_inner": float(U_in) if U_in is not None and np.isfinite(U_in) else np.nan,
        "gap_L": float(gap_L) if gap_L is not None and np.isfinite(gap_L) else np.nan,
        "gap_U": float(gap_U) if gap_U is not None and np.isfinite(gap_U) else np.nan,
        "nodes_L": int(n_L),
        "nodes_U": int(n_U),
        "elapsed_s": time.perf_counter() - t_start,
    }


def build_profiles_from_donors(target_donors, indices=None, reweight_r=None):
    """Build donor-equal (profiles, r_2x3, M_2, empty_filled) from target donors."""
    profiles = [[None, None, None], [None, None, None]]
    r_mat = np.zeros((2, 3), dtype=np.float64)
    M_vec = np.zeros(2, dtype=np.float64)
    empty_filled = 0
    for a in range(2):
        group = target_donors[a]
        idx_list = range(len(group)) if indices is None else indices[a]
        N_a = len(idx_list)
        tier_y = [[], [], []]
        tier_p = [[], [], []]
        arm_y = []
        arm_p = []
        for idx in idx_list:
            _, h_arr, y_arr = group[int(idx)]
            w = 1.0 / (N_a * len(h_arr))
            arm_y.append(y_arr)
            arm_p.append(np.full(len(y_arr), w, dtype=np.float64))
            for h in range(3):
                mask = (h_arr == h)
                if np.any(mask):
                    ys = y_arr[mask]
                    tier_y[h].append(ys)
                    tier_p[h].append(np.full(len(ys), w, dtype=np.float64))
        arm_y_all = np.concatenate(arm_y)
        arm_p_all = np.concatenate(arm_p)
        for h in range(3):
            if tier_y[h]:
                yh = np.concatenate(tier_y[h])
                ph = np.concatenate(tier_p[h])
                r_hat = float(ph.sum())
            else:
                yh = np.empty(0, dtype=np.float64)
                ph = np.empty(0, dtype=np.float64)
                r_hat = 0.0
            if reweight_r is not None:
                r_target = float(reweight_r[a, h])
                if r_target <= 1e-15:
                    profiles[a][h] = None
                    r_mat[a, h] = 0.0
                elif r_hat > 1e-15:
                    ph = ph * (r_target / r_hat)
                    profiles[a][h] = TailProfile(yh, ph)
                    r_mat[a, h] = profiles[a][h].r
                else:
                    profiles[a][h] = TailProfile(arm_y_all, arm_p_all * r_target)
                    r_mat[a, h] = profiles[a][h].r
                    empty_filled += 1
            else:
                if r_hat > 1e-15:
                    profiles[a][h] = TailProfile(yh, ph)
                    r_mat[a, h] = profiles[a][h].r
                else:
                    profiles[a][h] = None
                    r_mat[a, h] = 0.0
        M_vec[a] = sum(profiles[a][h].T_tot for h in range(3) if profiles[a][h] is not None)
    return profiles, r_mat, M_vec, empty_filled
