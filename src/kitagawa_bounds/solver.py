"""Certified finite-sample partial identification solver for donor-equal symmetric Kitagawa C.

Integrates:
- Donor-equal ratio bridge estimator and Bonferroni alpha_B=0.02 box Theta_B (Supplementary Methods S1.2)
- Global compatibility diagnostics: strict Hoeffding safe box, unexpanded donor-t
  box, and point-estimate feasibility (Supplementary Methods S1.3-S1.4)
- Per-draw exact feasibility check and six-entry L1 projection (Supplementary Methods S2.2)
- Certified global 2D prevalence branch-and-bound with McCormick outer relaxation (Supplementary Methods S2.1)
- Joint paired raw/projected bootstrap dominance decision and 31-point drift grid (Supplementary Methods S2.4)
"""
from __future__ import annotations

import time
import numpy as np
from scipy.stats import t as tdist

from . import decision_rules as gates
from .global_endpoints import (
    _ReusableNodeRelaxation,
    build_profiles_from_donors,
    certify_fixed_p_endpoints,
)
from .global_projection import (
    _ReusableSpatialModel,
    _tighten_r_box_simplex,
    certify_box_compatibility,
    check_r_feasible_and_project,
)

ALPHA_BRIDGE = 0.02
ALPHA_FEAS = 0.02
EPSILON_PI = 0.01
EPSILON_GRID = 0.01


def _box_from_center(center, half):
    """Intersect component interval [center-half, center+half] with 3-simplex."""
    center = np.asarray(center, dtype=np.float64)
    half = np.asarray(half, dtype=np.float64)
    lo = np.maximum(0.0, center - half)
    hi = np.minimum(1.0, center + half)
    for _ in range(4):
        for j in range(3):
            lo[j] = max(lo[j], 1.0 - float(np.sum(hi) - hi[j]))
            hi[j] = min(hi[j], 1.0 - float(np.sum(lo) - lo[j]))
    if np.any(lo > hi + 1e-10):
        raise ValueError("Confidence box has empty simplex intersection")
    lo = np.clip(lo, 0.0, 1.0)
    hi = np.clip(hi, 0.0, 1.0)
    lo = np.minimum(lo, hi)
    return lo, hi


def bridge_estimate(bridge_counts, tier="Tier 1", alpha=ALPHA_BRIDGE):
    """Donor-equal ratio estimator T_hat and Bonferroni alpha_B=0.02 box Theta_B (Supplementary Methods S1.2).

    For Tier 1/2, K=4 free parameters (2 rows x H/G; L by remainder), so two-sided
    Bonferroni uses alpha/4 -> upper quantile 1 - alpha/8 = 0.9975.
    For Tier 0, K=2 free parameters (Se, Sp) -> upper quantile 1 - alpha/4 = 0.995.
    """
    b = np.asarray(bridge_counts, dtype=np.float64)
    if b.ndim != 3 or b.shape[1:] != (2, 3) or len(b) < 2 or np.any(b < -1e-12):
        raise ValueError("bridge_counts must be N x 2 x 3 nonnegative donor proportions")
    if not np.allclose(b.sum((1, 2)), 1.0, atol=1e-10, rtol=0.0):
        raise ValueError("Each bridge donor must contribute a normalized 2x3 table")
    n = len(b)
    k_free = 2 if tier == "Tier 0" else 4
    t_crit = float(tdist.ppf(1.0 - alpha / (2.0 * k_free), n - 1))

    est_mat = np.full((2, 3), np.nan, dtype=np.float64)
    lo_mat = np.zeros((2, 3), dtype=np.float64)
    hi_mat = np.ones((2, 3), dtype=np.float64)
    hw_mat = np.ones((2, 3), dtype=np.float64)
    mean_v_arr = np.zeros(2, dtype=np.float64)
    details = []

    for z in range(2):
        v = b[:, z, :].sum(1)
        mean_v = float(v.mean())
        mean_v_arr[z] = mean_v
        row_info = []
        if mean_v < 0.01 or not np.isfinite(v).all():
            for h in range(3):
                row_info.append({"estimate": None, "lo": 0.0, "hi": 1.0, "half_width": 1.0, "relaxed": True})
            details.append(row_info)
            continue
        est = b[:, z, :].mean(0) / mean_v
        inf = b[:, z, :] - v[:, None] * est[None, :]
        sd = inf.std(0, ddof=1)
        if not np.isfinite(sd).all():
            for h in range(3):
                row_info.append({"estimate": float(est[h]), "lo": 0.0, "hi": 1.0, "half_width": 1.0, "relaxed": True})
            details.append(row_info)
            continue
        hw = t_crit * sd / (np.sqrt(n) * mean_v)
        # Free parameters are H and G; L is determined by simplex remainder (still bounded by simplex)
        # Apply Bonferroni intervals to H, G (and L gets [0,1] before simplex tightening for Tier 1/2)
        hw_free = np.array([hw[0], hw[1], 1.0], dtype=np.float64)
        if tier == "Tier 0":
            hw_free = np.array([hw[0], 1.0, 1.0], dtype=np.float64)
        lo_r, hi_r = _box_from_center(est, hw_free)
        est_mat[z] = est
        lo_mat[z] = lo_r
        hi_mat[z] = hi_r
        hw_mat[z] = hw_free
        for h in range(3):
            row_info.append({
                "estimate": float(est[h]),
                "lo": float(lo_r[h]),
                "hi": float(hi_r[h]),
                "half_width": float(hw[h]),
                "relaxed": False,
            })
        details.append(row_info)

    return {
        "estimate": est_mat,
        "lo": lo_mat,
        "hi": hi_mat,
        "half_width_free": hw_mat,
        "mean_v": mean_v_arr,
        "k_free": k_free,
        "n_donor": n,
        "details": details,
    }


def _hoeffding_radius(n, k_free, alpha):
    return float(np.sqrt(np.log(2.0 * k_free / alpha) / (2.0 * n)))


def target_donor_summaries(target_donors):
    """Precompute per-donor tier proportions and total Y means for fast bootstrap."""
    donor_r = []
    donor_y_mean = []
    for a in range(2):
        r_list = []
        y_list = []
        for _, h_arr, y_arr in target_donors[a]:
            n_i = len(h_arr)
            r_list.append(np.bincount(h_arr, minlength=3).astype(np.float64) / n_i)
            y_list.append(float(np.mean(y_arr)))
        donor_r.append(np.asarray(r_list, dtype=np.float64))
        donor_y_mean.append(np.asarray(y_list, dtype=np.float64))
    return donor_r, donor_y_mean


def target_boxes(donor_r, alpha=ALPHA_FEAS):
    """Compute unexpanded donor-t box R_T^t and Hoeffding-protected box R_T (Supplementary Methods S1.3-S1.4).

    For each component H, G (4 free parameters across 2 arms), t half-width uses
    Bonferroni alpha/4 (quantile 1 - alpha/8 = 0.9975); safe box takes
    max(t_half, b(N_a, 4, alpha)) before intersecting with the 3-simplex!
    """
    t_lo = np.zeros((2, 3), dtype=np.float64)
    t_hi = np.ones((2, 3), dtype=np.float64)
    s_lo = np.zeros((2, 3), dtype=np.float64)
    s_hi = np.ones((2, 3), dtype=np.float64)
    r_hat = np.zeros((2, 3), dtype=np.float64)
    n_donors = [len(donor_r[0]), len(donor_r[1])]

    for a in range(2):
        x = donor_r[a]
        n_a = len(x)
        mean = x.mean(0)
        r_hat[a] = mean
        sd = x.std(0, ddof=1)
        t_hw = float(tdist.ppf(1.0 - alpha / 8.0, n_a - 1)) * sd / np.sqrt(n_a)
        h_hw = _hoeffding_radius(n_a, 4, alpha)
        # H and G are free; L is derived from simplex intersection
        t_hw_free = np.array([t_hw[0], t_hw[1], 1.0], dtype=np.float64)
        s_hw_free = np.array([max(t_hw[0], h_hw), max(t_hw[1], h_hw), 1.0], dtype=np.float64)
        t_lo[a], t_hi[a] = _box_from_center(mean, t_hw_free)
        s_lo[a], s_hi[a] = _box_from_center(mean, s_hw_free)

    return {
        "r_hat": r_hat,
        "t_lo": t_lo,
        "t_hi": t_hi,
        "safe_lo": s_lo,
        "safe_hi": s_hi,
        "n_donor": n_donors,
    }


def bridge_safe_box(bridge_est, alpha=ALPHA_BRIDGE):
    """Expand Theta_B to Hoeffding-protected Theta_B^safe (Supplementary Methods S1.3-S1.4)."""
    n_b = bridge_est["n_donor"]
    k_free = bridge_est["k_free"]
    s_lo = np.zeros((2, 3), dtype=np.float64)
    s_hi = np.ones((2, 3), dtype=np.float64)
    h_num = _hoeffding_radius(n_b, k_free, alpha)

    for z in range(2):
        mv = bridge_est["mean_v"][z]
        est = bridge_est["estimate"][z]
        if mv < 0.01 or not np.isfinite(est).all():
            s_lo[z], s_hi[z] = 0.0, 1.0
            continue
        h_rad = h_num / mv
        t_hw = bridge_est["half_width_free"][z]
        if k_free == 2:
            hw = np.array([max(t_hw[0], h_rad), 1.0, 1.0], dtype=np.float64)
        else:
            hw = np.array([max(t_hw[0], h_rad), max(t_hw[1], h_rad), 1.0], dtype=np.float64)
        s_lo[z], s_hi[z] = _box_from_center(est, hw)
    return s_lo, s_hi


def compatibility_diagnostic(bridge_counts, target_donors, delta, tier="Tier 1", deadline=None):
    """Three-column certified compatibility diagnostic (Supplementary Methods S1.3-S1.4):
      1. strict_hoeffding: R_T_safe intersect F(Theta_B_safe, delta)
      2. unexpanded_t_box: R_T^t intersect F(Theta_B, delta)
      3. point_estimate:   r_hat in F(T_hat, delta)
    """
    b = bridge_estimate(bridge_counts, tier=tier)
    b_safe_lo, b_safe_hi = bridge_safe_box(b)
    donor_r, _ = target_donor_summaries(target_donors)
    tb = target_boxes(donor_r)

    strict_res = certify_box_compatibility(
        tb["safe_lo"], tb["safe_hi"], b_safe_lo, b_safe_hi, delta, tier=tier, deadline=deadline
    )
    tbox_res = certify_box_compatibility(
        tb["t_lo"], tb["t_hi"], b["lo"], b["hi"], delta, tier=tier, deadline=deadline
    )
    if np.isfinite(b["estimate"]).all():
        pt_res = certify_box_compatibility(
            tb["r_hat"], tb["r_hat"], b["estimate"], b["estimate"], delta, tier=tier, deadline=deadline
        )
        point_status = pt_res["status"]
    else:
        point_status = "UNRESOLVED"

    return {
        "strict_hoeffding": strict_res["status"],
        "unexpanded_t_box": tbox_res["status"],
        "point_estimate": point_status,
        "bridge": b,
        "Theta_B_safe": {"lo": b_safe_lo, "hi": b_safe_hi},
        "target_boxes": tb,
        "strict_nodes": strict_res["nodes"],
        "tbox_nodes": tbox_res["nodes"],
    }


def _precompute_donor_tier_data(target_donors):
    """Pre-sort all cells per (arm, tier) ONCE per replicate so bootstrap builds need ZERO argsort."""
    out = []
    for a in range(2):
        arm_tiers = []
        all_y, all_d, all_inv = [], [], []
        for h in range(3):
            ys, ds, invs = [], [], []
            for d_i, (_, h_arr, y_arr) in enumerate(target_donors[a]):
                inv_ni = 1.0 / len(h_arr)
                mask = (h_arr == h)
                if np.any(mask):
                    yh = y_arr[mask]
                    ys.append(yh)
                    ds.append(np.full(yh.size, d_i, dtype=np.int32))
                    invs.append(np.full(yh.size, inv_ni, dtype=np.float64))
            if ys:
                y_cat = np.concatenate(ys)
                d_cat = np.concatenate(ds)
                i_cat = np.concatenate(invs)
                order = np.argsort(y_cat, kind="mergesort")
                arm_tiers.append((y_cat[order], d_cat[order], i_cat[order]))
            else:
                arm_tiers.append((np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)))
        for d_i, (_, h_arr, y_arr) in enumerate(target_donors[a]):
            inv_ni = 1.0 / len(h_arr)
            all_y.append(y_arr)
            all_d.append(np.full(y_arr.size, d_i, dtype=np.int32))
            all_inv.append(np.full(y_arr.size, inv_ni, dtype=np.float64))
        ya = np.concatenate(all_y)
        da = np.concatenate(all_d)
        ia = np.concatenate(all_inv)
        ord_a = np.argsort(ya, kind="mergesort")
        arm_tiers.append((ya[ord_a], da[ord_a], ia[ord_a]))
        out.append((len(target_donors[a]), tuple(arm_tiers)))
    return out


def _reweight_raw_profiles_fast(presorted_data, idx_pair, reweight_r=None):
    """Zero-argsort, zero-concatenate donor-equal TailProfile builder."""
    from .tail_envelope import TailProfile

    profiles = [[None, None, None], [None, None, None]]
    r_mat = np.zeros((2, 3), dtype=np.float64)
    M_vec = np.zeros(2, dtype=np.float64)
    empty_filled = 0

    for a in range(2):
        n_donors, arm_tiers = presorted_data[a]
        idx_arr = idx_pair[a]
        inv_Na = 1.0 / len(idx_arr)
        counts = np.bincount(idx_arr, minlength=n_donors).astype(np.float64) * inv_Na

        for h in range(3):
            y_s, d_s, inv_s = arm_tiers[h]
            if y_s.size:
                p_s = counts[d_s] * inv_s
                r_hat = float(p_s.sum())
            else:
                p_s = None
                r_hat = 0.0

            if reweight_r is not None:
                r_target = float(reweight_r[a, h])
                if r_target <= 1e-15:
                    profiles[a][h] = None
                    r_mat[a, h] = 0.0
                elif r_hat > 1e-15:
                    p_s *= (r_target / r_hat)
                    profiles[a][h] = TailProfile(y_s, p_s, presorted=True)
                    r_mat[a, h] = profiles[a][h].r
                else:
                    ya, da, ia = arm_tiers[3]
                    pa = counts[da] * ia * r_target
                    profiles[a][h] = TailProfile(ya, pa, presorted=True)
                    r_mat[a, h] = profiles[a][h].r
                    empty_filled += 1
            else:
                if r_hat > 1e-15:
                    profiles[a][h] = TailProfile(y_s, p_s, presorted=True)
                    r_mat[a, h] = profiles[a][h].r
                else:
                    profiles[a][h] = None
                    r_mat[a, h] = 0.0
        M_vec[a] = sum(profiles[a][h].T_tot for h in range(3) if profiles[a][h] is not None)
    return profiles, r_mat, M_vec, empty_filled


def _donor_equal_kitagawa_from_binary(target_donors, binary_fn, indices=None):
    """Donor-equal ratio symmetric Kitagawa C from a cell-level binary indicator (1=state Z=1, 0=Z=0)."""
    pi = np.zeros(2, dtype=np.float64)
    mu1 = np.zeros(2, dtype=np.float64)
    mu0 = np.zeros(2, dtype=np.float64)
    M = np.zeros(2, dtype=np.float64)
    for a in range(2):
        group = target_donors[a]
        idx_list = range(len(group)) if indices is None else indices[a]
        inv_N = 1.0 / len(idx_list)
        p_sum = 0.0
        m1_sum = 0.0
        m0_sum = 0.0
        for idx in idx_list:
            j_arr, h_arr, y_arr = group[int(idx)]
            inv_n = 1.0 / len(y_arr)
            z1 = binary_fn(j_arr, h_arr)
            p_sum += float(np.sum(z1)) * inv_n * inv_N
            m1_sum += float(np.sum(y_arr[z1])) * inv_n * inv_N
            m0_sum += float(np.sum(y_arr[~z1])) * inv_n * inv_N
        M[a] = m1_sum + m0_sum
        if p_sum <= 1e-12 or p_sum >= 1.0 - 1e-12:
            return np.nan, float(M[1] - M[0]) if a == 1 else np.nan
        pi[a] = p_sum
        mu1[a] = m1_sum / p_sum
        mu0[a] = m0_sum / (1.0 - p_sum)
    C = 0.5 * (pi[1] - pi[0]) * ((mu1[1] - mu0[1]) + (mu1[0] - mu0[0]))
    return float(C), float(M[1] - M[0])


def compute_same_estimand_baselines(bridge_est, target_donors, indices, inner=500):
    """Compute donor-equal same-estimand baselines (Oracle-Z, Naive hard-label, CI-corrected) on exact same bootstrap draws."""
    # Precompute per-donor sufficient statistics for O(B*N) fast bootstrap
    n_arm = [len(target_donors[0]), len(target_donors[1])]
    z_stats = []   # (p_z1, m1_z, m0_z) per donor
    d_stats = []   # (r_H, m_H, m_notH) per donor
    has_oracle_z = True
    for a in range(2):
        zs = np.zeros((n_arm[a], 3), dtype=np.float64)
        ds = np.zeros((n_arm[a], 3), dtype=np.float64)
        for i, (j_arr, h_arr, y_arr) in enumerate(target_donors[a]):
            inv_n = 1.0 / len(y_arr)
            if j_arr is None:
                has_oracle_z = False
            else:
                z1 = (j_arr == 0)  # dgp convention: row/j=0 is Z=1, j=1 is Z=0
                zs[i, 0] = float(np.sum(z1)) * inv_n
                zs[i, 1] = float(np.sum(y_arr[z1])) * inv_n
                zs[i, 2] = float(np.sum(y_arr[~z1])) * inv_n
            d1 = (h_arr == 0)      # frozen nested binary proxy: D_binary = 1{D_tier == High}
            ds[i, 0] = float(np.sum(d1)) * inv_n
            ds[i, 1] = float(np.sum(y_arr[d1])) * inv_n
            ds[i, 2] = float(np.sum(y_arr[~d1])) * inv_n
        z_stats.append(zs)
        d_stats.append(ds)

    def _kit_from_stats(stats_pair, idx_pair=None):
        pi = np.empty(2, dtype=np.float64)
        mu1 = np.empty(2, dtype=np.float64)
        mu0 = np.empty(2, dtype=np.float64)
        M = np.empty(2, dtype=np.float64)
        for a in range(2):
            arr = stats_pair[a] if idx_pair is None else stats_pair[a][idx_pair[a]]
            s = arr.mean(0)
            p_a, m1_a, m0_a = float(s[0]), float(s[1]), float(s[2])
            M[a] = m1_a + m0_a
            if p_a <= 1e-12 or p_a >= 1.0 - 1e-12:
                return np.nan, np.nan
            pi[a] = p_a
            mu1[a] = m1_a / p_a
            mu0[a] = m0_a / (1.0 - p_a)
        return float(0.5 * (pi[1] - pi[0]) * ((mu1[1] - mu0[1]) + (mu1[0] - mu0[0]))), float(M[1] - M[0])

    def _ci_corrected_from_stats(stats_pair, se, sp, idx_pair=None):
        J = se + sp - 1.0
        if not np.isfinite(J) or abs(J) < 1e-6:
            return np.nan, np.nan
        pi = np.empty(2, dtype=np.float64)
        mu1 = np.empty(2, dtype=np.float64)
        mu0 = np.empty(2, dtype=np.float64)
        M = np.empty(2, dtype=np.float64)
        for a in range(2):
            arr = stats_pair[a] if idx_pair is None else stats_pair[a][idx_pair[a]]
            s = arr.mean(0)
            r1, m_d1, m_d0 = float(s[0]), float(s[1]), float(s[2])
            M[a] = m_d1 + m_d0
            p_a = float(np.clip((r1 - (1.0 - sp)) / J, EPSILON_PI, 1.0 - EPSILON_PI))
            # Under D _|_ Y | (Z, A) and invariance:
            #   m_d1 = Se * (p_a * mu1) + (1 - Sp) * ((1 - p_a) * mu0)
            #   m_d0 = (1 - Se) * (p_a * mu1) + Sp * ((1 - p_a) * mu0)
            # Exact 2x2 inversion:
            m1_z = (sp * m_d1 - (1.0 - sp) * m_d0) / J
            m0_z = (-(1.0 - se) * m_d1 + se * m_d0) / J
            pi[a] = p_a
            mu1[a] = m1_z / p_a
            mu0[a] = m0_z / (1.0 - p_a)
        return float(0.5 * (pi[1] - pi[0]) * ((mu1[1] - mu0[1]) + (mu1[0] - mu0[0]))), float(M[1] - M[0])

    def _summarize_point_boot(pt_c, boot_c, boot_d):
        valid = np.isfinite(boot_c) & np.isfinite(boot_d)
        if not np.any(valid):
            return {"point_C": None if not np.isfinite(pt_c) else float(pt_c), "ci_L": None, "ci_U": None, "decision": "UNRESOLVED"}
        bc = boot_c[valid]
        bd = boot_d[valid]
        ci_l = float(np.quantile(bc, 0.025, method="linear"))
        ci_u = float(np.quantile(bc, 0.975, method="linear"))
        # Point-estimator 95% dominance claim check matching same estimand definition (0.5*Delta < C <= Delta)
        d_lo = float(np.quantile(bd, 0.025, method="linear"))
        d_hi = float(np.quantile(bd, 0.975, method="linear"))
        if d_lo > 0:
            sup = float(np.quantile(bc - 0.5 * bd, 0.025, method="linear")) > 0 and float(np.quantile(bd - bc, 0.025, method="linear")) >= 0
            exc = float(np.quantile(bc - 0.5 * bd, 0.975, method="linear")) <= 0 or float(np.quantile(bc - bd, 0.025, method="linear")) > 0
            dec = gates.YES if sup else (gates.NO if exc else gates.MAYBE)
        elif d_hi < 0:
            sup = float(np.quantile((-bc) - 0.5 * (-bd), 0.025, method="linear")) > 0 and float(np.quantile((-bd) - (-bc), 0.025, method="linear")) >= 0
            exc = float(np.quantile((-bc) - 0.5 * (-bd), 0.975, method="linear")) <= 0 or float(np.quantile((-bc) - (-bd), 0.025, method="linear")) > 0
            dec = gates.YES if sup else (gates.NO if exc else gates.MAYBE)
        else:
            dec = gates.ZERO
        return {"point_C": None if not np.isfinite(pt_c) else float(pt_c), "ci_L": ci_l, "ci_U": ci_u, "decision": dec}

    est = bridge_est["estimate"]
    se_hat = float(est[0, 0]) if np.isfinite(est[0, 0]) else np.nan
    sp_hat = float(1.0 - est[1, 0]) if np.isfinite(est[1, 0]) else np.nan

    naive_pt, _ = _kit_from_stats(d_stats, None)
    ci_pt, _ = _ci_corrected_from_stats(d_stats, se_hat, sp_hat, None)
    oracle_pt = _kit_from_stats(z_stats, None)[0] if has_oracle_z else np.nan

    nb_c = np.empty(inner, dtype=np.float64)
    nb_d = np.empty(inner, dtype=np.float64)
    cb_c = np.empty(inner, dtype=np.float64)
    cb_d = np.empty(inner, dtype=np.float64)
    ob_c = np.empty(inner, dtype=np.float64)
    ob_d = np.empty(inner, dtype=np.float64)

    for b in range(inner):
        ip = (indices[0][b], indices[1][b])
        nb_c[b], nb_d[b] = _kit_from_stats(d_stats, ip)
        cb_c[b], cb_d[b] = _ci_corrected_from_stats(d_stats, se_hat, sp_hat, ip)
        if has_oracle_z:
            ob_c[b], ob_d[b] = _kit_from_stats(z_stats, ip)
        else:
            ob_c[b], ob_d[b] = np.nan, np.nan

    return {
        "oracle_z": _summarize_point_boot(oracle_pt, ob_c, ob_d) if has_oracle_z else None,
        "naive_hard": _summarize_point_boot(naive_pt, nb_c, nb_d),
        "ci_corrected": _summarize_point_boot(ci_pt, cb_c, cb_d),
    }


def _solve_draw_chunk(args):
    """Top-level picklable worker executing a contiguous slice [b_start, b_end) of bootstrap draws."""
    (
        donor_r, donor_y_mean, donor_tier_data,
        idx0_slice, idx1_slice,
        tb_lo, tb_hi, t0_est,
        delta, tier, y_bounds, eps_grid, node_timeout, deadline,
    ) = args
    n_chunk = len(idx0_slice)
    L_c = np.full(n_chunk, np.nan, dtype=np.float64)
    U_c = np.full(n_chunk, np.nan, dtype=np.float64)
    d_proj_c = np.full(n_chunk, np.nan, dtype=np.float64)
    d_raw_c = np.empty(n_chunk, dtype=np.float64)

    proj_times_ms = []
    proj_l1s = []
    nodes_list = []
    proj_count = 0
    empty_fills_total = 0
    certified = 0
    unresolved = 0
    fail_reason = None

    t1_lo_rep = np.maximum(0.0, tb_lo - delta)
    t1_hi_rep = np.minimum(1.0, tb_hi + delta)
    if tier == "Tier 0":
        t1_lo_rep[:, 1:] = 0.0
        t1_hi_rep[:, 1:] = 1.0
    shared_ep_model = _ReusableNodeRelaxation(y_bounds, tb_lo, tb_hi, t1_lo_rep, t1_hi_rep, delta, tier)
    shared_spatial_model = None

    for k in range(n_chunk):
        if deadline is not None and time.perf_counter() >= deadline:
            unresolved = n_chunk - k
            fail_reason = "REPLICATE_TIMEOUT_15S"
            break

        idx0 = idx0_slice[k]
        idx1 = idx1_slice[k]
        d_raw = float(donor_y_mean[1][idx1].mean() - donor_y_mean[0][idx0].mean())
        d_raw_c[k] = d_raw
        rb = np.vstack((donor_r[0][idx0].mean(0), donor_r[1][idx1].mean(0)))

        t_p0 = time.perf_counter()
        proj_res = check_r_feasible_and_project(
            rb, tb_lo, tb_hi, delta, tier=tier, eps_pi=EPSILON_PI,
            node_timeout=node_timeout, deadline=deadline, t0_est=t0_est,
            reusable_spatial=shared_spatial_model,
        )
        if proj_res["projected"] and shared_spatial_model is None:
            shared_spatial_model = _ReusableSpatialModel(tb_lo, tb_hi, t1_lo_rep, t1_hi_rep, delta, tier, r_hat=rb)
        t_p_ms = (time.perf_counter() - t_p0) * 1000.0

        if proj_res["status"] != "CERTIFIED":
            unresolved = n_chunk - k
            fail_reason = "PROJECTION_UNRESOLVED"
            break

        if proj_res["projected"]:
            proj_count += 1
            proj_times_ms.append(t_p_ms)
            proj_l1s.append(float(proj_res["l1_dist"]))
            profs, r_use, M_use, ef = _reweight_raw_profiles_fast(
                donor_tier_data, (idx0, idx1), reweight_r=proj_res["r_tilde"]
            )
            empty_fills_total += ef
            d_proj_c[k] = float(M_use[1] - M_use[0])
        else:
            profs, r_use, M_use, _ = _reweight_raw_profiles_fast(
                donor_tier_data, (idx0, idx1), reweight_r=None
            )
            d_proj_c[k] = d_raw

        ep = certify_fixed_p_endpoints(
            profs, r_use, M_use, y_bounds, tb_lo, tb_hi, delta, tier=tier,
            eps_grid=eps_grid, eps_pi=EPSILON_PI, node_timeout=node_timeout, deadline=deadline,
            seed_witness=proj_res.get("witness"), reusable_model=shared_ep_model,
            tight_obbt=bool(proj_res["projected"]),
        )
        nodes_list.append(int(ep["nodes_L"] + ep["nodes_U"]))
        if ep["status"] != "CERTIFIED":
            unresolved = n_chunk - k
            fail_reason = f"ENDPOINT_{ep['status']}"
            break

        L_c[k] = ep["L"]
        U_c[k] = ep["U"]
        certified += 1

    return {
        "L": L_c,
        "U": U_c,
        "d_proj": d_proj_c,
        "d_raw": d_raw_c,
        "proj_times_ms": proj_times_ms,
        "proj_l1s": proj_l1s,
        "nodes_list": nodes_list,
        "proj_count": proj_count,
        "empty_fills": empty_fills_total,
        "certified": certified,
        "unresolved": unresolved,
        "fail_reason": fail_reason,
    }


def prepare_dataset_jobs(
    bridge,
    target,
    indices,
    delta: float,
    tier: str,
    y_bounds: tuple[float, float],
    inner: int = 500,
    replicate_timeout: float | None = 15.0,
    node_timeout: float = 2.0,
    eps_grid: float = EPSILON_GRID,
    cell_id: str = "REAL",
    rep: int = 0,
    c_true: float | None = None,
    chunks: int = 1,
    compute_baselines: bool = False,
):
    """Prepare compatibility diagnostic, baselines, and picklable chunk args for flat ProcessPool scheduling.

    Returns (early_result_or_None, state_dict, chunk_args_list).
    """
    t_start = time.perf_counter()
    deadline = None if replicate_timeout is None else (t_start + float(replicate_timeout))
    if inner > indices[0].shape[0]:
        raise ValueError(f"Requested inner={inner} exceeds bootstrap size {indices[0].shape[0]}")

    diag = compatibility_diagnostic(bridge, target, delta, tier=tier, deadline=deadline)
    b_est = diag["bridge"]
    tb_lo, tb_hi = b_est["lo"], b_est["hi"]

    donor_r, donor_y_mean = target_donor_summaries(target)
    donor_tier_data = _precompute_donor_tier_data(target)
    raw_delta_orig = float(donor_y_mean[1].mean() - donor_y_mean[0].mean())
    baselines = compute_same_estimand_baselines(b_est, target, indices, inner=inner) if compute_baselines else None

    if diag["strict_hoeffding"] in ("INFEASIBLE", "UNRESOLVED"):
        st = diag["strict_hoeffding"]
        out = {
            "cell_id": cell_id,
            "replicate": int(rep),
            "tier": tier,
            "delta": float(delta),
            "cert_status": st,
            "primary_decision": st,
            "secondary_label": None,
            "ci_L": None,
            "ci_U": None,
            "covered_C_true": False,
            "C_true": c_true,
            "raw_delta_orig": raw_delta_orig,
            "raw_gate_triggered": False,
            "raw_gate_blocked_support": False,
            "strict_hoeffding": diag["strict_hoeffding"],
            "unexpanded_t_box": diag["unexpanded_t_box"],
            "point_estimate": diag["point_estimate"],
            "inner_total": int(inner),
            "inner_certified": 0,
            "inner_unresolved": 0 if st == "INFEASIBLE" else int(inner),
            "proj_triggered_count": 0,
            "proj_triggered_rate": 0.0,
            "proj_mean_ms": 0.0,
            "proj_p95_ms": 0.0,
            "proj_mean_l1": 0.0,
            "empty_tier_fills": 0,
            "mean_nodes_per_draw": 0.0,
            "max_nodes_per_draw": 0,
            "elapsed_s": time.perf_counter() - t_start,
            "reason": "STRICT_HOEFFDING_INFEASIBLE" if st == "INFEASIBLE" else "COMPATIBILITY_DIAGNOSTIC_UNRESOLVED",
        }
        if baselines is not None:
            out["baselines"] = baselines
        return out, None, []

    t0_est = b_est["estimate"]
    k_chunks = max(1, min(int(chunks), int(inner)))
    edges = np.linspace(0, inner, k_chunks + 1, dtype=int)
    chunk_args = []
    for ci in range(k_chunks):
        a_i, b_i = int(edges[ci]), int(edges[ci + 1])
        if a_i >= b_i:
            continue
        chunk_args.append((
            donor_r, donor_y_mean, donor_tier_data,
            indices[0][a_i:b_i], indices[1][a_i:b_i],
            tb_lo, tb_hi, t0_est,
            delta, tier, y_bounds, eps_grid, node_timeout, deadline,
        ))
    state = {
        "t_start": t_start,
        "cell_id": cell_id,
        "rep": int(rep),
        "tier": tier,
        "delta": float(delta),
        "c_true": c_true,
        "inner": int(inner),
        "raw_delta_orig": raw_delta_orig,
        "diag": diag,
        "baselines": baselines,
    }
    return None, state, chunk_args


def finalize_dataset_parts(state: dict, parts: list[dict], return_draws: bool = False) -> dict:
    """Stitch completed chunk outputs into the certified replicate/cohort record."""
    L_arr = np.concatenate([p["L"] for p in parts])
    U_arr = np.concatenate([p["U"] for p in parts])
    d_proj_arr = np.concatenate([p["d_proj"] for p in parts])
    d_raw_arr = np.concatenate([p["d_raw"] for p in parts])
    proj_times_ms = [t for p in parts for t in p["proj_times_ms"]]
    proj_l1s = [v for p in parts for v in p["proj_l1s"]]
    nodes_list = [n for p in parts for n in p["nodes_list"]]
    proj_count = int(sum(p["proj_count"] for p in parts))
    empty_fills_total = int(sum(p["empty_fills"] for p in parts))
    inner_certified = int(sum(p["certified"] for p in parts))
    inner_unresolved = int(sum(p["unresolved"] for p in parts))
    fail_reasons = [p["fail_reason"] for p in parts if p["fail_reason"]]
    fail_reason = fail_reasons[0] if fail_reasons else None
    inner = state["inner"]
    c_true = state["c_true"]
    diag = state["diag"]

    if inner_certified == inner and inner_unresolved == 0:
        cert_status = "CERTIFIED"
        ci_L = float(np.quantile(L_arr, 0.015, method="linear"))
        ci_U = float(np.quantile(U_arr, 0.985, method="linear"))
        covered = bool(ci_L <= c_true <= ci_U) if c_true is not None else False
        draws_3 = np.column_stack((L_arr, U_arr, d_proj_arr))
        primary, secondary = gates.route_a_bootstrap_decision(
            draws_3, status="CERTIFIED", raw_deltas=d_raw_arr
        )
        raw_gate_triggered = primary in (gates.RAW_ZERO, gates.SIGN_CONFLICT)
        d_proj_lo = float(np.quantile(d_proj_arr, 0.005, method="linear"))
        d_proj_hi = float(np.quantile(d_proj_arr, 0.995, method="linear"))
        if d_proj_lo > 0:
            leg_sup = (np.quantile(L_arr - d_proj_arr / 2.0, 0.01, method="linear") > 0 and
                       np.quantile(d_proj_arr - U_arr, 0.01, method="linear") >= 0)
        elif d_proj_hi < 0:
            leg_sup = (np.quantile(-U_arr - (-d_proj_arr) / 2.0, 0.01, method="linear") > 0 and
                       np.quantile((-d_proj_arr) - (-L_arr), 0.01, method="linear") >= 0)
        else:
            leg_sup = False
        raw_gate_blocked_support = bool(leg_sup and primary != gates.YES)
    else:
        cert_status = "UNRESOLVED"
        ci_L = None
        ci_U = None
        covered = False
        primary = "UNRESOLVED"
        secondary = None
        raw_gate_triggered = False
        raw_gate_blocked_support = False

    out = {
        "cell_id": state["cell_id"],
        "replicate": state["rep"],
        "tier": state["tier"],
        "delta": state["delta"],
        "cert_status": cert_status,
        "primary_decision": primary,
        "secondary_label": secondary,
        "ci_L": ci_L,
        "ci_U": ci_U,
        "covered_C_true": covered,
        "C_true": c_true,
        "raw_delta_orig": state["raw_delta_orig"],
        "raw_gate_triggered": raw_gate_triggered,
        "raw_gate_blocked_support": raw_gate_blocked_support,
        "strict_hoeffding": diag["strict_hoeffding"],
        "unexpanded_t_box": diag["unexpanded_t_box"],
        "point_estimate": diag["point_estimate"],
        "inner_total": int(inner),
        "inner_certified": int(inner_certified),
        "inner_unresolved": int(inner_unresolved),
        "proj_triggered_count": int(proj_count),
        "proj_triggered_rate": float(proj_count / inner),
        "proj_mean_ms": float(np.mean(proj_times_ms)) if proj_times_ms else 0.0,
        "proj_p95_ms": float(np.percentile(proj_times_ms, 95)) if proj_times_ms else 0.0,
        "proj_mean_l1": float(np.mean(proj_l1s)) if proj_l1s else 0.0,
        "empty_tier_fills": int(empty_fills_total),
        "mean_nodes_per_draw": float(np.mean(nodes_list)) if nodes_list else 0.0,
        "max_nodes_per_draw": int(np.max(nodes_list)) if nodes_list else 0,
        "elapsed_s": time.perf_counter() - state["t_start"],
        "reason": fail_reason or "OK",
    }
    if state["baselines"] is not None:
        out["baselines"] = state["baselines"]
    if return_draws:
        out["draws"] = {
            "L": L_arr.tolist(),
            "U": U_arr.tolist(),
            "d_proj": d_proj_arr.tolist(),
            "d_raw": d_raw_arr.tolist(),
        }
    return out


def solve_dataset(
    bridge,
    target,
    indices,
    delta: float,
    tier: str,
    y_bounds: tuple[float, float],
    inner: int = 500,
    replicate_timeout: float | None = 15.0,
    node_timeout: float = 2.0,
    eps_grid: float = EPSILON_GRID,
    cell_id: str = "REAL",
    rep: int = 0,
    c_true: float | None = None,
    executor=None,
    chunks: int = 1,
    compute_baselines: bool = False,
    return_draws: bool = False,
) -> dict:
    """Generic certified finite-sample solver for both simulation replicates & real cohorts."""
    early, state, chunk_args = prepare_dataset_jobs(
        bridge, target, indices,
        delta=delta, tier=tier, y_bounds=y_bounds,
        inner=inner, replicate_timeout=replicate_timeout, node_timeout=node_timeout,
        eps_grid=eps_grid, cell_id=cell_id, rep=rep, c_true=c_true,
        chunks=chunks, compute_baselines=compute_baselines,
    )
    if early is not None:
        return early
    if executor is None:
        parts = [_solve_draw_chunk(ca) for ca in chunk_args]
    else:
        futs = [executor.submit(_solve_draw_chunk, ca) for ca in chunk_args]
        parts = [f.result() for f in futs]
    return finalize_dataset_parts(state, parts, return_draws=return_draws)


def run_replicate(
    key: str,
    rep: int,
    inner: int = 500,
    replicate_timeout: float = 15.0,
    node_timeout: float = 2.0,
    eps_grid: float = EPSILON_GRID,
    tier_override: str | None = None,
    delta_override: float | None = None,
    executor=None,
    chunks: int = 1,
    compute_baselines: bool = False,
) -> dict:
    """Execute one complete simulation replicate with B_inner donor cluster bootstrap."""
    from .dgp import CELLS, generate

    cell = CELLS[key]
    delta = float(cell["delta_spec"] if delta_override is None else delta_override)
    tier = cell["tier"] if tier_override is None else tier_override
    y_bounds = tuple(cell["Y_support"])
    c_true = float(cell["C_true"])

    bridge, target, indices = generate(key, rep)
    return solve_dataset(
        bridge, target, indices,
        delta=delta, tier=tier, y_bounds=y_bounds,
        inner=inner, replicate_timeout=replicate_timeout, node_timeout=node_timeout,
        eps_grid=eps_grid, cell_id=key, rep=rep, c_true=c_true,
        executor=executor, chunks=chunks, compute_baselines=compute_baselines,
    )


# Backward-compatible alias
replicate = run_replicate
