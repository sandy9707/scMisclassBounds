"""GSE194122 Multi-Site Cross-Platform Proxy Drift and Semi-Synthetic Containment Analysis.

Evaluates cross-site transition-matrix variation (within-donor repeated controls and disjoint donors)
and five semi-synthetic multi-site instances across CITE-seq and Multiome bone marrow cohorts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO_SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(REPO_SRC))

from kitagawa_bounds import decision_rules as gates
from kitagawa_bounds import solver
from kitagawa_bounds import global_endpoints as ge
from kitagawa_bounds import global_projection as gp


# Frozen external canonical marker panels (strictly disjoint D and Y, D intersect Y = empty)
CITE_COMPARTMENTS = {
    "Monocytes": {
        "cell_types": ["CD14+ Mono", "CD16+ Mono"],
        "Z_rule": "ADT_CD14_CLR > ADT_CD16_CLR (zero-parameter classical vs non-classical surface gate)",
        "Z_adt_pos": "CD14",
        "Z_adt_neg": "CD16",
        "D_pos": ["CD14", "S100A8", "S100A9", "LYZ", "VCAN", "FCN1"],
        "D_neg": ["FCGR3A", "MS4A7", "CDKN1C", "LST1", "LILRB1", "RHOC"],
        "Y_pos": ["IL1B", "TNF", "CXCL8", "CCL3", "CCL4", "NFKBIA", "TNFAIP3", "SOD2", "NAMPT", "PTGS2", "IFI30", "TYMP"],
        "Y_neg": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "CD74", "CST3", "AIF1", "C1QA"],
    },
    "CD4_T": {
        "cell_types_prefix": "CD4+ T",
        "Z_rule": "ADT_CD45RA_CLR > ADT_CD45RO_CLR (zero-parameter naive vs memory surface gate)",
        "Z_adt_pos": "CD45RA",
        "Z_adt_neg": "CD45RO",
        "D_pos": ["CCR7", "SELL", "TCF7", "LEF1", "MAL", "FHIT"],
        "D_neg": ["S100A4", "ANXA1", "IL32", "LGALS1", "CCL5", "GZMK"],
        "Y_pos": ["RPL13", "RPS18", "RPS12", "RPL10", "RPS6", "EEF1A1", "NPM1", "LDHB", "NOSIP", "PIK3IP1"],
        "Y_neg": ["CD69", "FOS", "JUN", "DUSP1", "ZFP36", "TNFAIP3", "NFKBIA", "CXCR4", "LMNA", "VIM"],
    },
    "NK_cells": {
        "cell_types": ["NK", "NK CD158e1+"],
        "Z_rule": "ADT_CD57_CLR >= 1.0 (zero-parameter mature CD57+ NK surface gate matching GSE214546)",
        "Z_adt_single": "CD57",
        "Z_adt_thresh": 1.0,
        "D_pos": ["FGFBP2", "FCGR3A", "GZMB", "PRF1", "SPON2", "CX3CR1"],
        "D_neg": ["NCAM1", "SELL", "XCL1", "XCL2", "GZMK", "IL7R"],
        "Y_pos": ["NKG7", "GNLY", "GZMA", "KLRD1", "TYROBP", "FCER1G", "CST7", "CCL5", "S1PR5", "ZEB2"],
        "Y_neg": ["TCF7", "KLRC1", "CCR7", "GPR183", "LTB", "CD2", "CD7", "KLF2", "FOXO1", "ID3"],
    },
}

MULTIOME_COMPARTMENTS = {
    "Monocytes": {
        "cell_types": ["CD14+ Mono", "CD16+ Mono"],
        "Z_positive_labels": ["CD14+ Mono"],
        "D_pos": ["CD14", "S100A8", "S100A9", "LYZ", "VCAN", "FCN1"],
        "D_neg": ["FCGR3A", "MS4A7", "CDKN1C", "LST1", "LILRB1", "RHOC"],
        "Y_pos": ["IL1B", "TNF", "CXCL8", "CCL3", "CCL4", "NFKBIA", "TNFAIP3", "SOD2", "NAMPT", "PTGS2", "IFI30", "TYMP"],
        "Y_neg": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "CD74", "CST3", "AIF1", "C1QA"],
    },
    "CD4_T": {
        "cell_types": ["CD4+ T naive", "CD4+ T activated"],
        "Z_positive_labels": ["CD4+ T naive"],
        "D_pos": ["CCR7", "SELL", "TCF7", "LEF1", "MAL", "FHIT"],
        "D_neg": ["S100A4", "ANXA1", "IL32", "LGALS1", "CCL5", "GZMK"],
        "Y_pos": ["RPL13", "RPS18", "RPS12", "RPL10", "RPS6", "EEF1A1", "NPM1", "LDHB", "NOSIP", "PIK3IP1"],
        "Y_neg": ["CD69", "FOS", "JUN", "DUSP1", "ZFP36", "TNFAIP3", "NFKBIA", "CXCR4", "LMNA", "VIM"],
    },
}


def read_h5ad_components(path: Path):
    """Memory-efficient h5py reader for NeurIPS 2021 processed h5ad (CSR layers/counts + obs + var)."""
    with h5py.File(path, "r") as f:
        cats = f["obs"]["__categories"]
        def rcat(k):
            v = [x.decode() if isinstance(x, bytes) else str(x) for x in cats[k][:]]
            return [v[i] for i in f["obs"][k][:]]
        obs = pd.DataFrame({
            "Site": rcat("Site"),
            "DonorID": [str(x) for x in f["obs"]["DonorID"][:]],
            "DonorAge": f["obs"]["DonorAge"][:],
            "batch": rcat("batch"),
            "cell_type": rcat("cell_type"),
        })
        vcats = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var"]["__categories"]["feature_types"][:]]
        ft = np.array([vcats[i] for i in f["var"]["feature_types"][:]])
        vnames = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["var"]["_index"][:]])

        # Load sparse CSR counts
        grp = f["layers"]["counts"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        n_cells = len(obs)
        n_vars = len(vnames)
        X_counts = sp.csr_matrix((data, indices, indptr), shape=(n_cells, n_vars))
    return obs, vnames, ft, X_counts


def log1p_cp10k_subset(X_gex: sp.csr_matrix, row_mask: np.ndarray) -> sp.csr_matrix:
    sub = X_gex[row_mask].tocsr().astype(np.float32, copy=True)
    rs = np.asarray(sub.sum(axis=1)).ravel()
    sc = np.where(rs > 0, 1e4 / np.maximum(rs, 1.0), 0.0).astype(np.float32)
    sub.data *= np.repeat(sc, np.diff(sub.indptr))
    np.log1p(sub.data, out=sub.data)
    return sub


def adt_clr_dense(X_adt: sp.csr_matrix, row_mask: np.ndarray) -> np.ndarray:
    arr = X_adt[row_mask].toarray().astype(np.float64)
    x = np.log1p(arr)
    return x - x.mean(axis=1, keepdims=True)


def score_panel(X_log: sp.csr_matrix, vmap: dict[str, int], pos: list[str], neg: list[str]):
    pi = [vmap[g] for g in pos if g in vmap]
    ni = [vmap[g] for g in neg if g in vmap]
    pm = np.asarray(X_log[:, pi].mean(axis=1)).ravel() if pi else np.zeros(X_log.shape[0])
    nm = np.asarray(X_log[:, ni].mean(axis=1)).ravel() if ni else np.zeros(X_log.shape[0])
    return (pm - nm).astype(np.float64), len(pi), len(ni)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def assign_tiers(p: np.ndarray) -> np.ndarray:
    out = np.full(len(p), 2, dtype=np.int8)
    out[(p >= 0.30) & (p < 0.70)] = 1
    out[p >= 0.70] = 0
    return out


def donor_equal_transition(df_sub: pd.DataFrame) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute donor-equal ratio T_hat (2x3), pi_Z, and marginal r (3,) across donors in df_sub."""
    tabs = []
    pis = []
    rs = []
    for _, g in df_sub.groupby("DonorID"):
        z = g["Z"].to_numpy()
        d = g["D_tier"].to_numpy()
        tab = np.zeros((2, 3), dtype=np.float64)
        for zi, zv in enumerate((1, 0)):
            for h in range(3):
                tab[zi, h] = float(np.mean((z == zv) & (d == h)))
        tabs.append(tab)
        pis.append(float(z.mean()))
        rs.append(np.array([(d == h).mean() for h in range(3)], dtype=np.float64))
    arr = np.asarray(tabs, dtype=np.float64)
    T = np.zeros((2, 3), dtype=np.float64)
    for zi in range(2):
        mv = arr[:, zi, :].sum(1).mean()
        T[zi] = arr[:, zi, :].mean(0) / mv if mv > 1e-9 else np.nan
    return T, float(np.mean(pis)), np.mean(rs, axis=0)


def oracle_and_naive_point(target_donors, soft_donors, bridge_T):
    """Exact donor-equal point estimates for Oracle-Z, naive hard-label, soft-label, CI-corrected."""
    def _kit(pairs):
        # pairs[a] = list of (p_z_i, m1_i, m0_i, y_i)
        vals = []
        for a in range(2):
            arr = np.asarray(pairs[a], dtype=np.float64)
            p_a, m1, m0, y_a = arr.mean(0)
            if not (1e-6 < p_a < 1.0 - 1e-6):
                return np.nan, np.nan, np.nan
            vals.append((p_a, m0 / (1.0 - p_a), m1 / p_a, y_a))
        c, w, d = gates.kitagawa(vals[0][0], vals[1][0], vals[0][1], vals[0][2], vals[1][1], vals[1][2])
        return float(c), float(w), float(d)

    oz_p = [[(float(z.mean()), float((z * y).mean()), float(((1 - z) * y).mean()), float(y.mean())) for z, _, y in target_donors[a]] for a in range(2)]
    nh_p = [[(float((d == 0).mean()), float(((d == 0) * y).mean()), float(((d != 0) * y).mean()), float(y.mean())) for _, d, y in target_donors[a]] for a in range(2)]
    sl_p = [[(float(ps.mean()), float((ps * y).mean()), float(((1 - ps) * y).mean()), float(y.mean())) for ps, y in soft_donors[a]] for a in range(2)]

    c_oz, w_oz, d_tot = _kit(oz_p)
    c_nh, _, _ = _kit(nh_p)
    c_sl, _, _ = _kit(sl_p)

    # CI-corrected
    se = float(bridge_T[0, 0])
    sp = float(bridge_T[1, 1] + bridge_T[1, 2])
    J = se + sp - 1.0
    c_ci = np.nan
    if np.isfinite(J) and abs(J) > 1e-4:
        arms = []
        ok = True
        for a in range(2):
            r_h = float(np.mean([(d == 0).mean() for _, d, _ in target_donors[a]]))
            m_h = float(np.mean([((d == 0) * y).mean() for _, d, y in target_donors[a]]))
            m_l = float(np.mean([((d != 0) * y).mean() for _, d, y in target_donors[a]]))
            pi_a = (r_h - (1.0 - sp)) / J
            if not (1e-3 < pi_a < 1.0 - 1e-3):
                ok = False
                break
            e_y1 = (sp * m_h - (1.0 - sp) * m_l) / J
            e_y0 = (se * m_l - (1.0 - se) * m_h) / J
            arms.append((pi_a, e_y0 / (1.0 - pi_a), e_y1 / pi_a))
        if ok:
            c_ci = float(gates.kitagawa(arms[0][0], arms[1][0], arms[0][1], arms[0][2], arms[1][1], arms[1][2])[0])

    return {
        "Delta": round(d_tot, 6) if np.isfinite(d_tot) else None,
        "Oracle_Z_C": round(c_oz, 6) if np.isfinite(c_oz) else None,
        "Oracle_Z_W": round(w_oz, 6) if np.isfinite(w_oz) else None,
        "Naive_Hard_C": round(c_nh, 6) if np.isfinite(c_nh) else None,
        "Soft_Label_C": round(c_sl, 6) if np.isfinite(c_sl) else None,
        "CI_Corrected_C": round(c_ci, 6) if np.isfinite(c_ci) else None,
    }


def analyze_compartment_site_drift(df: pd.DataFrame, comp_name: str, assay: str, dup_donors: set[str], grid_points: list[float]) -> dict:
    """Measure cross-site proxy drift (disjoint unique donors AND within-donor technical replicates)
    and run site-held-out point-estimate certified partial identification + semi-synthetic drift test."""
    sites = sorted(df["Site"].unique().tolist())

    # 1. Per-site stats excluding cross-site duplicate donors (single-role isolation)
    disjoint_df = df[~df["DonorID"].isin(dup_donors)].copy()
    site_stats = {}
    site_T = {}
    for s in sites:
        sub = disjoint_df[disjoint_df["Site"] == s]
        donors_s = sorted(sub["DonorID"].unique().tolist())
        counts_s = sub["DonorID"].value_counts().to_dict()
        T_s, pi_s, r_s = donor_equal_transition(sub)
        site_T[s] = T_s
        site_stats[s] = {
            "unique_donors": donors_s,
            "n_unique_donors": len(donors_s),
            "cell_counts": {k: int(v) for k, v in counts_s.items()},
            "all_pass_n_min_20": bool(all(v >= 20 for v in counts_s.values())),
            "pi_Z": round(pi_s, 6),
            "r_HGL": [round(float(x), 6) for x in r_s],
            "T_Z1_HGL": [round(float(x), 6) for x in T_s[0]],
            "T_Z0_HGL": [round(float(x), 6) for x in T_s[1]],
            "Se": round(float(T_s[0, 0]), 6),
            "Sp": round(float(T_s[1, 1] + T_s[1, 2]), 6),
            "Youden_J": round(float(T_s[0, 0] + T_s[1, 1] + T_s[1, 2] - 1.0), 6),
            "mean_Y": round(float(sub.groupby("DonorID")["Y"].mean().mean()), 6),
        }

    # Pairwise cross-site L_inf transition drift (disjoint donors)
    pairwise_disjoint = []
    for i, s1 in enumerate(sites):
        for s2 in sites[i + 1:]:
            d_linf = float(np.nanmax(np.abs(site_T[s2] - site_T[s1])))
            d_se = float(abs(site_T[s2][0, 0] - site_T[s1][0, 0]))
            d_sp = float(abs((site_T[s2][1, 1] + site_T[s2][1, 2]) - (site_T[s1][1, 1] + site_T[s1][1, 2])))
            d_pi = float(abs(site_stats[s2]["pi_Z"] - site_stats[s1]["pi_Z"]))
            pairwise_disjoint.append({
                "site_pair": f"{s1}_vs_{s2}",
                "delta_Linf_3col": round(d_linf, 6),
                "delta_Se": round(d_se, 6),
                "delta_Sp": round(d_sp, 6),
                "delta_pi_Z": round(d_pi, 6),
            })

    # 2. Within-donor pure technical site-drift benchmark (holding donor 15078 / 18303 fixed!)
    within_donor_drift = {}
    for dup in sorted(dup_donors):
        sub_d = df[df["DonorID"] == dup]
        if len(sub_d) == 0:
            continue
        dsites = sorted(sub_d["Site"].unique().tolist())
        per_s = {}
        Ts = {}
        for s in dsites:
            g = sub_d[sub_d["Site"] == s]
            T_ds, pi_ds, r_ds = donor_equal_transition(g)
            Ts[s] = T_ds
            per_s[s] = {
                "n_cells": int(len(g)),
                "pi_Z": round(pi_ds, 6),
                "Se": round(float(T_ds[0, 0]), 6),
                "Sp": round(float(T_ds[1, 1] + T_ds[1, 2]), 6),
                "T_Z1_HGL": [round(float(x), 6) for x in T_ds[0]],
                "T_Z0_HGL": [round(float(x), 6) for x in T_ds[1]],
                "mean_Y": round(float(g["Y"].mean()), 6),
            }
        pairs = []
        for i, s1 in enumerate(dsites):
            for s2 in dsites[i + 1:]:
                pairs.append({
                    "site_pair": f"{s1}_vs_{s2}",
                    "pure_technical_delta_Linf": round(float(np.nanmax(np.abs(Ts[s2] - Ts[s1]))), 6),
                    "pure_technical_delta_pi_Z": round(float(abs(per_s[s2]["pi_Z"] - per_s[s1]["pi_Z"])), 6),
                })
        within_donor_drift[dup] = {
            "sites": per_s,
            "pairwise_technical_drift": pairs,
            "max_technical_delta_Linf": round(max((p["pure_technical_delta_Linf"] for p in pairs), default=0.0), 6),
        }

    # 3. Site-held-out descriptive partial-identification checks:
    #    (a) Cross-site Bridge vs A0 (Bridge=site_b, A0=site_a0, A1=other sites): documents bridge-to-A0
    #        non-transferability when bridge itself comes from a different site.
    #    (b) Same-site Bridge vs Held-out-Site A1 (Bridge=15078@site_k, A0=disjoint unique donors@site_k,
    #        A1=disjoint unique donors@held-out sites; strictly zero donor overlap across all 3 roles!).
    triplet_results = []
    if len(sites) >= 4:
        for b_site, a0_site, a1_sites in [
            ("site1", "site2", ["site3", "site4"]),
            ("site2", "site1", ["site3", "site4"]),
            ("site4", "site3", ["site1", "site2"]),
        ]:
            b_sub = disjoint_df[disjoint_df["Site"] == b_site]
            a0_sub = disjoint_df[disjoint_df["Site"] == a0_site]
            a1_sub = disjoint_df[disjoint_df["Site"].isin(a1_sites)]
            if b_sub["DonorID"].nunique() < 1 or a0_sub["DonorID"].nunique() < 1 or a1_sub["DonorID"].nunique() < 1:
                continue

            T_b, _, _ = donor_equal_transition(b_sub)
            T_a0, _, _ = donor_equal_transition(a0_sub)
            T_a1, _, _ = donor_equal_transition(a1_sub)
            emp_drift_a0 = float(np.nanmax(np.abs(T_a0 - T_b)))
            emp_drift = float(np.nanmax(np.abs(T_a1 - T_b)))

            def _to_donors(sdf):
                td, sd = [], []
                for _, g in sdf.groupby("DonorID"):
                    td.append((g["Z"].to_numpy(dtype=np.int8), g["D_tier"].to_numpy(dtype=np.int8), g["Y"].to_numpy(dtype=np.float64)))
                    sd.append((g["p_soft"].to_numpy(dtype=np.float64), g["Y"].to_numpy(dtype=np.float64)))
                return td, sd

            t0, s0 = _to_donors(a0_sub)
            t1, s1 = _to_donors(a1_sub)
            target = [t0, t1]
            soft_d = [s0, s1]
            pts = oracle_and_naive_point(target, soft_d, T_b)
            profs, r_hat, M_hat, _ = ge.build_profiles_from_donors(target)

            # Use +/- 0.05 descriptive bridge tolerance box around T_b to separate bridge-to-A0 vs A1 drift,
            # while also recording exact point feasibility (zero-width T_b)
            pt_feas_zero = gp.certify_box_compatibility(r_hat, r_hat, T_b, T_b, 0.30, tier="Tier 1")["status"]
            triplet_results.append({
                "role_split": f"Bridge={b_site} | A0={a0_site} | A1={'+'.join(a1_sites)}",
                "n_donors": {"bridge": int(b_sub["DonorID"].nunique()), "A0": len(t0), "A1": len(t1)},
                "empirical_drift_Linf_bridge_to_A0": round(emp_drift_a0, 6),
                "empirical_drift_Linf_bridge_to_A1": round(emp_drift, 6),
                "exact_point_bridge_feas_at_delta_030": pt_feas_zero,
                "point_comparators": pts,
            })

    # 4. Semi-synthetic controlled composition-shift benchmark using REAL cell distributions + REAL cross-site T drift
    # Construct independent bridge (N_bridge=16 from real Site1+2 cells), A=0 target (N_0=16, pi_0=0.25 from real Site1+2),
    # and A=1 target (N_1=16, pi_1=0.70 from real Site3+4 cells), so A=0 matches bridge distribution while A=1 carries
    # REAL empirical cross-site proxy drift (T_site34 - T_site12), evaluated with exact solver bridge box Theta_B!
    semisyn = None
    s12 = disjoint_df[disjoint_df["Site"].isin(["site1", "site2"])]
    s34 = disjoint_df[disjoint_df["Site"].isin(["site3", "site4"])]
    if len(s12) >= 200 and len(s34) >= 200:
        def _pooled_T(sdf):
            T = np.zeros((2, 3), dtype=np.float64)
            z = sdf["Z"].to_numpy()
            d = sdf["D_tier"].to_numpy()
            for zi, zv in enumerate((1, 0)):
                m = (z == zv)
                for h in range(3):
                    T[zi, h] = float(np.mean(d[m] == h)) if np.any(m) else np.nan
            return T

        T_pool_12 = _pooled_T(s12)
        T_pool_34 = _pooled_T(s34)
        real_drift_ss = float(np.nanmax(np.abs(T_pool_34 - T_pool_12)))
        rng = np.random.default_rng(2026122900 + abs(hash(comp_name)) % 1000)

        def _resample_arm(src_df, pi_target, n_donors_syn=16, n_cells_per_d=400):
            z1_pool = src_df[src_df["Z"] == 1]
            z0_pool = src_df[src_df["Z"] == 0]
            if len(z1_pool) < 20 or len(z0_pool) < 20:
                return None, None, None
            td, sd, btabs = [], [], []
            n1_c = int(round(n_cells_per_d * pi_target))
            n0_c = n_cells_per_d - n1_c
            for _ in range(n_donors_syn):
                i1 = rng.integers(0, len(z1_pool), size=n1_c)
                i0 = rng.integers(0, len(z0_pool), size=n0_c)
                sub1 = z1_pool.iloc[i1]
                sub0 = z0_pool.iloc[i0]
                z_arr = np.concatenate([sub1["Z"].to_numpy(dtype=np.int8), sub0["Z"].to_numpy(dtype=np.int8)])
                d_arr = np.concatenate([sub1["D_tier"].to_numpy(dtype=np.int8), sub0["D_tier"].to_numpy(dtype=np.int8)])
                y_arr = np.concatenate([sub1["Y"].to_numpy(dtype=np.float64), sub0["Y"].to_numpy(dtype=np.float64)])
                p_arr = np.concatenate([sub1["p_soft"].to_numpy(dtype=np.float64), sub0["p_soft"].to_numpy(dtype=np.float64)])
                td.append((z_arr, d_arr, y_arr))
                sd.append((p_arr, y_arr))
                tab = np.zeros((2, 3), dtype=np.float64)
                for zi, zv in enumerate((1, 0)):
                    for h in range(3):
                        tab[zi, h] = float(np.mean((z_arr == zv) & (d_arr == h)))
                btabs.append(tab)
            return td, sd, np.asarray(btabs, dtype=np.float64)

        _, _, bridge_ss = _resample_arm(s12, 0.35, n_donors_syn=16, n_cells_per_d=400)
        t0_ss, s0_ss, _ = _resample_arm(s12, 0.25, n_donors_syn=16, n_cells_per_d=400)
        t1_ss, s1_ss, _ = _resample_arm(s34, 0.70, n_donors_syn=16, n_cells_per_d=400)
        if bridge_ss is not None and t0_ss is not None and t1_ss is not None:
            b_est_ss = solver.bridge_estimate(bridge_ss, tier="Tier 1")
            pts_ss = oracle_and_naive_point([t0_ss, t1_ss], [s0_ss, s1_ss], b_est_ss["estimate"])
            profs_ss, r_ss, M_ss, _ = ge.build_profiles_from_donors([t0_ss, t1_ss])
            ss_tiers = {}
            for tier in ("Tier 0", "Tier 1", "Tier 2"):
                b_t = solver.bridge_estimate(bridge_ss, tier=tier)
                tb_lo, tb_hi = b_t["lo"], b_t["hi"]
                rows = []
                for d in grid_points:
                    proj = gp.check_r_feasible_and_project(r_ss, tb_lo, tb_hi, d, tier=tier, t0_est=b_t["estimate"])
                    if proj["status"] != "CERTIFIED":
                        rows.append({"delta": d, "status": proj["status"], "projected": False, "C_L": None, "C_U": None, "covers_true_C": False})
                        continue
                    if proj["projected"]:
                        profs_u, r_u, M_u, _ = ge.build_profiles_from_donors([t0_ss, t1_ss], reweight_r=proj["r_tilde"])
                    else:
                        profs_u, r_u, M_u = profs_ss, r_ss, M_ss
                    ep = ge.certify_fixed_p_endpoints(
                        profs_u, r_u, M_u, (-1.0, 1.0), tb_lo, tb_hi, d, tier=tier,
                        eps_grid=0.01, node_timeout=5.0, deadline=None,
                        seed_witness=proj.get("witness"),
                    )
                    cl, cu = ep["L"], ep["U"]
                    cov = bool(cl is not None and cu is not None and pts_ss["Oracle_Z_C"] is not None and (cl - 1e-6 <= pts_ss["Oracle_Z_C"] <= cu + 1e-6))
                    rows.append({
                        "delta": d, "status": ep["status"], "projected": bool(proj["projected"]),
                        "proj_l1": round(float(proj["l1_dist"]), 6),
                        "C_L": None if cl is None else round(float(cl), 6),
                        "C_U": None if cu is None else round(float(cu), 6),
                        "covers_true_C": cov,
                    })
                ss_tiers[tier] = {
                    "first_unprojected_delta": next((r["delta"] for r in rows if r["status"] == "CERTIFIED" and not r["projected"]), None),
                    "first_delta_covering_true_C": next((r["delta"] for r in rows if r["covers_true_C"]), None),
                    "curve": rows,
                }
            semisyn = {
                "design": "Semi-synthetic composition shift (independent N_b=16 bridge & N_0=16 pi_0=0.25 from real Site1+2 cells -> N_1=16 pi_1=0.70 from real Site3+4 cells; real empirical cross-site proxy drift)",
                "real_cross_site_drift_Linf": round(real_drift_ss, 6),
                "T_pool_site12": np.round(T_pool_12, 4).tolist(),
                "T_pool_site34": np.round(T_pool_34, 4).tolist(),
                "comparators": pts_ss,
                "tiers": ss_tiers,
            }

    return {
        "assay": assay,
        "compartment": comp_name,
        "total_cells": int(len(df)),
        "disjoint_cells": int(len(disjoint_df)),
        "excluded_cross_site_duplicate_donors": sorted(dup_donors),
        "per_site_disjoint_stats": site_stats,
        "pairwise_disjoint_site_drift": pairwise_disjoint,
        "max_disjoint_site_drift_Linf": round(max((p["delta_Linf_3col"] for p in pairwise_disjoint), default=0.0), 6),
        "within_donor_technical_drift": within_donor_drift,
        "site_held_out_triplets": triplet_results,
        "semi_synthetic_shift_benchmark": semisyn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    grid_points = [round(0.02 * i, 2) for i in range(16)]  # 0.00, 0.02, ..., 0.30

    cite_path = args.data_dir / "GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad"
    multi_path = args.data_dir / "GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad"

    summary = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "positioning": "Descriptive site-held-out cross-site proxy-drift audit & semi-synthetic stress validation (Supplementary Methods S4). NEVER independent donor-bootstrap coverage.",
        "obs_reconciliation": {},
        "cite_compartments": {},
        "multiome_compartments": {},
    }

    # ------------------------------------------------------------------
    # 1. CITE-seq (90,261 cells, 13,953 GEX + 134 ADT)
    # ------------------------------------------------------------------
    print("[GSE194122] Loading CITE-seq h5ad ...", flush=True)
    c_obs, c_var, c_ft, c_X = read_h5ad_components(cite_path)
    gex_mask = (c_ft == "GEX")
    adt_mask = (c_ft == "ADT")
    X_gex = c_X[:, gex_mask].tocsr()
    X_adt = c_X[:, adt_mask].tocsr()
    gex_names = c_var[gex_mask].tolist()
    adt_names = c_var[adt_mask].tolist()
    gex_map = {g: i for i, g in enumerate(gex_names)}
    adt_map = {a: i for i, a in enumerate(adt_names)}

    c_donor_sites = c_obs.groupby("DonorID")["Site"].nunique().to_dict()
    c_dups = {d for d, ns in c_donor_sites.items() if ns > 1}
    summary["obs_reconciliation"]["CITE"] = {
        "n_cells": int(len(c_obs)),
        "n_unique_donors": int(c_obs["DonorID"].nunique()),
        "n_site_donor_libraries": int(c_obs.groupby(["Site", "DonorID"]).ngroups),
        "cross_site_duplicate_donors": sorted(c_dups),
        "unique_donors_per_site_excl_dups": {
            s: int(c_obs[(c_obs["Site"] == s) & (~c_obs["DonorID"].isin(c_dups))]["DonorID"].nunique())
            for s in sorted(c_obs["Site"].unique())
        },
        "n_gex_features": int(gex_mask.sum()),
        "n_adt_features": int(adt_mask.sum()),
    }
    print("[CITE RECON]", json.dumps(summary["obs_reconciliation"]["CITE"]), flush=True)

    for cname, cfg in CITE_COMPARTMENTS.items():
        if "cell_types" in cfg:
            rmask = c_obs["cell_type"].isin(cfg["cell_types"]).to_numpy()
        else:
            rmask = c_obs["cell_type"].str.startswith(cfg["cell_types_prefix"]).to_numpy()

        X_log = log1p_cp10k_subset(X_gex, rmask)
        adt_c = adt_clr_dense(X_adt, rmask)
        if "Z_adt_single" in cfg:
            z = (adt_c[:, adt_map[cfg["Z_adt_single"]]] >= cfg["Z_adt_thresh"]).astype(np.int8)
        else:
            z = (adt_c[:, adt_map[cfg["Z_adt_pos"]]] > adt_c[:, adt_map[cfg["Z_adt_neg"]]]).astype(np.int8)

        d_raw, dp, dn = score_panel(X_log, gex_map, cfg["D_pos"], cfg["D_neg"])
        p_soft = sigmoid(d_raw)
        d_tier = assign_tiers(p_soft)
        y_raw, yp, yn = score_panel(X_log, gex_map, cfg["Y_pos"], cfg["Y_neg"])
        y_clip = np.clip(y_raw, -1.0, 1.0)
        assert set(cfg["D_pos"] + cfg["D_neg"]).isdisjoint(cfg["Y_pos"] + cfg["Y_neg"]), "D and Y must be strictly disjoint"

        df_c = c_obs.loc[rmask, ["Site", "DonorID", "batch", "cell_type"]].copy().reset_index(drop=True)
        df_c["Z"] = z
        df_c["p_soft"] = p_soft
        df_c["D_tier"] = d_tier
        df_c["Y_unclipped"] = y_raw
        df_c["Y"] = y_clip
        res = analyze_compartment_site_drift(df_c, cname, "CITE", c_dups, grid_points)
        res["panel_mapping"] = {
            "D_mapped": f"{dp}+{dn}/{len(cfg['D_pos'])+len(cfg['D_neg'])}",
            "Y_mapped": f"{yp}+{yn}/{len(cfg['Y_pos'])+len(cfg['Y_neg'])}",
            "D_Y_overlap": 0,
            "frac_Y_clipped": round(float((np.abs(y_raw) > 1.0).mean()), 6),
        }
        summary["cite_compartments"][cname] = res
        print(
            f"[CITE {cname:10s}] n={len(df_c)} | max_disjoint_drift={res['max_disjoint_site_drift_Linf']:.4f} | "
            f"15078_tech_drift={res['within_donor_technical_drift'].get('15078', {}).get('max_technical_delta_Linf')}",
            flush=True,
        )

    del c_obs, c_X, X_gex, X_adt

    # ------------------------------------------------------------------
    # 2. Multiome (69,249 cells, 13,431 GEX + 116,490 ATAC peaks)
    # ------------------------------------------------------------------
    print("[GSE194122] Loading Multiome h5ad ...", flush=True)
    m_obs, m_var, m_ft, m_X = read_h5ad_components(multi_path)
    mgex_mask = (m_ft == "GEX")
    mX_gex = m_X[:, mgex_mask].tocsr()
    mgex_names = m_var[mgex_mask].tolist()
    mgex_map = {g: i for i, g in enumerate(mgex_names)}

    m_donor_sites = m_obs.groupby("DonorID")["Site"].nunique().to_dict()
    m_dups = {d for d, ns in m_donor_sites.items() if ns > 1}
    summary["obs_reconciliation"]["MULTIOME"] = {
        "n_cells": int(len(m_obs)),
        "n_unique_donors": int(m_obs["DonorID"].nunique()),
        "n_site_donor_libraries": int(m_obs.groupby(["Site", "DonorID"]).ngroups),
        "cross_site_duplicate_donors": sorted(m_dups),
        "unique_donors_per_site_excl_dups": {
            s: int(m_obs[(m_obs["Site"] == s) & (~m_obs["DonorID"].isin(m_dups))]["DonorID"].nunique())
            for s in sorted(m_obs["Site"].unique())
        },
        "n_gex_features": int(mgex_mask.sum()),
        "n_atac_features": int((m_ft == "ATAC").sum()),
    }
    print("[MULTIOME RECON]", json.dumps(summary["obs_reconciliation"]["MULTIOME"]), flush=True)

    for cname, cfg in MULTIOME_COMPARTMENTS.items():
        rmask = m_obs["cell_type"].isin(cfg["cell_types"]).to_numpy()
        X_log = log1p_cp10k_subset(mX_gex, rmask)
        z = m_obs.loc[rmask, "cell_type"].isin(cfg["Z_positive_labels"]).to_numpy(dtype=np.int8)
        d_raw, dp, dn = score_panel(X_log, mgex_map, cfg["D_pos"], cfg["D_neg"])
        p_soft = sigmoid(d_raw)
        d_tier = assign_tiers(p_soft)
        y_raw, yp, yn = score_panel(X_log, mgex_map, cfg["Y_pos"], cfg["Y_neg"])
        y_clip = np.clip(y_raw, -1.0, 1.0)

        df_m = m_obs.loc[rmask, ["Site", "DonorID", "batch", "cell_type"]].copy().reset_index(drop=True)
        df_m["Z"] = z
        df_m["p_soft"] = p_soft
        df_m["D_tier"] = d_tier
        df_m["Y_unclipped"] = y_raw
        df_m["Y"] = y_clip
        res = analyze_compartment_site_drift(df_m, cname, "MULTIOME", m_dups, grid_points)
        res["panel_mapping"] = {
            "D_mapped": f"{dp}+{dn}/{len(cfg['D_pos'])+len(cfg['D_neg'])}",
            "Y_mapped": f"{yp}+{yn}/{len(cfg['Y_pos'])+len(cfg['Y_neg'])}",
            "D_Y_overlap": 0,
            "frac_Y_clipped": round(float((np.abs(y_raw) > 1.0).mean()), 6),
        }
        summary["multiome_compartments"][cname] = res
        print(
            f"[MULTI {cname:10s}] n={len(df_m)} | max_disjoint_drift={res['max_disjoint_site_drift_Linf']:.4f} | "
            f"15078_tech_drift={res['within_donor_technical_drift'].get('15078', {}).get('max_technical_delta_Linf')} | "
            f"18303_tech_drift={res['within_donor_technical_drift'].get('18303', {}).get('max_technical_delta_Linf')}",
            flush=True,
        )

    summary["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out_json = args.output_dir / "gse194122_validation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write concise Markdown report
    lines = [
        "# GSE194122 Multi-Site Cross-Platform Variation and Semi-Synthetic Containment Report",
        "",
        f"- **Generated at**: `{summary['generated_at']}` (wall time `{summary['wall_seconds']}s`)",
        "- **Scope**: Descriptive multi-site proxy-drift audit and semi-synthetic containment analysis (not independent donor-bootstrap coverage).",
        "",
        "## 1. Donor Reconciliation and Cross-Site Repeat Isolation",
        "",
        f"- **CITE-seq**: {summary['obs_reconciliation']['CITE']['n_cells']:,} cells, {summary['obs_reconciliation']['CITE']['n_unique_donors']} unique donors / {summary['obs_reconciliation']['CITE']['n_site_donor_libraries']} site-donor libraries; cross-site repeated donors: {summary['obs_reconciliation']['CITE']['cross_site_duplicate_donors']}; disjoint donors per site: {summary['obs_reconciliation']['CITE']['unique_donors_per_site_excl_dups']}.",
        f"- **Multiome**: {summary['obs_reconciliation']['MULTIOME']['n_cells']:,} cells, {summary['obs_reconciliation']['MULTIOME']['n_unique_donors']} unique donors / {summary['obs_reconciliation']['MULTIOME']['n_site_donor_libraries']} site-donor libraries; cross-site repeated donors: {summary['obs_reconciliation']['MULTIOME']['cross_site_duplicate_donors']}; disjoint donors per site: {summary['obs_reconciliation']['MULTIOME']['unique_donors_per_site_excl_dups']}.",
        "",
        "## 2. Empirical Cross-Site Transition Variation and Semi-Synthetic Containment",
        "",
        "| Assay | Compartment | Total cells | Max disjoint delta_Linf | Donor 15078 delta_Linf | Donor 18303 delta_Linf | Semi-synthetic true delta_Linf | Oracle-Z C | Naive Hard C | Soft-Label C | CI-Corrected C | Tier 1 first containment delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sec_key, assay_lbl in (("cite_compartments", "CITE"), ("multiome_compartments", "MULTIOME")):
        for cname, res in summary[sec_key].items():
            d15 = res["within_donor_technical_drift"].get("15078", {}).get("max_technical_delta_Linf", "NA")
            d18 = res["within_donor_technical_drift"].get("18303", {}).get("max_technical_delta_Linf", "NA")
            ss = res.get("semi_synthetic_shift_benchmark") or {}
            sc = ss.get("comparators") or {}
            t1_cov = (ss.get("tiers") or {}).get("Tier 1", {}).get("first_delta_covering_true_C", "NA")
            lines.append(
                f"| {assay_lbl} | {cname} | {res['total_cells']:,} | {res['max_disjoint_site_drift_Linf']:.4f} | "
                f"{d15} | {d18} | {ss.get('real_cross_site_drift_Linf', 'NA')} | {sc.get('Oracle_Z_C', 'NA')} | "
                f"{sc.get('Naive_Hard_C', 'NA')} | {sc.get('Soft_Label_C', 'NA')} | {sc.get('CI_Corrected_C', 'NA')} | {t1_cov} |"
            )

    out_md = args.output_dir / "gse194122_validation_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[GSE194122_DONE] Wrote {out_json} and {out_md} in {summary['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
