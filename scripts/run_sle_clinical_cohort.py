"""Clinical Pure-RNA SLE Attribution Analysis (GSE314416 Healthy Bridge + GSE135779 SLE Target).

Evaluates certified partial identification breakdown frontiers across 14 clinical scenarios
and Tiers 0-2 (B = 2,000 paired donor-cluster resamples) compared with Naive Hard-Label,
Soft-Label, and CI-Corrected plug-in inversion.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO_SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(REPO_SRC))

from kitagawa_bounds import decision_rules as gates
from kitagawa_bounds import solver
from kitagawa_bounds import global_endpoints as ge
from kitagawa_bounds import global_projection as gp

CLIN_DIR = Path('data/clinical_sle')
PROTO_PATH = CLIN_DIR / 'clinical_protocol.json'
STROBE_PATH = CLIN_DIR / 'clinical_strobe_audit.json'
OUT_DIR = CLIN_DIR / 'results'
CKPT_DIR = OUT_DIR / 'checkpoints'


def audit_inputs(
    df_bridge: pd.DataFrame,
    df_target: pd.DataFrame,
    bridge_ids: list[str],
    hd_ids: list[str],
    sle_ids: list[str],
    n_min: int = 20,
) -> dict:
    """Enforce minimum cell floor (n_min=20) and cross-study donor disjointness: enforce n_min=20 per donor x compartment and zero cross-role overlap."""
    assert set(bridge_ids).isdisjoint(hd_ids), "Role leakage: bridge overlaps A0 target"
    assert set(bridge_ids).isdisjoint(sle_ids), "Role leakage: bridge overlaps A1 target"
    assert set(hd_ids).isdisjoint(sle_ids), "Role leakage: A0 overlaps A1"

    b_counts = df_bridge["donor_id"].value_counts().to_dict()
    t_counts = df_target["donor_id"].value_counts().to_dict()

    audit = {"n_min": n_min, "dropped_donors": [], "roles": {}}
    for rname, ids, cmap in (
        ("A0_bridge", bridge_ids, b_counts),
        ("A0_target_HD", hd_ids, t_counts),
        ("A1_target_SLE", sle_ids, t_counts),
    ):
        kept = []
        for sid in ids:
            n_c = int(cmap.get(sid, 0))
            if n_c < n_min:
                audit["dropped_donors"].append({"donor": sid, "role": rname, "n_cells": n_c, "reason": f"n < {n_min}"})
            else:
                kept.append(sid)
        audit["roles"][rname] = {
            "kept": kept,
            "n_donors": len(kept),
            "n_expected": len(ids),
            "pass_rate": round(len(kept) / max(len(ids), 1), 4),
            "min_cells": min((int(cmap[s]) for s in kept), default=0),
            "median_cells": int(np.median([int(cmap[s]) for s in kept])) if kept else 0,
            "total_cells": int(sum(int(cmap[s]) for s in kept)),
        }
    return audit


def build_bridge_and_pure_rna_target(df_bridge: pd.DataFrame, df_target: pd.DataFrame, audit: dict, y_col: str):
    """Build exact (bridge_counts, target_donors, soft_donors) matching solver.py interface.
    Note: target_donors uses j_arr=None to enforce pure-RNA target (NO target Z observed).
    """
    b_ids = audit["roles"]["A0_bridge"]["kept"]
    t0_ids = audit["roles"]["A0_target_HD"]["kept"]
    t1_ids = audit["roles"]["A1_target_SLE"]["kept"]

    bridge_rows = []
    for sid in b_ids:
        g = df_bridge[df_bridge["donor_id"] == sid]
        z = g["Z"].to_numpy(dtype=np.int8)
        d = g["D_tier"].to_numpy(dtype=np.int8)
        tab = np.zeros((2, 3), dtype=np.float64)
        for zi, zv in enumerate((1, 0)):  # row 0 = Z=1, row 1 = Z=0
            for h in range(3):
                tab[zi, h] = float(np.mean((z == zv) & (d == h)))
        bridge_rows.append(tab)
    bridge = np.asarray(bridge_rows, dtype=np.float64)

    target = [[], []]
    soft_donors = [[], []]
    for a, ids in enumerate((t0_ids, t1_ids)):
        for sid in ids:
            g = df_target[df_target["donor_id"] == sid]
            d = g["D_tier"].to_numpy(dtype=np.int8)
            y = g[y_col].to_numpy(dtype=np.float64)
            ps = g["p_soft"].to_numpy(dtype=np.float64)
            target[a].append((None, d, y))
            soft_donors[a].append((ps, y))
    return bridge, target, soft_donors


def compute_soft_label_baseline(soft_donors, indices, inner: int) -> dict:
    """Probability-weighted (soft-label) donor-equal symmetric Kitagawa C on identical bootstrap indices."""
    per_d = []
    for a in range(2):
        rows = []
        for ps, y in soft_donors[a]:
            rows.append((float(ps.mean()), float((ps * y).mean()), float(((1.0 - ps) * y).mean()), float(y.mean())))
        per_d.append(np.asarray(rows, dtype=np.float64))

    def _eval(w0, w1):
        p0, m01, m00, y0 = (w0 @ per_d[0]) / w0.sum()
        p1, m11, m10, y1 = (w1 @ per_d[1]) / w1.sum()
        delta = float(y1 - y0)
        if not (1e-6 < p0 < 1.0 - 1e-6 and 1e-6 < p1 < 1.0 - 1e-6):
            return np.nan, delta
        c, _, _ = gates.kitagawa(p0, p1, m00 / (1.0 - p0), m01 / p0, m10 / (1.0 - p1), m11 / p1)
        return float(c), delta

    pt_c, pt_d = _eval(np.ones(len(per_d[0])), np.ones(len(per_d[1])))
    cs = np.empty(inner, dtype=np.float64)
    ds = np.empty(inner, dtype=np.float64)
    for b in range(inner):
        w0 = np.bincount(indices[0][b], minlength=len(per_d[0])).astype(np.float64)
        w1 = np.bincount(indices[1][b], minlength=len(per_d[1])).astype(np.float64)
        cs[b], ds[b] = _eval(w0, w1)

    valid = np.isfinite(cs)
    if np.all(valid):
        ci_L = float(np.quantile(cs, 0.015, method="linear"))
        ci_U = float(np.quantile(cs, 0.985, method="linear"))
        ci95_L = float(np.quantile(cs, 0.025, method="linear"))
        ci95_U = float(np.quantile(cs, 0.975, method="linear"))
        dec, sec = gates.route_a_bootstrap_decision(
            np.column_stack((cs, cs, ds)), status="CERTIFIED", raw_deltas=ds
        )
    else:
        ci_L = ci_U = ci95_L = ci95_U = None
        dec, sec = "UNRESOLVED", None

    return {
        "point_C": None if not np.isfinite(pt_c) else round(float(pt_c), 6),
        "point_Delta": round(float(pt_d), 6),
        "point_W": None if not np.isfinite(pt_c) else round(float(pt_d - pt_c), 6),
        "ci_L": None if ci_L is None else round(ci_L, 6),
        "ci_U": None if ci_U is None else round(ci_U, 6),
        "ci95_L": None if ci95_L is None else round(ci95_L, 6),
        "ci95_U": None if ci95_U is None else round(ci95_U, 6),
        "decision": dec,
        "secondary_label": sec,
        "valid_draws": int(np.sum(valid)),
    }


def compute_delta_summary(target, indices, inner: int) -> dict:
    """Donor-equal raw total outcome difference Delta = E[Y|A=1] - E[Y|A=0] with 95% & 99% bootstrap CI."""
    y0 = np.array([float(y.mean()) for _, _, y in target[0]], dtype=np.float64)
    y1 = np.array([float(y.mean()) for _, _, y in target[1]], dtype=np.float64)
    pt = float(y1.mean() - y0.mean())
    ds = np.array([float(y1[indices[1][b]].mean() - y0[indices[0][b]].mean()) for b in range(inner)], dtype=np.float64)
    return {
        "point_Delta": round(pt, 6),
        "mean_A0_HD": round(float(y0.mean()), 6),
        "mean_A1_SLE": round(float(y1.mean()), 6),
        "ci95": [round(float(np.quantile(ds, 0.025)), 6), round(float(np.quantile(ds, 0.975)), 6)],
        "ci99": [round(float(np.quantile(ds, 0.005)), 6), round(float(np.quantile(ds, 0.995)), 6)],
    }


def compute_point_estimate_curve(bridge, target, y_bounds, tier: str, grid: list[float]) -> list[dict]:
    b_est = solver.bridge_estimate(bridge, tier=tier)
    t_hat = b_est["estimate"]
    profs, r_hat, M_hat, _ = ge.build_profiles_from_donors(target)
    delta_hat = float(M_hat[1] - M_hat[0])
    out = []
    for d in grid:
        if not np.isfinite(t_hat).all():
            out.append({"delta": d, "status": "UNRESOLVED", "C_L": None, "C_U": None, "Delta_hat": round(delta_hat, 6)})
            continue
        feas = gp.certify_box_compatibility(r_hat, r_hat, t_hat, t_hat, d, tier=tier)
        if feas["status"] != "STATISTICALLY_COMPATIBLE":
            out.append({"delta": d, "status": feas["status"], "C_L": None, "C_U": None, "Delta_hat": round(delta_hat, 6)})
            continue
        ep = ge.certify_fixed_p_endpoints(
            profs, r_hat, M_hat, y_bounds, t_hat, t_hat, d, tier=tier,
            eps_grid=0.005, node_timeout=5.0, deadline=None,
            seed_witness=feas.get("witness"),
        )
        out.append({
            "delta": d,
            "status": ep["status"],
            "C_L": None if ep["L"] is None else round(float(ep["L"]), 6),
            "C_U": None if ep["U"] is None else round(float(ep["U"]), 6),
            "Delta_hat": round(delta_hat, 6),
        })
    return out


def run_scenario(
    ex: cf.ProcessPoolExecutor | None,
    scenario_id: str,
    comp: str,
    cohort_split: str,
    y_col: str,
    df_bridge: pd.DataFrame,
    df_target: pd.DataFrame,
    proto: dict,
    tiers: list[str],
    grid: list[float],
    inner: int,
    chunks: int,
    seed_tuple: tuple[int, int, int],
    point_only: bool = False,
) -> dict:
    bridge_ids = proto["datasets"]["multimodal_bridge"]["donor_ids"]
    if cohort_split == "full_cohort":
        hd_ids = proto["datasets"]["clinical_target_pure_rna"]["hd_donor_ids"]
        sle_ids = proto["datasets"]["clinical_target_pure_rna"]["sle_donor_ids"]
    elif cohort_split == "pediatric_matched":
        hd_ids = proto["datasets"]["clinical_target_pure_rna"]["pediatric_sensitivity_split"]["cHD_ids"]
        sle_ids = proto["datasets"]["clinical_target_pure_rna"]["pediatric_sensitivity_split"]["cSLE_ids"]
    else:
        raise ValueError(cohort_split)

    n_min = int(proto["qc_and_audit"]["n_min_per_donor_compartment"])
    audit = audit_inputs(df_bridge, df_target, bridge_ids, hd_ids, sle_ids, n_min=n_min)
    bridge, target, soft_donors = build_bridge_and_pure_rna_target(df_bridge, df_target, audit, y_col=y_col)

    y_vals = df_target[df_target["donor_id"].isin(audit["roles"]["A0_target_HD"]["kept"] + audit["roles"]["A1_target_SLE"]["kept"])][y_col].to_numpy(dtype=np.float64)
    y_bounds = (-1.0, 1.0) if "unclipped" not in y_col else (
        float(np.floor(y_vals.min() * 100) / 100),
        float(np.ceil(y_vals.max() * 100) / 100),
    )

    n0, n1 = len(target[0]), len(target[1])
    rng0 = np.random.default_rng(np.random.SeedSequence((*seed_tuple, 0)))
    rng1 = np.random.default_rng(np.random.SeedSequence((*seed_tuple, 1)))
    indices = (
        rng0.integers(0, n0, size=(inner, n0)),
        rng1.integers(0, n1, size=(inner, n1)),
    )

    b_est_t1 = solver.bridge_estimate(bridge, tier="Tier 1")
    baselines = solver.compute_same_estimand_baselines(b_est_t1, target, indices, inner=inner)
    baselines["soft_label"] = compute_soft_label_baseline(soft_donors, indices, inner=inner)
    delta_summ = compute_delta_summary(target, indices, inner=inner)

    nh = baselines["naive_hard"]
    sl = baselines["soft_label"]
    ci = baselines["ci_corrected"]
    print(
        f"\n[CLINICAL {scenario_id}] N_b={len(bridge)} N0={n0} N1={n1} | "
        f"Delta={delta_summ['point_Delta']:.4f} (99% {delta_summ['ci99']}) | "
        f"Naive={nh['point_C']} ({nh['decision']}) | Soft={sl['point_C']} ({sl['decision']}) | "
        f"CI-Corr={ci['point_C']} ({ci['decision']})",
        flush=True,
    )

    tier_results = {}
    for tier in tiers:
        t0 = time.perf_counter()
        t_slug = tier.replace(" ", "")
        ckpt_path = CKPT_DIR / f"{scenario_id}__{t_slug}.json"
        if not point_only and ckpt_path.exists():
            tier_results[tier] = json.loads(ckpt_path.read_text(encoding="utf-8"))
            br = tier_results[tier]["breakdown_statistical_grid"]
            print(
                f"  [{scenario_id} | {tier}] Loaded checkpoint -> {br['status']} "
                f"(delta_0={br['delta_0_grid']}, break={br['delta_break_grid']})",
                flush=True,
            )
            continue

        pt_curve = compute_point_estimate_curve(bridge, target, y_bounds, tier=tier, grid=grid)
        pt_feas_origin = next((x["delta"] for x in pt_curve if x["status"] == "CERTIFIED"), None)

        if point_only:
            p0 = pt_curve[0]
            p5 = next((x for x in pt_curve if abs(x["delta"] - 0.05) < 1e-9), pt_curve[-1])
            p10 = next((x for x in pt_curve if abs(x["delta"] - 0.10) < 1e-9), pt_curve[-1])
            p20 = next((x for x in pt_curve if abs(x["delta"] - 0.20) < 1e-9), pt_curve[-1])
            print(
                f"  [PT-ONLY {scenario_id} | {tier}] pt_feas_0={pt_feas_origin} | "
                f"d=0.00:[{p0['C_L']},{p0['C_U']}] d=0.05:[{p5['C_L']},{p5['C_U']}] "
                f"d=0.10:[{p10['C_L']},{p10['C_U']}] d=0.20:[{p20['C_L']},{p20['C_U']}]",
                flush=True,
            )
            tier_results[tier] = {
                "scenario_id": scenario_id,
                "tier": tier,
                "point_only": True,
                "point_estimate_delta_0": pt_feas_origin,
                "point_estimate_curve": pt_curve,
            }
            continue

        grid_rows = []
        grid_records_for_gate = []
        for d in grid:
            rec = solver.solve_dataset(
                bridge, target, indices,
                delta=float(d), tier=tier, y_bounds=y_bounds,
                inner=inner, replicate_timeout=None, node_timeout=2.0,
                eps_grid=0.01, cell_id=scenario_id, rep=0, c_true=None,
                executor=ex, chunks=chunks, compute_baselines=False,
            )
            grid_rows.append(rec)
            grid_records_for_gate.append((float(d), rec["primary_decision"], rec["cert_status"]))

        bd = gates.breakdown_statistical_grid(grid_records_for_gate, expected_grid=tuple(grid))
        tbox_feas_origin = next((r["delta"] for r in grid_rows if r["unexpanded_t_box"] == "STATISTICALLY_COMPATIBLE"), None)
        hoeff_feas_origin = next((r["delta"] for r in grid_rows if r["strict_hoeffding"] == "STATISTICALLY_COMPATIBLE"), None)
        unr_count = sum(r["cert_status"] == "UNRESOLVED" for r in grid_rows)
        wall_s = time.perf_counter() - t0

        t_res = {
            "scenario_id": scenario_id,
            "compartment": comp,
            "cohort_split": cohort_split,
            "y_col": y_col,
            "tier": tier,
            "wall_seconds": round(wall_s, 2),
            "unresolved_grid_points": int(unr_count),
            "three_column_feasibility_origin": {
                "strict_hoeffding_delta_0": hoeff_feas_origin,
                "unexpanded_t_box_delta_0": tbox_feas_origin,
                "point_estimate_delta_0": pt_feas_origin,
            },
            "breakdown_statistical_grid": bd,
            "point_estimate_curve": pt_curve,
            "grid_results": grid_rows,
        }
        ckpt_path.write_text(json.dumps(t_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tier_results[tier] = t_res

        by_d = {round(r["delta"], 2): r for r in grid_rows}
        r0, r05, r10, r20 = by_d[0.0], by_d[0.05], by_d[0.10], by_d[0.20]
        print(
            f"  [{scenario_id} | {tier}] {wall_s:5.1f}s | unr={unr_count}/31 | "
            f"feas(H/t/pt)={hoeff_feas_origin}/{tbox_feas_origin}/{pt_feas_origin} | "
            f"d0:[{r0['ci_L']},{r0['ci_U']}]({r0['primary_decision']}/{r0['secondary_label']}) | "
            f"d05:[{r05['ci_L']},{r05['ci_U']}]({r05['primary_decision']}) | "
            f"d10:[{r10['ci_L']},{r10['ci_U']}]({r10['primary_decision']}) | "
            f"d20:[{r20['ci_L']},{r20['ci_U']}]({r20['primary_decision']}) | "
            f"grid={bd['status']}",
            flush=True,
        )

    return {
        "scenario_id": scenario_id,
        "compartment": comp,
        "cohort_split": cohort_split,
        "y_col": y_col,
        "y_bounds": list(y_bounds),
        "pure_rna_target_no_Z": True,
        "audit": audit,
        "bridge_T_hat_Tier1": {
            "Z1_HGL": np.round(b_est_t1["estimate"][0], 4).tolist(),
            "Z0_HGL": np.round(b_est_t1["estimate"][1], 4).tolist(),
            "Se_0": round(float(b_est_t1["estimate"][0, 0]), 4),
            "Sp_0": round(float(1.0 - b_est_t1["estimate"][1, 0]), 4),
            "Youden_J0": round(float(b_est_t1["estimate"][0, 0] - b_est_t1["estimate"][1, 0]), 4),
        },
        "total_Delta": delta_summ,
        "same_estimand_baselines": baselines,
        "tiers": tier_results,
    }


def write_report(master: dict, strobe: dict, proto: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clinical_validation_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Clinical Pure-RNA SLE Attribution Report (GSE314416 Bridge + GSE135779 Target)",
        "",
        f"- **Generated at**: `{master['generated_at']}`",
        "- **Scope**: Descriptive conditional attribution under bounded cross-arm drift and anchor mismatch (N_bridge=17 healthy CITE-seq; N_0=16 healthy vs N_1=40 SLE pure-RNA).",
        "",
        "## 1. Cohort Summary and Bridge Operating Coordinates",
        "",
        "| Compartment | Bridge donors (n>=20) | Target HD (n>=20) | Target SLE (n>=20) | Target cells | Pass rate | Bridge Se_0 / Sp_0 / J_0 | Clipping rate (orig / dedup) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for cname in ("Monocytes", "CD4_T", "NK_cells"):
        bc = strobe["bridge_GSE314416"]["per_compartment"][cname]
        tc = strobe["target_GSE135779"]["per_compartment"][cname]
        ca = master["clip_audit"][cname]
        ca_str = "; ".join(f"{k}: {v['orig_pct']:.2f}%/{v['dedup_pct']:.2f}%" for k, v in ca.items())
        lines.append(
            f"| **{cname}** | `{bc['n_donors_pass_n_min_20']}/{bc['n_donors_present']}` | "
            f"`{tc['N0_HD_kept']}/16` | `{tc['N1_SLE_kept']}/40` | `{tc['n_cells']:,}` | "
            f"`{tc['strobe_pass_rate']*100:.1f}%` | `{bc['Se_0']:.3f} / {bc['Sp_0']:.3f} / {bc['Youden_J0']:.3f}` | {ca_str} |"
        )
    lines += [
        "",
        "## 2. Certified Breakdown Frontiers Across 14 Scenarios",
        "",
        "| Scenario | Tier | Compatible delta_0 (Hoeff / t-box / Point) | delta=0.00 | delta=0.05 | delta=0.10 | delta=0.20 | Grid Frontier | UNRESOLVED |",
        "|---|---|---|---|---|---|---|---|---:|",
    ]
    for sid, sc in master["scenarios"].items():
        for tier, tr in sc["tiers"].items():
            if tr.get("point_only"):
                continue
            fc = tr["three_column_feasibility_origin"]
            by_d = {round(r["delta"], 2): r for r in tr["grid_results"]}
            def fmt_ci(dv):
                r = by_d.get(dv)
                if not r:
                    return "NA"
                if r["ci_L"] is None:
                    return f"`{r['cert_status']}`"
                lbl = r["primary_decision"]
                if r["secondary_label"]:
                    lbl = f"{lbl}/{r['secondary_label']}"
                return f"[{r['ci_L']:.4f}, {r['ci_U']:.4f}] (`{lbl}`)"
            bd = tr["breakdown_statistical_grid"]
            lines.append(
                f"| `{sid}` | {tier} | `{fc['strict_hoeffding_delta_0']} / {fc['unexpanded_t_box_delta_0']} / {fc['point_estimate_delta_0']}` | "
                f"{fmt_ci(0.0)} | {fmt_ci(0.05)} | {fmt_ci(0.10)} | {fmt_ci(0.20)} | "
                f"`{bd['status']}` (`delta_0={bd['delta_0_grid']}`, `break={bd['delta_break_grid']}`) | {tr['unresolved_grid_points']}/31 |"
            )
    (out_dir / "clinical_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def _load_table(data_dir: Path, stem: str) -> pd.DataFrame:
    csv_gz = data_dir / f"{stem}.csv.gz"
    if csv_gz.exists():
        return pd.read_csv(csv_gz)
    return pd.read_parquet(data_dir / f"{stem}.parquet")


def main():
    global CLIN_DIR, PROTO_PATH, STROBE_PATH, OUT_DIR, CKPT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=CLIN_DIR)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--inner", type=int, default=2000)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--tiers", type=str, default="Tier 0,Tier 1,Tier 2")
    ap.add_argument("--scenarios", type=str, default="")
    ap.add_argument("--point-only", action="store_true", help="Fast zero-load screen: baselines + 31-pt exact point curves only")
    args = ap.parse_args()

    CLIN_DIR = args.data_dir
    PROTO_PATH = CLIN_DIR / "clinical_frozen_protocol.json"
    STROBE_PATH = CLIN_DIR / "clinical_strobe_audit.json"
    OUT_DIR = args.output_dir if args.output_dir is not None else (CLIN_DIR / "results")
    CKPT_DIR = OUT_DIR / "checkpoints"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    proto = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
    strobe = json.loads(STROBE_PATH.read_text(encoding="utf-8"))
    grid = [round(float(x), 2) for x in proto["qc_and_audit"]["delta_grid"]]
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]

    bridge_dfs = {c: _load_table(CLIN_DIR, f"bridge_{c}_cells") for c in ("Monocytes", "CD4_T", "NK_cells")}
    target_dfs = {c: _load_table(CLIN_DIR, f"target_{c}_cells") for c in ("Monocytes", "CD4_T", "NK_cells")}

    # Complete clipping audit across all compartments and outcomes
    clip_audit = {}
    for c, cfg in proto["compartments"].items():
        df_t = target_dfs[c]
        clip_audit[c] = {}
        for yname in cfg["outcomes_Y"]:
            u_orig = df_t[f"{yname}_orig_unclipped"]
            u_ded = df_t[f"{yname}_dedup_unclipped"]
            clip_audit[c][yname] = {
                "orig_clipped_cells": int((u_orig.abs() > 1.0).sum()),
                "orig_pct": round(float((u_orig.abs() > 1.0).mean() * 100.0), 4),
                "orig_range": [round(float(u_orig.min()), 4), round(float(u_orig.max()), 4)],
                "dedup_clipped_cells": int((u_ded.abs() > 1.0).sum()),
                "dedup_pct": round(float((u_ded.abs() > 1.0).mean() * 100.0), 4),
                "dedup_range": [round(float(u_ded.min()), 4), round(float(u_ded.max()), 4)],
            }
    print("[CLINICAL_CLIP_AUDIT]", json.dumps(clip_audit), flush=True)

    # Full pre-registered clinical scenario matrix:
    # Primary Monocytes (IFN-alpha & Inflammatory; orig + dedup + pediatric age-matched sensitivity)
    # Secondary CD4+ T (IFN-alpha & IFN-gamma; orig + dedup + pediatric sensitivity)
    # Tertiary NK cells (IFN-alpha; orig + dedup)
    plan = [
        ("Mono_IFNA_full_orig",    "Monocytes", "full_cohort",       "Y_IFNA_orig",    (2026122988, 1, 1)),
        ("Mono_IFNA_full_dedup",   "Monocytes", "full_cohort",       "Y_IFNA_dedup",   (2026122988, 1, 1)),
        ("Mono_INFLAM_full_orig",  "Monocytes", "full_cohort",       "Y_INFLAM_orig",  (2026122988, 1, 2)),
        ("Mono_INFLAM_full_dedup", "Monocytes", "full_cohort",       "Y_INFLAM_dedup", (2026122988, 1, 2)),
        ("CD4_IFNA_full_orig",     "CD4_T",     "full_cohort",       "Y_IFNA_orig",    (2026122988, 2, 1)),
        ("CD4_IFNA_full_dedup",    "CD4_T",     "full_cohort",       "Y_IFNA_dedup",   (2026122988, 2, 1)),
        ("CD4_IFNG_full_orig",     "CD4_T",     "full_cohort",       "Y_IFNG_orig",    (2026122988, 2, 2)),
        ("CD4_IFNG_full_dedup",    "CD4_T",     "full_cohort",       "Y_IFNG_dedup",   (2026122988, 2, 2)),
        ("NK_IFNA_full_orig",      "NK_cells",  "full_cohort",       "Y_IFNA_orig",    (2026122988, 3, 1)),
        ("NK_IFNA_full_dedup",     "NK_cells",  "full_cohort",       "Y_IFNA_dedup",   (2026122988, 3, 1)),
        ("Mono_IFNA_ped_orig",     "Monocytes", "pediatric_matched", "Y_IFNA_orig",    (2026122988, 4, 1)),
        ("CD4_IFNA_ped_orig",      "CD4_T",     "pediatric_matched", "Y_IFNA_orig",    (2026122988, 4, 2)),
    ]

    # Auto-add unclipped sensitivity for primary outcomes whenever clipping > 0.1%
    for c_short, c_full, yname in (("Mono", "Monocytes", "Y_IFNA"), ("Mono", "Monocytes", "Y_INFLAM"), ("CD4", "CD4_T", "Y_IFNA")):
        if clip_audit[c_full][yname]["orig_pct"] > 0.1:
            plan.append((f"{c_short}_{yname.split('_')[1]}_full_unclipped", c_full, "full_cohort", f"{yname}_orig_unclipped", (2026122988, 9, 1)))

    if args.scenarios:
        want = {x.strip() for x in args.scenarios.split(",") if x.strip()}
        plan = [p for p in plan if p[0] in want]

    master = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "protocol_sha256": strobe["protocol_sha256"],
        "B_inner": int(args.inner),
        "point_only": bool(args.point_only),
        "clip_audit": clip_audit,
        "scenarios": {},
    }

    t_all = time.perf_counter()
    if args.point_only:
        for sid, comp, csplit, ycol, stuple in plan:
            res = run_scenario(
                None, sid, comp, csplit, ycol, bridge_dfs[comp], target_dfs[comp], proto,
                tiers=tiers, grid=grid, inner=args.inner, chunks=args.chunks, seed_tuple=stuple, point_only=True,
            )
            master["scenarios"][sid] = res
        (OUT_DIR / "clinical_point_screen.json").write_text(json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[CLINICAL_POINT_SCREEN_DONE] {len(plan)} scenarios in {time.perf_counter()-t_all:.1f}s", flush=True)
        return

    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sid, comp, csplit, ycol, stuple in plan:
            res = run_scenario(
                ex, sid, comp, csplit, ycol, bridge_dfs[comp], target_dfs[comp], proto,
                tiers=tiers, grid=grid, inner=args.inner, chunks=args.chunks, seed_tuple=stuple, point_only=False,
            )
            master["scenarios"][sid] = res
            master["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
            write_report(master, strobe, proto, OUT_DIR)

    print(f"\n[CLINICAL_VALIDATION_DONE] Completed {len(plan)} scenarios in {(time.perf_counter()-t_all)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
