"""GSE214546 Human Blood TEA-seq Weak-Proxy Stability and Operational Stress Test.

Evaluates certified partial identification bounds against Oracle-Z, Naive Hard-Label, Soft-Label,
and CI-Corrected plug-in inversion across 11 scenarios and Tiers 0-2 (B = 2,000 donor-cluster resamples).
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

DATA_DIR = Path('data/gse214546')
PROTO_PATH = DATA_DIR / 'gse214546_protocol.json'
OUT_DIR = DATA_DIR / 'results'
CKPT_DIR = OUT_DIR / 'checkpoints'


def audit_inputs(df: pd.DataFrame, split_cfg: dict, n_min: int = 20) -> dict:
    """Enforce minimum cell floor (n_min=20) and strict disjointness: enforce n_min=20 and zero donor role overlap (IMM19 excluded)."""
    b_ids = list(split_cfg["A0_bridge"])
    t0_ids = list(split_cfg["A0_target"])
    t1_ids = list(split_cfg["A1_target"])
    assert set(b_ids).isdisjoint(t0_ids), "Role leakage: A0_bridge overlaps A0_target"
    assert set(b_ids).isdisjoint(t1_ids), "Role leakage: A0_bridge overlaps A1_target"
    assert set(t0_ids).isdisjoint(t1_ids), "Role leakage: A0_target overlaps A1_target"
    assert "IMM19" not in set(b_ids + t0_ids + t1_ids), "IMM19 must be excluded from inference"

    counts = df["subject_id"].value_counts().to_dict()
    audit = {"n_min": n_min, "dropped_donors": [], "roles": {}}
    for rname, ids in (("A0_bridge", b_ids), ("A0_target", t0_ids), ("A1_target", t1_ids)):
        kept = []
        for sid in ids:
            n_c = int(counts.get(sid, 0))
            if n_c < n_min:
                audit["dropped_donors"].append({"donor": sid, "role": rname, "n_cells": n_c, "reason": f"n < {n_min}"})
            else:
                kept.append(sid)
        audit["roles"][rname] = {"kept": kept, "n_donors": len(kept), "cell_counts": {s: int(counts[s]) for s in kept}}
    return audit


def build_bridge_and_target(df: pd.DataFrame, audit: dict, y_col: str):
    """Build exact (bridge_counts, target_donors, soft_donors) matching solver.py interface."""
    b_ids = audit["roles"]["A0_bridge"]["kept"]
    t0_ids = audit["roles"]["A0_target"]["kept"]
    t1_ids = audit["roles"]["A1_target"]["kept"]

    bridge_rows = []
    for sid in b_ids:
        g = df[df["subject_id"] == sid]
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
            g = df[df["subject_id"] == sid]
            z = g["Z"].to_numpy(dtype=np.int8)
            d = g["D_tier"].to_numpy(dtype=np.int8)
            y = g[y_col].to_numpy(dtype=np.float64)
            ps = g["p_soft"].to_numpy(dtype=np.float64)
            target[a].append((z, d, y))
            soft_donors[a].append((ps, y))
    return bridge, target, soft_donors


def compute_soft_label_baseline(soft_donors, indices, inner: int) -> dict:
    """Probability-weighted (soft-label) donor-equal symmetric Kitagawa C on identical bootstrap indices."""
    n_arms = 2
    per_d = []
    for a in range(n_arms):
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


def compute_point_estimate_curve(bridge, target, y_bounds, tier: str, grid: list[float]) -> list[dict]:
    """Exact point-estimate (Theta_B={T_hat}, exact donor-equal p_hat) feasibility & endpoints across G_delta."""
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
            out.append({
                "delta": d,
                "status": feas["status"],
                "C_L": None,
                "C_U": None,
                "Delta_hat": round(delta_hat, 6),
            })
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
    ex: cf.ProcessPoolExecutor,
    scenario_id: str,
    comp: str,
    split_name: str,
    y_col: str,
    df: pd.DataFrame,
    proto: dict,
    tiers: list[str],
    grid: list[float],
    inner: int,
    chunks: int,
    seed_tuple: tuple[int, int, int],
) -> dict:
    split_cfg = proto["donor_roles"][split_name]
    n_min = int(proto["qc_and_audit"]["n_min_per_donor_compartment"])
    audit = audit_inputs(df, split_cfg, n_min=n_min)
    bridge, target, soft_donors = build_bridge_and_target(df, audit, y_col=y_col)

    y_vals = df[y_col].to_numpy(dtype=np.float64)
    y_bounds = (-1.0, 1.0) if "unclipped" not in y_col else (float(np.floor(y_vals.min() * 100) / 100), float(np.ceil(y_vals.max() * 100) / 100))

    n0 = len(target[0])
    n1 = len(target[1])
    rng0 = np.random.default_rng(np.random.SeedSequence((*seed_tuple, 0)))
    rng1 = np.random.default_rng(np.random.SeedSequence((*seed_tuple, 1)))
    indices = (
        rng0.integers(0, n0, size=(inner, n0)),
        rng1.integers(0, n1, size=(inner, n1)),
    )

    # Same-estimand baselines (computed once on identical paired 2000 bootstrap draws)
    b_est_t1 = solver.bridge_estimate(bridge, tier="Tier 1")
    baselines = solver.compute_same_estimand_baselines(b_est_t1, target, indices, inner=inner)
    baselines["soft_label"] = compute_soft_label_baseline(soft_donors, indices, inner=inner)

    # Also compute exact donor-equal Oracle-Z Delta & W
    oracle_p = baselines["oracle_z"]
    print(
        f"\n[SCENARIO {scenario_id}] N_b={len(bridge)} N0={n0} N1={n1} | "
        f"Oracle-Z C={oracle_p['point_C']} (97% [{oracle_p['ci_L']}, {oracle_p['ci_U']}], {oracle_p['decision']}) | "
        f"Naive={baselines['naive_hard']['point_C']} | Soft={baselines['soft_label']['point_C']} | "
        f"CI-Corr={baselines['ci_corrected']['point_C']}",
        flush=True,
    )

    tier_results = {}
    for tier in tiers:
        t0 = time.perf_counter()
        t_slug = tier.replace(" ", "")
        ckpt_path = CKPT_DIR / f"{scenario_id}__{t_slug}.json"
        if ckpt_path.exists():
            tier_results[tier] = json.loads(ckpt_path.read_text(encoding="utf-8"))
            br = tier_results[tier]["breakdown_statistical_grid"]
            print(f"  [{scenario_id} | {tier}] Loaded checkpoint -> {br['status']} (delta_0={br['delta_0_grid']}, break={br['delta_break_grid']})", flush=True)
            continue

        pt_curve = compute_point_estimate_curve(bridge, target, y_bounds, tier=tier, grid=grid)
        pt_feas_origin = next((x["delta"] for x in pt_curve if x["status"] == "CERTIFIED"), None)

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
            "split": split_name,
            "y_col": y_col,
            "tier": tier,
            "wall_seconds": round(wall_s, 2),
            "unresolved_grid_points": int(unr_count),
            "three_column_feasibility_origin": {
                "strict_hoeffding_delta_0": hoeff_feas_origin,
                "strict_hoeffding_note": "Zero discriminative power by construction at N_bridge=4, N_0=4, N_1=8 (Supplementary Methods S1.4)",
                "unexpanded_t_box_delta_0": tbox_feas_origin,
                "point_estimate_delta_0": pt_feas_origin,
            },
            "breakdown_statistical_grid": bd,
            "point_estimate_curve": pt_curve,
            "grid_results": grid_rows,
        }
        ckpt_path.write_text(json.dumps(t_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tier_results[tier] = t_res
        r0 = grid_rows[0]
        r10 = next((r for r in grid_rows if abs(r["delta"] - 0.10) < 1e-9), grid_rows[-1])
        print(
            f"  [{scenario_id} | {tier}] {wall_s:5.1f}s | unr={unr_count}/31 | "
            f"feas(H/t/pt)={hoeff_feas_origin}/{tbox_feas_origin}/{pt_feas_origin} | "
            f"d=0.00:[{r0['ci_L']},{r0['ci_U']}]({r0['primary_decision']}) | "
            f"d=0.10:[{r10['ci_L']},{r10['ci_U']}]({r10['primary_decision']}) | "
            f"grid={bd['status']}",
            flush=True,
        )

    return {
        "scenario_id": scenario_id,
        "compartment": comp,
        "split": split_name,
        "y_col": y_col,
        "y_bounds": list(y_bounds),
        "is_descriptive_swap": split_name != "primary_split",
        "audit": audit,
        "same_estimand_baselines": baselines,
        "tiers": tier_results,
    }


def _load_table(data_dir: Path, stem: str) -> pd.DataFrame:
    csv_gz = data_dir / f"{stem}.csv.gz"
    if csv_gz.exists():
        return pd.read_csv(csv_gz)
    return pd.read_parquet(data_dir / f"{stem}.parquet")


def write_report(master: dict, audit_raw: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gse214546_validation_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# GSE214546 TEA-seq Weak-Proxy Stability Report (B = 2,000, 31-Point Grid)",
        "",
        f"- **Generated at**: `{master['generated_at']}`",
        "- **Scope**: Externally locked reanalysis and weak-proxy numerical stability stress test (N_bridge=4, N_0=4, N_1=8; zero role overlap; technical control IMM19 excluded).",
        "",
        "## 1. Same-Estimand Baseline Comparators (Paired Donor-Cluster Bootstrap)",
        "",
        "| Scenario | Compartment | Split | Outcome | Oracle-Z C (95% CI, decision) | Naive Hard C | Soft-Label C | CI-Corrected C |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sid, sc in master["scenarios"].items():
        b = sc["same_estimand_baselines"]
        oz, nh, sl, ci = b["oracle_z"], b["naive_hard"], b["soft_label"], b["ci_corrected"]
        lines.append(
            f"| `{sid}` | {sc['compartment']} | {sc['split']} | `{sc['y_col']}` | "
            f"{oz['point_C']} ([{oz['ci_L']}, {oz['ci_U']}], `{oz['decision']}`) | "
            f"{nh['point_C']} ([{nh['ci_L']}, {nh['ci_U']}]) | "
            f"{sl['point_C']} ([{sl['ci_L']}, {sl['ci_U']}]) | "
            f"{ci['point_C']} ([{ci['ci_L']}, {ci['ci_U']}]) |"
        )
    lines += [
        "",
        "## 2. Certified Partial Identification Bounds and Discrete Frontiers",
        "",
        "| Scenario | Tier | Hoeffding delta_0 | Donor-t delta_0 | Point delta_0 | delta=0.00 CI | delta=0.10 CI | delta=0.20 CI | Grid Frontier | UNRESOLVED |",
        "|---|---|---:|---:|---:|---|---|---|---|---:|",
    ]
    for sid, sc in master["scenarios"].items():
        for tier, tr in sc["tiers"].items():
            fc = tr["three_column_feasibility_origin"]
            by_d = {round(r["delta"], 2): r for r in tr["grid_results"]}
            def fmt_ci(dv):
                r = by_d.get(dv)
                if not r:
                    return "NA"
                if r["ci_L"] is None:
                    return f"`{r['cert_status']}`"
                return f"[{r['ci_L']:.4f}, {r['ci_U']:.4f}] (`{r['primary_decision']}`)"
            bd = tr["breakdown_statistical_grid"]
            lines.append(
                f"| `{sid}` | {tier} | {fc['strict_hoeffding_delta_0']} | {fc['unexpanded_t_box_delta_0']} | "
                f"{fc['point_estimate_delta_0']} | {fmt_ci(0.0)} | {fmt_ci(0.1)} | {fmt_ci(0.2)} | "
                f"`{bd['status']}` (`delta_0={bd['delta_0_grid']}`, `break={bd['delta_break_grid']}`) | {tr['unresolved_grid_points']}/31 |"
            )
    (out_dir / "gse214546_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

def main():
    global PROTO_PATH, DATA_DIR, OUT_DIR, CKPT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--proto-path", type=Path, default=PROTO_PATH)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--inner", type=int, default=2000)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--scenarios", type=str, default="", help="Optional comma-separated scenario IDs")
    ap.add_argument("--tiers", type=str, default="Tier 0,Tier 1,Tier 2")
    args = ap.parse_args()

    DATA_DIR = args.data_dir
    PROTO_PATH = args.proto_path
    OUT_DIR = args.output_dir if args.output_dir is not None else (DATA_DIR / "results")
    CKPT_DIR = OUT_DIR / "checkpoints"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    proto = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
    audit_raw = json.loads((DATA_DIR / "strobe_donor_audit.json").read_text(encoding="utf-8"))
    grid = [round(float(x), 2) for x in proto["qc_and_audit"]["delta_grid"]]
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]

    dfs = {
        "CD4_naive": _load_table(DATA_DIR, "cd4_naive_cells"),
        "CD8_naive": _load_table(DATA_DIR, "cd8_naive_cells"),
        "NK_cells": _load_table(DATA_DIR, "nk_cells"),
    }

    # Verify whether any cell in any compartment is clipped at [-1, 1]
    clip_audit = {}
    for k, d in dfs.items():
        clip_audit[k] = {
            "orig_clipped_cells": int((d["Y_orig_unclipped"].abs() > 1.0).sum()),
            "dedup_clipped_cells": int((d["Y_dedup_unclipped"].abs() > 1.0).sum()),
            "orig_range": [round(float(d["Y_orig_unclipped"].min()), 6), round(float(d["Y_orig_unclipped"].max()), 6)],
            "dedup_range": [round(float(d["Y_dedup_unclipped"].min()), 6), round(float(d["Y_dedup_unclipped"].max()), 6)],
        }
    print("[CLIP_AUDIT]", json.dumps(clip_audit), flush=True)

    # Ordered scenarios: primary compartments first, then dedup & descriptive swap sensitivities
    plan = [
        ("CD4_primary_Yorig",  "CD4_naive", "primary_split", "Y_orig",  (2026122999, 1, 1)),
        ("CD4_primary_Ydedup", "CD4_naive", "primary_split", "Y_dedup", (2026122999, 1, 1)),
        ("CD8_primary_Yorig",  "CD8_naive", "primary_split", "Y_orig",  (2026122999, 2, 1)),
        ("CD8_primary_Ydedup", "CD8_naive", "primary_split", "Y_dedup", (2026122999, 2, 1)),
        ("NK_primary_Yorig",   "NK_cells",  "primary_split", "Y_orig",  (2026122999, 3, 1)),
        ("NK_primary_Ydedup",  "NK_cells",  "primary_split", "Y_dedup", (2026122999, 3, 1)),
        ("CD4_swap_Yorig",     "CD4_naive", "descriptive_pediatric_swap_sensitivity", "Y_orig",  (2026122999, 1, 2)),
        ("CD4_swap_Ydedup",    "CD4_naive", "descriptive_pediatric_swap_sensitivity", "Y_dedup", (2026122999, 1, 2)),
        ("CD8_swap_Yorig",     "CD8_naive", "descriptive_pediatric_swap_sensitivity", "Y_orig",  (2026122999, 2, 2)),
        ("NK_swap_Yorig",      "NK_cells",  "descriptive_pediatric_swap_sensitivity", "Y_orig",  (2026122999, 3, 2)),
    ]
    # If any cell was actually clipped, also add unclipped sensitivity automatically
    for k, ca in clip_audit.items():
        cshort = k.split("_")[0]
        if ca["orig_clipped_cells"] > 0:
            plan.append((f"{cshort}_primary_Yorig_unclipped", k, "primary_split", "Y_orig_unclipped", (2026122999, 9, 1)))
        if ca["dedup_clipped_cells"] > 0:
            plan.append((f"{cshort}_primary_Ydedup_unclipped", k, "primary_split", "Y_dedup_unclipped", (2026122999, 9, 2)))

    if args.scenarios:
        want = {x.strip() for x in args.scenarios.split(",") if x.strip()}
        plan = [p for p in plan if p[0] in want]

    master = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "protocol_sha256": audit_raw["protocol_sha256"],
        "B_inner": int(args.inner),
        "clip_audit": clip_audit,
        "scenarios": {},
    }

    t_all = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sid, comp, sname, ycol, stuple in plan:
            res = run_scenario(
                ex, sid, comp, sname, ycol, dfs[comp], proto,
                tiers=tiers, grid=grid, inner=args.inner, chunks=args.chunks, seed_tuple=stuple,
            )
            master["scenarios"][sid] = res
            master["generated_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
            write_report(master, audit_raw, OUT_DIR)

    print(f"\n[GSE214546_DONE] Completed {len(plan)} scenarios in {(time.perf_counter()-t_all)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
