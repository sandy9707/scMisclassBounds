"""Confirmatory 28-Cell ADEMP Simulation Benchmark and 10-Setting Proxy-Quality Sweep.

Implements the prespecified simulation protocol (config/ademp_28cell_manifest.json):
- 28 confirmatory cells C01-C28 x R=1000 (B_inner=500, seeds 2026122801-2026122828)
- Paired Tier 1 audit on C27-C28 (exact same random streams)
- 10 C01-derived exploratory proxy-sweep settings E01-E10 x R=200 (seeds 2026122901-2026122910)
  paired across Tier 0, Tier 1, and Tier 2 sharing identical SeedSequence streams
- Same-estimand baselines (Oracle-Z, naive hard-label, CI-corrected) on every replicate
- Flat single-process-pool chunked draw scheduler (zero ThreadPoolExecutor / zero HiGHS contention)
- Per-replicate JSONL checkpointing & automatic crash-safe resume
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from kitagawa_bounds import dgp, solver, decision_rules as gates


DEFAULT_CHUNKS = {
    # Fast informative cells (ch=2 guarantees <<15s p95 and ~0% UNRESOLVED on 96 workers)
    "C01": 2, "C02": 2, "C03": 2, "C04": 2,
    # Medium non-informative / boundary / antagonistic cells (ch=16 -> ~3-5s/rep on 96w)
    "C05": 16, "C06": 16,
    "C07": 16, "C08": 16, "C09": 16, "C10": 16,
    "C11": 16, "C12": 16, "C13": 16, "C14": 16,
    "C15": 16, "C16": 16, "C17": 16,
    "C18": 8, "C19": 16, "C20": 16,
    # Small-cluster stress cells (wide Theta_B from N_bridge=4 or 8)
    "C21": 48, "C22": 48, "C23": 48, "C24": 48,
    # Misspecified stress cells
    "C25": 16, "C26": 16, "C27": 48, "C28": 48,
    # Exploratory sweep E01-E10
    "E01": 16, "E02": 16, "E03": 16, "E04": 16,
    "E05": 16, "E06": 16, "E07": 8, "E08": 8,
    "E09": 2, "E10": 2,
}


def _truth_dominance_category(cell: dict) -> str:
    """Classify ground-truth cell according to Route A dominance region."""
    tc = cell["truth_class"]
    if tc in ("interior_comp_dominant", "strong_pure_comp", "misspecified_anchor", "tier2_mts_violation"):
        # Note C01-C04, C05-C06, C21-C22, C25-C28 all have Delta/2 < C <= Delta
        return "comp_dominant"
    if tc in ("pure_within_state", "boundary_mixed"):
        return "within_state_dominant"
    if tc == "antagonistic_cancellation":
        return "antagonistic_cancellation"
    if tc == "pure_proxy_drift":
        return "zero_total"
    return "other"


def _mcse(p: float, n: int) -> float:
    return math.sqrt(max(0.0, p * (1.0 - p)) / max(n, 1))


def _summarize_baseline(records: list[dict], bname: str, cell: dict) -> dict:
    n = len(records)
    c_true = float(cell["C_true"])
    tcat = _truth_dominance_category(cell)
    pts, errs, cov, sup, exc, zero, ind = [], [], 0, 0, 0, 0, 0
    for r in records:
        b = (r.get("baselines") or {}).get(bname)
        if not b:
            continue
        pc = b.get("point_C")
        if pc is not None and np.isfinite(pc):
            pts.append(float(pc))
            errs.append(float(pc) - c_true)
        cl, cu = b.get("ci_L"), b.get("ci_U")
        if cl is not None and cu is not None and cl <= c_true <= cu:
            cov += 1
        dec = b.get("decision")
        if dec == gates.YES:
            sup += 1
        elif dec == gates.NO:
            exc += 1
        elif dec == gates.ZERO:
            zero += 1
        else:
            ind += 1
    false_cert = (exc / n) if tcat == "comp_dominant" else (sup / n)
    return {
        "mean_point_C": round(float(np.mean(pts)), 6) if pts else None,
        "bias": round(float(np.mean(errs)), 6) if errs else None,
        "rmse": round(float(np.sqrt(np.mean(np.square(errs)))), 6) if errs else None,
        "coverage_95": round(cov / n, 4),
        "support_rate": round(sup / n, 4),
        "exclusion_rate": round(exc / n, 4),
        "zero_rate": round(zero / n, 4),
        "indeterminate_rate": round(ind / n, 4),
        "false_certainty_rate": round(false_cert, 4),
    }


def summarize_run(run_id: str, key: str, tier: str, records: list[dict], wall_s: float, workers: int, chunks: int) -> dict:
    cell = dgp.CELLS[key]
    n = len(records)
    tcat = _truth_dominance_category(cell)
    times = np.array([r["elapsed_s"] for r in records], dtype=float)
    cert_recs = [r for r in records if r["cert_status"] == "CERTIFIED"]
    n_cert = len(cert_recs)
    n_inf = sum(r["cert_status"] == "INFEASIBLE" for r in records)
    n_unr = sum(r["cert_status"] == "UNRESOLVED" for r in records)

    cov_all = sum(bool(r["covered_C_true"]) for r in records)
    cov_conv = sum(bool(r["covered_C_true"]) for r in cert_recs)
    widths = [r["ci_U"] - r["ci_L"] for r in cert_recs if r["ci_L"] is not None and r["ci_U"] is not None]

    n_sup = sum(r["primary_decision"] == gates.YES for r in records)
    n_exc = sum(r["primary_decision"] == gates.NO for r in records)
    n_ind = sum(r["primary_decision"] == gates.MAYBE for r in records)
    n_zero = sum(r["primary_decision"] == gates.ZERO for r in records)
    n_raw_zero = sum(r["primary_decision"] == gates.RAW_ZERO for r in records)
    n_sign_conf = sum(r["primary_decision"] == gates.SIGN_CONFLICT for r in records)

    n_sec_within = sum(r.get("secondary_label") == "within_state_dominant" for r in records)
    n_sec_antag = sum(r.get("secondary_label") == "antagonistic_cancellation" for r in records)
    n_sec_both = sum(r.get("secondary_label") == "excluded_within_or_antagonistic" for r in records)

    raw_trig = sum(bool(r.get("raw_gate_triggered")) for r in records)
    raw_blk = sum(bool(r.get("raw_gate_blocked_support")) for r in records)

    # Three-column compatibility rates
    strict_inf = sum(r["strict_hoeffding"] == "INFEASIBLE" for r in records)
    tbox_inf = sum(r["unexpanded_t_box"] == "INFEASIBLE" for r in records)
    pt_inf = sum(r["point_estimate"] == "INFEASIBLE" for r in records)

    proj_draws_tot = int(sum(r["proj_triggered_count"] for r in records))
    inner_tot = int(sum(r["inner_total"] for r in records))
    proj_ms_nz = [r["proj_mean_ms"] for r in records if r["proj_triggered_count"] > 0]
    proj_p95_nz = [r["proj_p95_ms"] for r in records if r["proj_triggered_count"] > 0]
    nodes_avg = [r["mean_nodes_per_draw"] for r in records if r["mean_nodes_per_draw"] > 0]

    # Risk rates by truth class
    sup_rate = n_sup / n
    exc_rate = n_exc / n
    if tcat == "comp_dominant":
        correct_support = sup_rate
        false_support = None
        false_exclusion = exc_rate
        correct_exclusion = None
        false_certainty = exc_rate
    else:
        correct_support = None
        false_support = sup_rate
        false_exclusion = None
        correct_exclusion = exc_rate
        false_certainty = sup_rate

    return {
        "run_id": run_id,
        "cell_id": key,
        "group": cell["group"],
        "truth_class": cell["truth_class"],
        "tier": tier,
        "delta_true": float(cell["delta_true"]),
        "delta_spec": float(cell["delta_spec"]),
        "C_true": float(cell["C_true"]),
        "W_true": float(cell["W_true"]),
        "Delta_true": float(cell["Delta_true"]),
        "correctly_specified": bool(cell["correctly_specified"] or (key in ("C27", "C28") and tier == "Tier 1")),
        "n_replicates": n,
        "workers": int(workers),
        "chunks_per_rep": int(chunks),
        "wall_seconds": round(wall_s, 2),
        "elapsed_median_s": round(float(np.percentile(times, 50)), 3),
        "elapsed_p95_s": round(float(np.percentile(times, 95)), 3),
        "elapsed_max_s": round(float(np.max(times)), 3),
        "certified_count": n_cert,
        "certified_rate": round(n_cert / n, 4),
        "infeasible_count": n_inf,
        "infeasible_rate": round(n_inf / n, 4),
        "unresolved_count": n_unr,
        "unresolved_rate": round(n_unr / n, 4),
        "coverage_all_generated": round(cov_all / n, 4),
        "coverage_all_generated_mcse": round(_mcse(cov_all / n, n), 5),
        "coverage_converged": round(cov_conv / n_cert, 4) if n_cert else None,
        "ci_width_mean": round(float(np.mean(widths)), 5) if widths else None,
        "ci_width_median": round(float(np.median(widths)), 5) if widths else None,
        "decisions": {
            "supported": n_sup,
            "supported_rate": round(sup_rate, 4),
            "supported_mcse": round(_mcse(sup_rate, n), 5),
            "excluded": n_exc,
            "excluded_rate": round(exc_rate, 4),
            "indeterminate_interior": n_ind,
            "total_crosses_zero": n_zero,
            "raw_total_crosses_zero": n_raw_zero,
            "projection_sign_conflict": n_sign_conf,
            "all_indeterminate_rate": round((n_ind + n_zero + n_raw_zero + n_sign_conf) / n, 4),
            "secondary_within_state": n_sec_within,
            "secondary_antagonistic": n_sec_antag,
            "secondary_within_or_antagonistic": n_sec_both,
            "correct_support_rate": None if correct_support is None else round(correct_support, 4),
            "false_support_rate": None if false_support is None else round(false_support, 4),
            "false_support_mcse": None if false_support is None else round(_mcse(false_support, n), 5),
            "correct_exclusion_rate": None if correct_exclusion is None else round(correct_exclusion, 4),
            "false_exclusion_rate": None if false_exclusion is None else round(false_exclusion, 4),
            "false_certainty_rate": round(false_certainty, 4),
        },
        "raw_delta_gate": {
            "triggered_count": int(raw_trig),
            "triggered_rate": round(raw_trig / n, 4),
            "blocked_support_count": int(raw_blk),
            "blocked_support_rate": round(raw_blk / n, 4),
        },
        "compatibility_three_column": {
            "strict_hoeffding_infeasible_rate": round(strict_inf / n, 4),
            "unexpanded_t_box_infeasible_rate": round(tbox_inf / n, 4),
            "point_estimate_infeasible_rate": round(pt_inf / n, 4),
        },
        "projection_telemetry": {
            "overall_projection_rate": round(proj_draws_tot / max(inner_tot, 1), 6),
            "replicates_with_any_projection_rate": round(sum(r["proj_triggered_count"] > 0 for r in records) / n, 4),
            "mean_single_projection_ms": round(float(np.mean(proj_ms_nz)), 3) if proj_ms_nz else 0.0,
            "p95_single_projection_ms": round(float(np.percentile(proj_p95_nz, 95)), 3) if proj_p95_nz else 0.0,
            "empty_tier_fills_total": int(sum(r["empty_tier_fills"] for r in records)),
            "mean_nodes_per_draw": round(float(np.mean(nodes_avg)), 2) if nodes_avg else 0.0,
        },
        "baselines": {
            "oracle_z": _summarize_baseline(records, "oracle_z", cell),
            "naive_hard": _summarize_baseline(records, "naive_hard", cell),
            "ci_corrected": _summarize_baseline(records, "ci_corrected", cell),
        },
    }


def compute_population_reference(output_dir: Path) -> dict:
    """Compute exact population [C_L^pop, C_U^pop] and margins for C01-C28 (incl. C27-C28 T1/T2) & E01-E10 (T0/T1/T2)."""
    from scipy.special import softmax
    from tail_envelope import TailProfile
    from kitagawa_bounds import global_endpoints as ge

    cfg = dgp.CFG
    ref = {}
    targets = [(f"C{i:02d}", dgp.CELLS[f"C{i:02d}"]["tier"]) for i in range(1, 29)]
    targets += [("C27", "Tier 1"), ("C28", "Tier 1")]
    for i in range(1, 11):
        for t in ("Tier 0", "Tier 1", "Tier 2"):
            targets.append((f"E{i:02d}", t))

    for key, tier in targets:
        rid = key if (key.startswith("C") and tier == dgp.CELLS[key]["tier"]) else f"{key}_{tier.replace(' ', '')}"
        cell = dgp.CELLS[key]
        if key in ("C25", "C26"):
            cert = dgp.MANIFEST["population_feasibility_policy"]["C25-C26"]["certificate"][key]
            ref[rid] = {
                "cell_id": key, "tier": tier, "status": "POPULATION_INFEASIBLE",
                "C_L_pop": None, "C_U_pop": None,
                "margin_lower_C_L_minus_half_Delta": "NA",
                "margin_upper_Delta_minus_C_U": "NA",
                "certificate": cert,
            }
            continue
        loc, mu, intercept, slope, _, T = dgp.calibrated(key)
        lo_y, hi_y = cell["Y_support"]
        sd = cfg["sigma_tot"]
        profiles = [[None, None, None], [None, None, None]]
        r_pop = np.zeros((2, 3), dtype=np.float64)
        M_pop = np.zeros(2, dtype=np.float64)
        for a in range(2):
            pi_a = float(cell[f"pi{a}"])
            w_z = (pi_a, 1.0 - pi_a)
            ys_h, ps_h = [[], [], []], [[], [], []]
            for z in range(2):
                y_grid, w_grid = gates.normal_rule(loc[a, z], sd, lo_y, hi_y, (), 128)
                probs = softmax(intercept[a, z] + (y_grid[:, None] - mu[a, z]) * slope, axis=1)
                for h in range(3):
                    ph = w_z[z] * w_grid * probs[:, h]
                    mask = ph > 0
                    if np.any(mask):
                        ys_h[h].append(y_grid[mask])
                        ps_h[h].append(ph[mask])
            for h in range(3):
                if ys_h[h]:
                    profiles[a][h] = TailProfile(np.concatenate(ys_h[h]), np.concatenate(ps_h[h]))
                    r_pop[a, h] = profiles[a][h].r
            M_pop[a] = sum(profiles[a][h].T_tot for h in range(3) if profiles[a][h] is not None)

        ep = ge.certify_fixed_p_endpoints(
            profiles, r_pop, M_pop, (lo_y, hi_y), T[0], T[0], float(cell["delta_spec"]),
            tier=tier, eps_grid=0.002, node_timeout=10.0, deadline=None,
        )
        delta_tot = float(cell["Delta_true"])
        cl, cu = float(ep["L"]), float(ep["U"])
        status = "POPULATION_FEASIBLE"
        if key in ("C27", "C28") and tier == "Tier 2":
            status = "POPULATION_FEASIBLE_TRUE_DGP_OUTSIDE_MTS"
        ref[rid] = {
            "cell_id": key, "tier": tier, "status": status,
            "solver_status": ep["status"],
            "C_true": float(cell["C_true"]), "Delta_true": delta_tot,
            "C_L_pop": round(cl, 6), "C_U_pop": round(cu, 6),
            "pop_width": round(cu - cl, 6),
            "margin_lower_C_L_minus_half_Delta": round(cl - 0.5 * delta_tot, 6),
            "margin_upper_Delta_minus_C_U": round(delta_tot - cu, 6),
        }

    out_path = output_dir / "population_reference.json"
    out_path.write_text(json.dumps(ref, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ref


def run_one_task(
    ex: cf.ProcessPoolExecutor,
    run_id: str,
    key: str,
    tier: str,
    n_reps: int,
    chunks: int,
    workers: int,
    inner: int,
    timeout: float,
    cells_dir: Path,
) -> dict:
    """Execute or resume one cell/tier task using flat ProcessPoolExecutor + JSONL checkpointing."""
    cell = dgp.CELLS[key]
    delta = float(cell["delta_spec"])
    yb = tuple(cell["Y_support"])
    c_true = float(cell["C_true"])

    jsonl_path = cells_dir / f"{run_id}.jsonl"
    done_map = {}
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done_map[int(rec["replicate"])] = rec
                except Exception:
                    continue

    remaining = [r for r in range(1, n_reps + 1) if r not in done_map]
    t0 = time.perf_counter()
    if remaining:
        max_inflight = max(1, workers // chunks)
        rep_iter = iter(remaining)
        inflight = {}
        fut_to_rep = {}

        with jsonl_path.open("a", encoding="utf-8") as out_f:
            def submit_next():
                while len(inflight) < max_inflight:
                    try:
                        rep = next(rep_iter)
                    except StopIteration:
                        break
                    bridge, target, indices = dgp.generate(key, rep)
                    early, state, chunk_args = solver.prepare_dataset_jobs(
                        bridge, target, indices, delta=delta, tier=tier, y_bounds=yb,
                        inner=inner, replicate_timeout=timeout, cell_id=key, rep=rep,
                        c_true=c_true, chunks=chunks, compute_baselines=True,
                    )
                    if early is not None:
                        done_map[rep] = early
                        out_f.write(json.dumps(early, ensure_ascii=False) + "\n")
                        out_f.flush()
                        continue
                    futs = [ex.submit(solver._solve_draw_chunk, ca) for ca in chunk_args]
                    inflight[rep] = (state, futs)
                    for f in futs:
                        fut_to_rep[f] = rep

            submit_next()
            completed_now = 0
            while fut_to_rep:
                done_futs, _ = cf.wait(list(fut_to_rep.keys()), return_when=cf.FIRST_COMPLETED)
                for f in done_futs:
                    rep = fut_to_rep.pop(f)
                    if rep not in inflight:
                        continue
                    state, futs = inflight[rep]
                    if all(ff.done() for ff in futs):
                        parts = [ff.result() for ff in futs]
                        rec = solver.finalize_dataset_parts(state, parts)
                        done_map[rep] = rec
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        completed_now += 1
                        if completed_now % 25 == 0:
                            out_f.flush()
                        del inflight[rep]
                submit_next()
            out_f.flush()

    wall_s = time.perf_counter() - t0
    records = [done_map[r] for r in range(1, n_reps + 1)]
    summary = summarize_run(run_id, key, tier, records, wall_s, workers, chunks)
    (cells_dir / f"{run_id}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[{run_id:10s}] {tier:6s} R={n_reps:4d} ch={chunks:2d} wall={wall_s:6.1f}s | "
        f"cert={summary['certified_count']:4d} inf={summary['infeasible_count']:3d} unr={summary['unresolved_count']:2d} | "
        f"cov={summary['coverage_all_generated']:.3f} sup={summary['decisions']['supported_rate']:.3f} "
        f"exc={summary['decisions']['excluded_rate']:.3f} | p95={summary['elapsed_p95_s']:5.2f}s "
        f"proj={summary['projection_telemetry']['overall_projection_rate']:.3f}",
        flush=True,
    )
    return summary


def write_master_report(output_dir: Path, pop_ref: dict, all_summaries: dict):
    now_cst = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    master = {
        "generated_at": now_cst,
        "manifest_version": dgp.MANIFEST["manifest_version"],
        "completed_runs": len(all_summaries),
        "population_reference": pop_ref,
        "runs": all_summaries,
    }
    (output_dir / "stage1_simulation_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Confirmatory 28-Cell ADEMP Benchmark and 10-Setting Proxy-Quality Sweep Summary",
        "",
        f"- **Updated**: `{now_cst}`",
        f"- **Completed Runs**: `{len(all_summaries)}`",
        "",
        "## Confirmatory 28-Cell Core (C01-C28 + Paired C27/C28 Tier 1)",
        "",
        "| Run | Tier | Truth | R | Cert | Inf | Unr | Cov(all) | Sup | Exc | Indet | RawGateTrig | ProjRate | P95(s) | Naive FC | CI-Corr FC |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rid, s in all_summaries.items():
        if not rid.startswith("C"):
            continue
        lines.append(
            f"| {rid} | {s['tier']} | {s['truth_class']} | {s['n_replicates']} | "
            f"{s['certified_count']} | {s['infeasible_count']} | {s['unresolved_count']} | "
            f"{s['coverage_all_generated']:.3f} | {s['decisions']['supported_rate']:.3f} | "
            f"{s['decisions']['excluded_rate']:.3f} | {s['decisions']['all_indeterminate_rate']:.3f} | "
            f"{s['raw_delta_gate']['triggered_rate']:.3f} | {s['projection_telemetry']['overall_projection_rate']:.3f} | "
            f"{s['elapsed_p95_s']:.2f} | {s['baselines']['naive_hard']['false_certainty_rate']:.3f} | "
            f"{s['baselines']['ci_corrected']['false_certainty_rate']:.3f} |"
        )
    lines += [
        "",
        "## Exploratory Proxy-Quality Sweep (E01-E10 Paired Tier 0 / Tier 1 / Tier 2)",
        "",
        "| Run | Tier | delta | R | Cert | Unr | Cov(all) | Sup | FalseExc | Indet | Width(mean) | Naive Bias | CI-Corr Bias |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rid, s in all_summaries.items():
        if not rid.startswith("E"):
            continue
        w_m = f"{s['ci_width_mean']:.4f}" if s["ci_width_mean"] is not None else "NA"
        nb = f"{s['baselines']['naive_hard']['bias']:+.4f}" if s["baselines"]["naive_hard"]["bias"] is not None else "NA"
        cb = f"{s['baselines']['ci_corrected']['bias']:+.4f}" if s["baselines"]["ci_corrected"]["bias"] is not None else "NA"
        lines.append(
            f"| {rid} | {s['tier']} | {s['delta_spec']:.2f} | {s['n_replicates']} | "
            f"{s['certified_count']} | {s['unresolved_count']} | {s['coverage_all_generated']:.3f} | "
            f"{s['decisions']['supported_rate']:.3f} | {s['decisions']['excluded_rate']:.3f} | "
            f"{s['decisions']['all_indeterminate_rate']:.3f} | {w_m} | {nb} | {cb} |"
        )
    (output_dir / "stage1_simulation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["all", "core", "sweep", "pop"], default="all")
    ap.add_argument("--cells", type=str, default="", help="Optional comma-separated cell/run IDs filter")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--inner", type=int, default=500)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--chunks-override", type=str, default="", help="JSON dict e.g. '{\"C21\":32}'")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    cells_dir = args.output / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)

    chunks_map = dict(DEFAULT_CHUNKS)
    if args.chunks_override:
        chunks_map.update(json.loads(args.chunks_override))

    pop_ref = compute_population_reference(args.output)
    print(f"[POP_REF] Computed exact population reference for {len(pop_ref)} entries.", flush=True)
    if args.suite == "pop":
        return 0

    # Build ordered task queue: fastest confirmatory cells first, then C21-C28, then E01-E10 paired
    tasks = []
    if args.suite in ("all", "core"):
        for i in range(1, 29):
            k = f"C{i:02d}"
            tasks.append((k, k, dgp.CELLS[k]["tier"], int(dgp.CELLS[k]["R"]), chunks_map.get(k, 4)))
        # Paired Tier 1 audit on C27 & C28
        for k in ("C27", "C28"):
            tasks.append((f"{k}_Tier1", k, "Tier 1", int(dgp.CELLS[k]["R"]), chunks_map.get(k, 8)))
    if args.suite in ("all", "sweep"):
        for i in range(1, 11):
            k = f"E{i:02d}"
            for t in ("Tier 0", "Tier 1", "Tier 2"):
                rid = f"{k}_{t.replace(' ', '')}"
                tasks.append((rid, k, t, int(dgp.CELLS[k]["R"]), chunks_map.get(k, 4)))

    if args.cells:
        want = {x.strip() for x in args.cells.split(",") if x.strip()}
        tasks = [t for t in tasks if t[0] in want or t[1] in want]

    all_summaries = {}
    # Load any previously finished summaries
    for p in sorted(cells_dir.glob("*_summary.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
            all_summaries[s["run_id"]] = s
        except Exception:
            pass

    t_all = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rid, key, tier, n_reps, ch in tasks:
            s = run_one_task(ex, rid, key, tier, n_reps, ch, args.workers, args.inner, args.timeout, cells_dir)
            all_summaries[rid] = s
            write_master_report(args.output, pop_ref, all_summaries)

    print(f"[STAGE1_SIM_DONE] Completed {len(tasks)} runs in {(time.perf_counter()-t_all)/60.0:.1f} min.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
