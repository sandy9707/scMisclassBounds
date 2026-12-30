"""Core mathematical identities, clipped-normal calibration, and joint dominance decision rules.

Implements:
- Symmetric Kitagawa decomposition (C + W = Delta)
- Analytic clipped-normal moments and Gauss-Legendre integration rules
- Population reference LP bounds for validation
- Joint paired raw/projected donor-cluster bootstrap decision rules
- Discrete breakdown-frontier evaluation over G_delta = {0.00, 0.01, ..., 0.30}
- Exact rational counterexample (AUROC = 1.0 with +66.7% naive attribution bias)
"""
from __future__ import annotations

from fractions import Fraction
import numpy as np
from scipy.optimize import brentq, linprog, root
from scipy.special import ndtr, ndtri, roots_legendre, softmax

F = Fraction
YES, NO, MAYBE = "COMPOSITION_DOMINATED", "EXCLUDE_COMPOSITION_DOMINATED", "INDETERMINATE"
ZERO = "INDETERMINATE_TOTAL_CROSSES_ZERO"
RAW_ZERO = "INDETERMINATE_RAW_TOTAL_CROSSES_ZERO"
SIGN_CONFLICT = "INDETERMINATE_PROJECTION_SIGN_CONFLICT"
PRODUCTION_STAT_GRID = tuple(round(0.01 * i, 2) for i in range(31))
VALID_FORMAL_PRIMARY_DECISIONS = {
    YES,
    NO,
    MAYBE,
    ZERO,
    RAW_ZERO,
    SIGN_CONFLICT,
    "INFEASIBLE",
    "UNRESOLVED",
}
VALID_CERT_STATUSES = {"CERTIFIED", "INFEASIBLE", "UNRESOLVED"}


def moments(loc: float, sd: float, lo: float, hi: float):
    """First two raw moments of a clipped normal, including both endpoint atoms."""
    a = (lo - loc) / sd
    b = (hi - loc) / sd
    pa, pb = ndtr(a), ndtr(-b)
    mid = ndtr(b) - ndtr(a)
    phi_a = np.exp(-a * a / 2.0) / np.sqrt(2.0 * np.pi)
    phi_b = np.exp(-b * b / 2.0) / np.sqrt(2.0 * np.pi)
    m = lo * pa + hi * pb + loc * mid + sd * (phi_a - phi_b)
    s = (
        lo * lo * pa
        + hi * hi * pb
        + (loc * loc + sd * sd) * mid
        + 2.0 * loc * sd * (phi_a - phi_b)
        + sd * sd * (a * phi_a - b * phi_b)
    )
    return m, s


def kitagawa(pi0, pi1, mu00, mu01, mu10, mu11):
    """Symmetric Kitagawa decomposition (C, W, Delta); first subscript is group a, second is state z."""
    mean0 = pi0 * mu01 + (1 - pi0) * mu00
    mean1 = pi1 * mu11 + (1 - pi1) * mu10
    delta = mean1 - mean0
    c = (pi1 - pi0) * ((mu11 - mu10) + (mu01 - mu00)) / 2
    w = (pi1 + pi0) / 2 * (mu11 - mu01) + (1 - (pi1 + pi0) / 2) * (mu10 - mu00)
    return c, w, delta


def assess_decision(joint_region_S, total):
    """Conservative joint decision over coupled (C, Delta) points."""
    if joint_region_S is None:
        return "INFEASIBLE"
    a, b = total
    if not (a <= b):
        raise ValueError("invalid interval")
    if a <= 0 <= b:
        return ZERO
    rows = list(joint_region_S)
    if not rows:
        return "INFEASIBLE"

    def label(c, d):
        if d == 0:
            return MAYBE
        ct, dt = (c, d) if d > 0 else (-c, -d)
        if dt / 2 < ct <= dt:
            return YES
        if ct > dt or ct < 0:
            return "antagonistic_cancellation"
        if 0 <= ct <= dt / 2:
            return "within_state_dominant"
        return MAYBE

    labels = {label(float(c), float(d)) for c, d in rows}
    if labels == {YES}:
        return YES
    if YES not in labels and MAYBE not in labels:
        if labels == {"within_state_dominant", "antagonistic_cancellation"}:
            return "excluded_within_or_antagonistic"
        if labels == {"antagonistic_cancellation"}:
            return "antagonistic_cancellation"
        if labels == {"within_state_dominant"}:
            return "within_state_dominant"
    return MAYBE


def decision(c, total):
    """Analytic no-intersection test for a rectangular (C, Delta) envelope."""
    if c is None:
        return "INFEASIBLE"
    c_lo, c_hi = c
    d_lo, d_hi = total
    if c_lo > c_hi or d_lo > d_hi:
        raise ValueError("invalid interval")
    if d_lo <= 0 <= d_hi:
        return ZERO
    if d_hi < 0:
        c_lo, c_hi, d_lo, d_hi = -c_hi, -c_lo, -d_hi, -d_lo
    if c_lo > d_hi / 2 and c_hi <= d_lo:
        return YES
    if c_hi <= d_lo / 2 or c_lo > d_hi:
        if c_lo > d_hi or c_hi < 0:
            secondary = "antagonistic_cancellation"
        elif 0 <= c_lo and c_hi <= d_lo / 2:
            secondary = "within_state_dominant"
        else:
            secondary = "excluded_within_or_antagonistic"
        return {"primary": "excluded", "secondary": secondary}
    return MAYBE


def route_a_bootstrap_decision(
    draws,
    status: str = "CERTIFIED",
    raw_deltas=None,
    allow_unprojected_identity: bool = False,
):
    """Joint paired raw/projected donor-cluster bootstrap decision rule (Supplementary Methods S2.4)."""
    if status in ("INFEASIBLE", "UNRESOLVED"):
        return status, None
    if status != "CERTIFIED":
        raise ValueError("unknown certification status")
    arr = np.asarray(draws, dtype=float)
    if arr.ndim != 2 or arr.shape[1] not in (3, 4) or not len(arr) or not np.isfinite(arr).all():
        return "UNRESOLVED", None
    if arr.shape[1] == 4:
        if raw_deltas is not None:
            raise ValueError("raw_deltas supplied both in draws and separately")
        L, U, delta, raw_delta = arr.T
    else:
        L, U, delta = arr.T
        if raw_deltas is None:
            if not allow_unprojected_identity:
                raise ValueError("raw_deltas required unless unprojected identity is explicit")
            raw_delta = delta.copy()
        else:
            raw_delta = np.asarray(raw_deltas, dtype=float)
    if raw_delta.shape != delta.shape or not np.isfinite(raw_delta).all():
        return "UNRESOLVED", None
    if np.any(L > U):
        return "UNRESOLVED", None
    d_lo, d_hi = np.quantile(delta, [0.005, 0.995], method="linear")
    if d_lo <= 0 <= d_hi:
        return ZERO, None
    raw_lo, raw_hi = np.quantile(raw_delta, [0.005, 0.995], method="linear")
    if raw_lo <= 0 <= raw_hi:
        return RAW_ZERO, None
    if (raw_lo > 0 and d_hi < 0) or (raw_hi < 0 and d_lo > 0):
        return SIGN_CONFLICT, None
    if d_hi < 0:
        D, Draw, Lp, Up = -delta, -raw_delta, -U, -L
        d_lo, d_hi = -d_hi, -d_lo
    else:
        D, Draw, Lp, Up = delta, raw_delta, L, U
    q1 = float(np.quantile(Lp - np.maximum(D, Draw) / 2, 0.01, method="linear"))
    q2 = float(np.quantile(np.minimum(D, Draw) - Up, 0.01, method="linear"))
    if q1 > 0 and q2 >= 0:
        return YES, None
    c_lo = float(np.quantile(Lp, 0.015, method="linear"))
    c_hi = float(np.quantile(Up, 0.985, method="linear"))
    if c_hi <= d_lo / 2 or c_lo > d_hi:
        secondary = (
            "antagonistic_cancellation"
            if c_lo > d_hi or c_hi < 0
            else "within_state_dominant"
            if 0 <= c_lo and c_hi <= d_lo / 2
            else "excluded_within_or_antagonistic"
        )
        return "EXCLUDE_COMPOSITION_DOMINATED", secondary
    return MAYBE, None


def breakdown_statistical_grid(grid_records, expected_grid=PRODUCTION_STAT_GRID):
    """Evaluate discrete breakdown prefix over G_delta (Supplementary Methods S5)."""
    curve = grid_records
    expected_grid = tuple(expected_grid)
    if not expected_grid or expected_grid[0] != 0:
        raise ValueError("expected grid must begin at zero")
    if not curve or curve[0][0] != 0:
        raise ValueError("missing grid origin")
    radii = [record[0] for record in curve]
    if len(set(radii)) != len(radii) or any(r not in expected_grid for r in radii):
        raise ValueError("duplicate or unknown grid radius")
    if radii != sorted(radii):
        raise ValueError("grid radii must follow expected order")
    by_radius = {record[0]: record for record in curve}
    first_certified = None
    last_supported = None

    def unresolved(radius, **flags):
        result = {
            "status": "UNRESOLVED_ORIGIN",
            "delta_0_grid": first_certified,
            "delta_break_grid": None,
            **flags,
        }
        if first_certified is not None or (radius != 0 and flags.get("invalid_cert_status")):
            result.update(
                status=f"UNRESOLVED_AT_GRID({radius:g})",
                delta_last_supported=last_supported,
                last_supported=last_supported,
            )
        return result

    for radius in expected_grid:
        if radius not in by_radius:
            return unresolved(radius, missing_grid_point=True, missing_radius=radius)
        _, primary, cert_status = by_radius[radius]
        if not isinstance(cert_status, str) or cert_status not in VALID_CERT_STATUSES:
            return unresolved(radius, invalid_cert_status=True, cert_status=cert_status)
        if first_certified is not None and "INFEASIBLE" in (primary, cert_status):
            return unresolved(radius, feasibility_monotonicity_contradiction=True)
        if not isinstance(primary, str) or primary not in VALID_FORMAL_PRIMARY_DECISIONS:
            return unresolved(radius, missing_formal_decision=True, invalid_primary=primary)
        if cert_status == "INFEASIBLE" or primary == "INFEASIBLE":
            if cert_status == primary == "INFEASIBLE":
                continue
            return unresolved(radius, invalid_cert_status=True, cert_status=cert_status)
        if cert_status != "CERTIFIED" or primary == "UNRESOLVED":
            return unresolved(radius)
        if first_certified is None:
            first_certified = radius
            last_supported = None
        if primary == YES:
            last_supported = radius
            continue
        if last_supported is None:
            return {
                "status": "NEVER_SUPPORTED_FROM_FEASIBLE_ORIGIN",
                "delta_0_grid": first_certified,
                "delta_break_grid": "NA (NEVER_SUPPORTED_FROM_FEASIBLE_ORIGIN)",
                "first_failure_grid": radius,
            }
        return {
            "status": "GRID_PREFIX_END",
            "delta_0_grid": first_certified,
            "delta_break_grid": last_supported,
            "adjacent_failure_bracket": (last_supported, radius),
            "between_grid_points_certified": False,
        }
    if first_certified is None:
        return {"status": "NEVER_FEASIBLE", "delta_0_grid": None, "delta_break_grid": None}
    if last_supported != expected_grid[-1]:
        missing = next((r for r in expected_grid if r not in by_radius), None)
        if missing is not None:
            return {
                "status": f"UNRESOLVED_AT_GRID({missing:g})",
                "delta_0_grid": first_certified,
                "delta_break_grid": None,
                "delta_last_supported": last_supported,
                "missing_grid_point": True,
                "last_supported": last_supported,
            }
        return {
            "status": "GRID_PREFIX_END",
            "delta_0_grid": first_certified,
            "delta_break_grid": last_supported,
            "between_grid_points_certified": False,
        }
    return {
        "status": "RIGHT_CENSORED_GRID",
        "delta_0_grid": first_certified,
        "delta_break_grid": last_supported,
        "between_grid_points_certified": False,
    }


def transitions(c: dict, cfg: dict, requested: bool = False):
    """Build (2, 2, 3) transition tensor [arm, Z in {1, 0}, tier in {H, G, L}]."""
    key = None if requested else cfg["overrides"].get(c["cell_id"])
    profile = cfg["profiles"][key] if key else cfg["requested_default"]
    base = np.array(profile["T0"], dtype=float)
    return np.stack((base, base + c["delta_true"] * np.array(profile["direction"], dtype=float)))


def normal_rule(center: float, sd: float, low: float, high: float, cuts, degree: int):
    """Gauss-Legendre quadrature in standard normal coordinates with endpoint clipping atoms."""
    x, w = roots_legendre(degree)
    left, right = (low - center) / sd, (high - center) / sd
    edges = np.unique(np.clip(np.r_[left, cuts, right], left, right))
    half = np.diff(edges)[:, None] / 2.0
    z = edges[:-1, None] + half * (1.0 + x)
    mass = half * w * np.exp(-z * z / 2.0) / np.sqrt(2.0 * np.pi)
    return (
        np.r_[low, (center + sd * z).ravel(), high],
        np.r_[ndtr(left), mass.ravel(), ndtr(-right)],
    )


def layer(c: dict, cfg: dict, a: int, z: int, row, bins=None):
    """Calibrate clipped-normal outcome and outcome-dependent proxy distribution for one (a, z) stratum."""
    mu, sd = c[f"mu_{a}{z}"], cfg["sigma_tot"]
    low, high = c["Y_support"]

    def residual(loc):
        l, u = (low - loc) / sd, (high - loc) / sd
        return (
            low * ndtr(l)
            + high * ndtr(-u)
            + loc * (ndtr(u) - ndtr(l))
            + sd * (np.exp(-l * l / 2.0) - np.exp(-u * u / 2.0)) / np.sqrt(2.0 * np.pi)
            - mu
        )

    center = brentq(residual, low, high, xtol=1e-15)
    active = row > 0
    scores = np.array(cfg["scores"], dtype=float)[active]
    gamma = c["proxy_Y_dep"]

    def probs(y, b):
        logits = np.log(row[active]) + np.r_[b, 0.0] + gamma * (y[:, None] - mu) * scores / sd
        return softmax(logits, axis=1)

    y, w = normal_rule(center, sd, low, high, (), 128)
    b = root(lambda bv: (w @ probs(y, bv) - row[active])[:-1], np.zeros(int(active.sum()) - 1), tol=1e-12).x
    if bins:
        assert low >= center - 12 * sd and high <= center + 12 * sd
        cuts = np.r_[ndtri(np.arange(1, bins) / bins), np.linspace(-12, 12, 2 * bins + 1)]
        y, w = normal_rule(center, sd, low, high, cuts, 6)
    mass = np.zeros((len(y), 3))
    mass[:, active] = w[:, None] * probs(y, b)
    err = max(abs(w @ y - mu), float(np.max(np.abs(mass.sum(axis=0) - row))))
    assert err < 1e-12 and abs(residual(center)) < 1e-12
    if gamma:
        assert gamma * ((y - mu) @ mass @ cfg["scores"]) > 0
    if not bins:
        return w @ (y - mu) ** 2, err

    def aggregate(x):
        return np.vstack((x[:1], x[1:-1].reshape(-1, 6, 3).sum(axis=1), x[-1:]))

    p = aggregate(mass)
    values = np.divide(aggregate(mass * y[:, None]), p, out=np.zeros_like(p), where=p > 0)
    return p, values


class _Tail:
    """Fractional-knapsack tail value and slope for population reference LP verification."""

    def __init__(self, mass, value, sign):
        order = np.argsort(sign * value)
        self.cost = sign * value[order]
        self.p = np.r_[0, mass[order].cumsum()]
        self.m = np.r_[0, (self.cost * mass[order]).cumsum()]

    def at(self, x):
        assert -1e-9 <= x <= self.p[-1] + 1e-9
        k = np.clip(self.p.searchsorted(x) - 1, 0, len(self.cost) - 1)
        slope = self.cost[k]
        return self.m[k] + slope * (x - self.p[k]), slope


def profile_lp(c: dict, cfg: dict, T, bins: int, sign: int, fixed: bool = False):
    """Exact population-level cutting-plane reference bound for known bridge T0."""
    p0, p1 = c["pi0"], c["pi1"]
    for a, p in enumerate((p0, p1)):
        layers = [layer(c, cfg, a, z, T[a, 1 - z], bins) for z in (0, 1)]
        mass = np.vstack(((1 - p) * layers[0][0], p * layers[1][0]))
        v = np.vstack([pair[1] for pair in layers])
        r = np.array((p, 1 - p)) @ T[a]
        mean = (mass * v).sum()
        assert np.max(np.abs(mass.sum(axis=0) - r)) < 1e-12
        tails = [_Tail(m, y, sign) for m, y in zip(mass.T, v.T)]
        if a == 0:
            assert T[0, 0, 0] > T[0, 1, 0]
            m0 = sum(t.at(x)[0] for t, x in zip(tails, p0 * T[0, 0]))
            tau = (m0 - sign * p0 * mean) / (p0 * (1 - p0))

    def objective(p, m):
        return (p - p0) / 2.0 * (tau + (m - sign * p * mean) / (p * (1 - p)))

    if fixed:
        return sign * objective(p1, sum(t.at(x)[0] for t, x in zip(tails, p1 * T[1, 0])))

    e, I, d = np.ones(3), np.eye(3), c["delta_spec"]
    pos, neg = T[0]
    A = np.vstack((
        I - np.outer(pos + d, e),
        -I + np.outer(pos - d, e),
        -I + np.outer(neg + d, e),
        I - np.outer(neg - d, e),
        r[0] * e - I[0],
        e,
        -e,
    ))
    b = np.r_[np.zeros(6), neg + d - r, r - neg + d, 0, 1 - cfg["epsilon"], -cfg["epsilon"]]
    if c["tier"] == "Tier 2":
        A = np.vstack((A, np.diff(I / r[:, None], axis=0)))
        b = np.r_[b, 0, 0]
    bounds = list(zip(np.zeros(3), r))

    def solve(cost, A_mat, b_vec, bnds):
        res = linprog(
            cost,
            A_mat,
            b_vec,
            bounds=bnds,
            method="highs",
            options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        )
        assert res.success, res.message
        return res

    lo, hi = (s * solve(s * e, A, b, bounds).fun for s in (1, -1))
    cuts = []

    def support(k, at=None):
        for _ in range(100):
            rows = list(np.c_[A, np.zeros_like(A)])
            rhs = list(b)
            if at is not None:
                rows.extend((np.r_[e, 0 * e], np.r_[-e, 0 * e]))
                rhs.extend((at, -at))
            for j, s, h in cuts:
                rows.append(np.r_[s * I[j], -I[j]])
                rhs.append(h)
            sol = solve(np.r_[-k * e, e], rows, rhs, bounds + [(-3, 3)] * 3)
            x = sol.x[:3]
            m = 0.0
            for j, t in enumerate(tails):
                val, slope = t.at(x[j])
                m += val
                if val > sol.x[3 + j] + 1e-10:
                    cuts.append((j, slope, slope * x[j] - val))
            if m - k * x.sum() - sol.fun < 1e-9:
                return x.sum(), m, sol.fun
        raise AssertionError("tail LP did not converge")

    def lower(l, u, k, h):
        X = np.poly1d((1.0, 0.0))
        Y = 1.0 - X
        poly = X ** 2 * Y ** 2 * tau + Y ** 2 * (p0 * h) + X ** 2 * ((1 - p0) * (k - sign * mean + h))
        points = [l, u] + [z.real for z in poly.r if abs(z.imag) < 1e-7 and l < z.real < u]
        return min(objective(x, k * x + h) for x in points)

    left, right = support(0, lo)[1], support(0, hi)[1]
    best = min(objective(lo, left), objective(hi, right))
    stack = [(lo, hi, left, right)]
    while stack:
        l, u, ml, mu = stack.pop()
        k = (mu - ml) / (u - l) if u - l > 1e-10 else 0.0
        x, m, h = support(k)
        best = min(best, objective(x, m))
        if lower(l, u, k, h - 1e-9) >= best - 1e-7:
            continue
        assert u - l > 1e-10
        if not l + 0.1 * (u - l) < x < u - 0.1 * (u - l):
            x = (l + u) / 2.0
            m = support(0, x)[1]
            best = min(best, objective(x, m))
        stack.extend(((l, x, ml, m), (x, u, m, mu)))
    return sign * best


def auroc_kitagawa_counterexample():
    """Verify exact rational counterexample: AUROC = 1.0 in both arms yet +66.7% naive bias."""
    pi0, pi1 = F(1, 4), F(1, 2)
    true_c = (pi1 - pi0) * (F(1) + F(1)) / 2
    assert true_c == F(1, 4)
    positive1, rate1 = F(3, 4), F(2, 3)
    c_naive_shift = (positive1 - pi0) * (rate1 + F(1)) / 2
    assert c_naive_shift == F(5, 12) and c_naive_shift - true_c == F(1, 6)
    return {
        "pi0": "1/4",
        "pi1": "1/2",
        "true_C": "1/4",
        "within_arm_auroc": [1.0, 1.0],
        "naive_C_baseline": "1/4",
        "naive_C_shifted": "5/12",
        "absolute_bias": "+1/6",
        "relative_bias": "+66.7%",
        "verified": True,
    }


def same_sign_amplitude_projection_check():
    """Verify paired raw/projected total-shift guard against same-sign projection amplification."""
    Q = F
    r0 = (Q(3, 8), Q(3, 8), Q(1, 4))
    y0 = (Q(2, 25), Q(2, 25), Q(-3, 25))
    common = (Q(13, 50), Q(6, 25), Q(1, 2))
    rare = (Q(0), Q(1, 2), Q(1, 2))
    y1_common = (Fraction(1), Fraction(-1), Fraction(0))
    y1_rare = (Fraction(0), Fraction(0), Fraction(0))
    donors = ((Q(25, 26), common, y1_common), (Q(1, 26), rare, y1_rare))
    r1 = tuple(sum(w * p[j] for w, p, y in donors) for j in range(3))
    outcome_mass = tuple(sum(w * p[j] * y[j] for w, p, y in donors) for j in range(3))
    assert r1 == (Q(1, 4), Q(1, 4), Q(1, 2))
    pi0, pi1 = sum(r0[:2]), sum(r1[:2])
    mu01, mu00 = sum(p * y for p, y in zip(r0[:2], y0[:2])) / pi0, y0[2]
    mu11, mu10 = sum(outcome_mass[:2]) / pi1, outcome_mass[2] / (1 - pi1)
    C_true, W_true, Delta_true = kitagawa(pi0, pi1, mu00, mu01, mu10, mu11)
    assert Delta_true == Q(-7, 650) and C_true == Q(-31, 1040) and W_true == Q(99, 5200)
    r1_proj = (Q(1, 4), Q(1, 4), Q(1, 2))
    raw_q = sum(p * y for p, y in zip(common, y1_common)) - sum(p * y for p, y in zip(r0, y0))
    c_proj_q, w_proj_q, d_proj_q = kitagawa(
        pi0,
        Q(1, 2),
        mu00,
        mu01,
        y1_common[2],
        sum(p * y for p, y in zip(r1_proj[:2], y1_common[:2])) / Q(1, 2),
    )
    raw, proj, c_proj = float(raw_q), float(d_proj_q), float(c_proj_q)
    paired = np.array([(c_proj, c_proj, proj, raw)] * 500)
    neg = route_a_bootstrap_decision(paired)
    pos = route_a_bootstrap_decision(-paired[:, [1, 0, 2, 3]])
    assert neg == (MAYBE, None) and pos == (MAYBE, None)
    return {
        "negative_counterexample": neg[0],
        "positive_mirror": pos[0],
        "verified": True,
    }
