"""Certified partial identification for donor-equal symmetric Kitagawa decomposition."""
from .decision_rules import (
    MAYBE,
    NO,
    PRODUCTION_STAT_GRID,
    RAW_ZERO,
    SIGN_CONFLICT,
    YES,
    ZERO,
    breakdown_statistical_grid,
    kitagawa,
    route_a_bootstrap_decision,
)
from .global_endpoints import build_profiles_from_donors, certify_fixed_p_endpoints
from .global_projection import certify_box_compatibility, check_r_feasible_and_project
from .solver import (
    ALPHA_BRIDGE,
    ALPHA_FEAS,
    EPSILON_GRID,
    EPSILON_PI,
    bridge_estimate,
    compatibility_diagnostic,
    compute_same_estimand_baselines,
    run_replicate,
    solve_dataset,
)
from .tail_envelope import TailProfile

__all__ = [
    "ALPHA_BRIDGE",
    "ALPHA_FEAS",
    "EPSILON_GRID",
    "EPSILON_PI",
    "MAYBE",
    "NO",
    "PRODUCTION_STAT_GRID",
    "RAW_ZERO",
    "SIGN_CONFLICT",
    "YES",
    "ZERO",
    "TailProfile",
    "breakdown_statistical_grid",
    "bridge_estimate",
    "build_profiles_from_donors",
    "certify_box_compatibility",
    "certify_fixed_p_endpoints",
    "check_r_feasible_and_project",
    "compatibility_diagnostic",
    "compute_same_estimand_baselines",
    "kitagawa",
    "route_a_bootstrap_decision",
    "run_replicate",
    "solve_dataset",
]
