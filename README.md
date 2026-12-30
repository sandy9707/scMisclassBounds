# scMisclassBounds: Certified Partial Identification for Donor-Equal Symmetric Kitagawa Decomposition

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

Official open-source implementation (`scMisclassBounds`, Python package `kitagawa_bounds`) accompanying the manuscript:

> **Bounding compositional versus within-state expression shifts under cell-label misclassification in single-cell RNA-seq**
> Tai Huang, Chenlong Li, Xinyang Wang, Zhuoyang Li, Qi Wang\*, Peifeng He\*
> Repository: https://github.com/sandy9707/scMisclassBounds

## Overview

When donor-level gene module expression shifts by $\Delta = \mu_1 - \mu_0$ between case and control single-cell RNA-seq cohorts, the symmetric Kitagawa identity partitions $\Delta = C + W$ into compositional ($C$) and within-state ($W$) components with respect to an operational non-RNA cell state $Z \in \{0, 1\}$. Because clinical RNA-only cohorts replace $Z$ with an external RNA proxy $D$ whose misclassification rates drift across conditions and depend on outcomes, plug-in attribution can incur substantial bias even at $\text{AUROC} = 1.0$, and naive matrix inversion becomes numerically unstable near zero Youden separation ($J = \text{Se} + \text{Sp} - 1 \approx 0$).

`scMisclassBounds` (`kitagawa_bounds`) implements:
- **External multimodal bridge calibration** (`bridge_estimate`): donor-equal ratio-of-means transition estimator $\hat{T}_0$ with simultaneous Bonferroni donor-$t$ confidence box $\Theta_B$ ($\alpha_B = 0.02$) and automatic sparse-state relaxation.
- **Three-tier nested drift hierarchy** (`Tier 0`, `Tier 1`, `Tier 2` with monotone tier selection) allowing unrestricted outcome-conditional misclassification $P_a(D \mid Z, Y)$ and optional anchor mismatch $\|T_0^{\text{target}} - T_B\|_\infty \le \delta_0$.
- **Compatibility auditing and six-entry $L_1$ empirical projection** (`global_projection.py`): Hoeffding-protected, unexpanded donor-$t$, and fixed-point checks paired with certified spatial branch-and-bound projection onto the reachable marginal set $\mathcal{F}(\Theta_B, \delta)$.
- **Zero-division 2D McCormick branch-and-bound outer envelopes** (`global_endpoints.py`): global outer bounds on $[\varepsilon_\pi, 1 - \varepsilon_\pi]^2 = [0.01, 0.99]^2$ solved in IEEE-754 double-precision HiGHS without dividing by $J$, stopping at duality gap $\le \varepsilon_{\text{grid}} = 0.01$ or returning `UNRESOLVED`.
- **Joint donor-cluster bootstrap dominance inference and discrete breakdown frontiers** (`decision_rules.py`, `solver.py`): paired raw/projected shift qualification yielding `COMPOSITION_DOMINATED` (`SUPPORT`), `EXCLUDE_COMPOSITION_DOMINATED` (`EXCLUDE`), `INDETERMINATE`, `INFEASIBLE`, or `UNRESOLVED`.

## Requirements and Installation

- **Operating system**: Platform-independent (tested on Linux x86_64 and macOS arm64)
- **Programming language**: Python $\ge 3.10$
- **Core dependencies**: `numpy >= 2.0.0`, `scipy >= 1.14.0` (bundled HiGHS LP solver), `pandas >= 2.2.0`
- **Optional cohort-preprocessing dependencies**: `h5py`, `anndata`, `celltypist`, `matplotlib`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Quick Start & Smoke Verification

Run the self-contained verification suite (rational counterexample, tail-envelope LP parity, 112-stratum ADEMP calibration, $J = 0$ jump discontinuity without division, compatibility/projection, paired projection guard, and an end-to-end certified donor-cluster bootstrap run):

```bash
python3 -m unittest discover -s tests -v
```

### Minimal Python Example

```python
from kitagawa_bounds import dgp, solver

# Generate one donor-cluster dataset from ADEMP calibration cell C01
bridge_counts, target_donors, boot_indices = dgp.generate("C01", rep=1001)

# Certify Tier 1 outer envelope under cross-arm drift radius delta = 0.05
result = solver.run_replicate("C01", rep=1001, inner=100, replicate_timeout=15.0)
print(
    result["cert_status"],
    result["primary_decision"],
    f"[{result['ci_L']:.4f}, {result['ci_U']:.4f}]",
)
```

## Reproducing Manuscript Experiments

1. **ADEMP 28-cell benchmark (30,000 replicates) and 10-setting proxy-quality sweep (6,000 replicates)**:
   ```bash
   python3 scripts/run_simulation_benchmark.py --suite all --workers 64 --inner 500 --output results/sim_benchmark
   ```
   A single cell can be run quickly with `--cells C01 --workers 4`.

2. **Multi-site bone marrow validation (GEO `GSE194122`)**:
   ```bash
   python3 scripts/run_gse194122_cohort.py --data-dir /path/to/GSE194122 --output-dir results/gse194122
   ```

3. **Human blood TEA-seq weak-proxy stress test (GEO `GSE214546`)**:
   ```bash
   python3 scripts/run_gse214546_cohort.py --data-dir /path/to/gse214546 --proto-path /path/to/gse214546_protocol.json --output-dir results/gse214546
   ```

4. **Clinical pure-RNA SLE breakdown frontiers (GEO `GSE314416` bridge + `GSE135779` target)**:
   ```bash
   python3 scripts/run_sle_clinical_cohort.py --data-dir /path/to/clinical_sle --output-dir results/clinical_sle
   ```

## Repository Structure

```text
├── config/
│   └── ademp_28cell_manifest.json    # Complete 28-cell + 10-setting ADEMP parameter manifest
├── src/kitagawa_bounds/
│   ├── __init__.py                   # Public package API
│   ├── decision_rules.py             # Symmetric Kitagawa identity, clipped-normal calibration, joint decision rules
│   ├── tail_envelope.py              # Exact fractional lower/upper tail profiles and supporting tangent cuts
│   ├── global_endpoints.py           # Zero-division 2D McCormick branch-and-bound HiGHS outer-envelope solver
│   ├── global_projection.py          # Compatibility checks and certified 6-entry L1 spatial-B&B projection
│   ├── solver.py                     # Bridge estimator, donor-cluster bootstrap, and comparator estimators
│   └── dgp.py                        # Hierarchical ADEMP data-generating process
├── scripts/
│   ├── run_simulation_benchmark.py   # 28-cell ADEMP benchmark + 10-setting sweep CLI
│   ├── run_gse194122_cohort.py       # GSE194122 CITE-seq / Multiome multi-site analysis
│   ├── run_gse214546_cohort.py       # GSE214546 TEA-seq weak-proxy stress test
│   └── run_sle_clinical_cohort.py    # GSE314416 + GSE135779 clinical SLE analysis
├── tests/
│   └── test_smoke.py                 # End-to-end mathematical and solver smoke tests
├── LICENSE                           # MIT License
├── pyproject.toml
└── requirements.txt
```

## License

Released under the [MIT License](LICENSE).
