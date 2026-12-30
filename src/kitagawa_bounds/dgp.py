"""Calibrated hierarchical ADEMP superpopulation and donor-cluster bootstrap generator."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import brentq, root
from scipy.special import softmax
from .decision_rules import moments, normal_rule, transitions

MANIFEST = json.loads((Path(__file__).resolve().parents[2] / 'config' / 'ademp_28cell_manifest.json').read_text())
CFG = MANIFEST['dgp']
CELLS = {c['cell_id']: c for c in MANIFEST['cells']}
SWEEP = MANIFEST['exploratory_phase_sweep']
for j, profile in enumerate(SWEEP['proxy_grid']):
    for k, d in enumerate(SWEEP['delta_grid']):
        i = 2*j+k
        key = f'E{i+1:02d}'
        CELLS[key] = dict(CELLS['C01'], cell_id=key, seed=2026122901+i,
                          delta_true=d, delta_spec=d, R=200, profile=profile)


@lru_cache(None)
def calibrated(key):
    c = CELLS[key]
    if 'profile' in c:
        p = c['profile']
        a = np.array(p['T0'])
        T = np.stack([a, a+c['delta_true']*np.array(p['direction'])])
    else:
        T = transitions(c, CFG)
    sd = CFG['sigma_tot']
    low, high = c['Y_support']
    loc, err = np.empty((2, 2)), np.empty((2, 2))
    intercept = np.full_like(T, -np.inf)
    mu = np.array([[c[f'mu_{a}{z}'] for z in (1, 0)] for a in (0, 1)])
    slope = c['proxy_Y_dep']*np.array(CFG['scores'])/sd
    for idx in np.ndindex(2, 2):
        target, row = mu[idx], T[idx]
        f = lambda x: moments(x, sd, low, high)[0]-target
        center = loc[idx] = brentq(f, low, high, xtol=1e-15)
        y, w = normal_rule(center, sd, low, high, (), 128)
        active = row > 0
        base = np.log(row[active])
        logits = base + (y[:, None]-target)*slope[active]
        def diff(b):
            return w@softmax(logits+np.r_[b, 0.], axis=1)-row[active]
        b = np.zeros(len(base)-1)
        if len(b):
            b = root(lambda v: diff(v)[:-1], b, tol=1e-12).x
        intercept[idx][active] = base+np.r_[b, 0.]
        err[idx] = max(abs(f(center)), abs(w@y-target), max(abs(diff(b))))
    if not (np.all(err <= 1e-12) and T.min() >= 0 and np.allclose(T.sum(2), 1, atol=1e-14, rtol=0)):
        raise ArithmeticError((key, err))
    return loc, mu, intercept, slope, err, T


def generate(key, rep):
    c = CELLS[key]
    if not (1 <= rep <= c['R'] or (key in ('C01','C04') and 1001 <= rep <= 1100)):
        raise ValueError((key, rep))
    def rng(stream):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence((c['seed'], rep, stream))))
    loc, mu, intercept, slope, _, _ = calibrated(key)
    lo, hi = c['cells_per_donor_range']
    sig, icc, k = CFG['sigma_tot'], c['ICC'], CFG['kappa']
    def donors(stream, N):
        g = rng(stream)
        a = int(stream == 2)
        pi = c[f'pi{a}']
        out = []
        for _ in range(N):
            n = g.integers(lo, hi+1)
            p = g.beta(k*pi, k*(1-pi))
            u = sig*np.sqrt(icc)*g.standard_normal()
            j = (g.random(n) >= p).astype(int)
            y = np.clip(loc[a,j]+u+sig*np.sqrt(1-icc)*g.standard_normal(n), *c['Y_support'])
            v = g.random(n)
            prob = softmax(intercept[a,j]+(y-mu[a,j])[:,None]*slope, axis=1)
            h = (v[:,None] >= prob[:,:2].cumsum(1)).sum(1)
            out.append((j,h,y))
        return out
    N = c['N_donor']
    bridge = np.array([np.bincount(3*j+h, minlength=6).reshape(2,3)/len(h)
                       for j,h,y in donors(0,c['N_bridge'])])
    target = [donors(s,N) for s in (1,2)]
    indices = [rng(s).integers(0,N,size=(500,N)) for s in (3,4)]
    return bridge, target, indices
