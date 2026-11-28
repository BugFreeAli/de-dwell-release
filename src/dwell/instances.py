from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from .m0 import Instance


def info_bits(a: float) -> float:
    if a in (0.0, 1.0):
        return 1.0
    return 1.0 + a * math.log2(a) + (1 - a) * math.log2(1 - a)


def make_instance(master_seed: int, idx: int, n: int, rho: float, s: int, a: float,
                  D: Tuple[int, int] = (2, 5), value_set: Tuple[int, ...] = (1, 2, 3),
                  u_low: float = 0.35) -> Tuple[Instance, Dict[str, float]]:
    rng = np.random.default_rng([master_seed, idx])
    values = tuple(float(v) for v in rng.choice(value_set, size=n))
    labels = rng.integers(0, 2, size=n)
    u = rng.uniform(u_low, 1.0, size=n)
    last = int(rng.integers(n))
    p_hard = [a if l == 1 else 1.0 - a for l in labels]
    prior = tuple((1.0 - ph, ph) for ph in p_hard)
    exp_dwell = [pr[0] * D[0] + pr[1] * D[1] for pr in prior]
    d_max = max(D[0], int(round(sum(exp_dwell) / rho)))
    deadlines = [max(D[0], int(round(ui * d_max))) for ui in u]
    deadlines[last] = d_max
    inst = Instance(D=tuple(D), s=s, values=values, deadlines=tuple(deadlines), prior=prior)
    rho_dbf = max(sum(e for e, dl in zip(exp_dwell, deadlines) if dl <= t) / t for t in set(deadlines))
    realised = {
        "rho_dbf": rho_dbf,
        "rho_hat": sum(exp_dwell) / d_max,
        "sigma_hat": s / (sum(exp_dwell) / n),
        "info_bits": info_bits(a),
        "d_max": d_max,
    }
    return inst, realised


def info_bits_k(a: float, K: int) -> float:
    if a >= 1.0:
        return math.log2(K)
    h = -a * math.log2(a) - (1 - a) * math.log2((1 - a) / (K - 1))
    return math.log2(K) - h


def make_instance_k(master_seed: int, idx: int, n: int, rho: float, s: int, a: float,
                    D: Tuple[int, ...] = (2, 5), value_set: Tuple[int, ...] = (1, 2, 3),
                    u_low: float = 0.35) -> Tuple[Instance, Dict[str, float]]:
    K = len(D)
    rng = np.random.default_rng([master_seed, idx])
    values = tuple(float(v) for v in rng.choice(value_set, size=n))
    labels = rng.integers(0, K, size=n)
    u = rng.uniform(u_low, 1.0, size=n)
    last = int(rng.integers(n))
    prior = tuple(tuple(a if k == int(l) else (1.0 - a) / (K - 1) for k in range(K)) for l in labels)
    exp_dwell = [sum(p * d for p, d in zip(pr, D)) for pr in prior]
    d_max = max(D[0], int(round(sum(exp_dwell) / rho)))
    deadlines = [max(D[0], int(round(ui * d_max))) for ui in u]
    deadlines[last] = d_max
    inst = Instance(D=tuple(D), s=s, values=values, deadlines=tuple(deadlines), prior=prior)
    rho_dbf = max(sum(e for e, dl in zip(exp_dwell, deadlines) if dl <= t) / t for t in set(deadlines))
    realised = {
        "rho_dbf": rho_dbf,
        "rho_hat": sum(exp_dwell) / d_max,
        "sigma_hat": s / (sum(exp_dwell) / n),
        "info_bits": info_bits_k(a, K),
        "d_max": d_max,
    }
    return inst, realised
