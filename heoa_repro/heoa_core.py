"""Shared mathematical operators for the Human Evolutionary Optimization Algorithm (HEOA).

Unifies initialization, Lévy flight, exploration (Eqs. 3-7), and development role
updates (Eqs. 8-12) across both unconstrained benchmarks (`heoa_visual.py`) and
constrained 3-bar truss optimization (`heoa_truss_repro.py`).
"""

from __future__ import annotations

from math import gamma, pi, sin
from typing import Tuple

import numpy as np

EXPLORER_EXP_CLIP: Tuple[float, float] = (-50.0, 50.0)
SAFE_DENOM_MIN: float = 1e-12


def logistic_chaos_init(
    n: int,
    dim: int,
    lb: np.ndarray,
    ub: np.ndarray,
    alpha: float = 4.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Initialize population via Logistic chaotic map (Eqs. 1-2)."""
    if rng is None:
        rng = np.random.default_rng()
    x = rng.random(dim)
    pop = np.empty((n, dim), dtype=float)
    for i in range(n):
        x = alpha * x * (1.0 - x)
        pop[i] = x
    return lb + (ub - lb) * pop


def levy_flight(
    dim: int,
    gamma_val: float = 1.5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate Mantegna Lévy flight step vector with zero-division guard."""
    if rng is None:
        rng = np.random.default_rng()
    sigma = (
        gamma(1.0 + gamma_val)
        * sin(pi * gamma_val / 2.0)
        / (
            gamma((1.0 + gamma_val) / 2.0)
            * gamma_val
            * (2.0 ** ((gamma_val - 1.0) / 2.0))
        )
    ) ** (1.0 / gamma_val)
    u = rng.normal(0.0, sigma, size=dim)
    v = rng.normal(0.0, 1.0, size=dim)
    return u / (np.maximum(np.abs(v), SAFE_DENOM_MIN) ** (1.0 / gamma_val))


def split_role_indices(rank_idx: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition sorted population indices into Leaders/Explorers/Followers/Losers (40/40/10/10%)."""
    idx = np.asarray(rank_idx, dtype=int)
    n_leader = int(0.4 * n)
    n_explorer = int(0.4 * n)
    n_follower = int(0.1 * n)
    leaders = idx[:n_leader]
    explorers = idx[n_leader : n_leader + n_explorer]
    followers = idx[n_leader + n_explorer : n_leader + n_explorer + n_follower]
    losers = idx[n_leader + n_explorer + n_follower :]
    return leaders, explorers, followers, losers


def exploration_step(
    x_i: np.ndarray,
    x_best: np.ndarray,
    x_mean: np.ndarray,
    t: int,
    max_iter: int,
    lb: np.ndarray,
    ub: np.ndarray,
    gamma_val: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unified Human Exploration Stage update (Eqs. 3-7)."""
    dim = x_i.size
    progress = 1.0 - t / max_iter
    beta = 0.2 * progress * (x_i - x_mean)
    delta = rng.uniform(100.0, 2000.0)
    fjump = np.abs(ub - lb) / delta
    fjump = np.where(fjump == 0.0, 1e-6, fjump)
    jump = np.floor(rng.random(dim) / fjump) * fjump
    jump *= rng.choice([-1.0, 1.0], size=dim)
    x_new = (
        beta * progress * (x_i - x_best) * levy_flight(dim, gamma_val=gamma_val, rng=rng)
        + x_best * progress
        + (x_mean - x_best) * jump
    )
    return np.clip(x_new, lb, ub)


def leader_step(
    x_i: np.ndarray,
    omega: float,
    t: int,
    max_iter: int,
    a: float,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unified Leaders update (Eq. 8) with zero-division protection."""
    dim = x_i.size
    if rng.random() < a:
        denom = max(rng.random(), SAFE_DENOM_MIN) * max_iter
        exponent = float(np.clip(-t / denom, EXPLORER_EXP_CLIP[0], EXPLORER_EXP_CLIP[1]))
        x_new = omega * x_i * np.exp(exponent)
    else:
        r_n = rng.normal(0.0, 1.0, size=dim)
        x_new = omega * x_i + r_n * np.ones(dim)
    return np.clip(x_new, lb, ub)


def explorer_step(
    x_i: np.ndarray,
    x_worst: np.ndarray,
    rank: int,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unified Explorers update (Eq. 10) normalized by search-box span and safely clipped.

    Normalizing coordinates to [0, 1] via ``u = (x - lb) / span`` preserves exact
    equivalence on unit domains ([0, 1]^D such as the 3-bar truss) while preventing
    IEEE-754 float64 overflow in ``exp(...)`` on wide-domain benchmarks (e.g., Griewank
    [-600, 600]). The exponent is additionally clipped to [-50, 50].
    """
    dim = x_i.size
    span = np.where((ub - lb) > 0.0, ub - lb, 1.0)
    u_worst = (x_worst - lb) / span
    u_i = (x_i - lb) / span
    exponent = (u_worst ** 2 - u_i ** 2) / (float(rank) ** 2)
    exponent = np.clip(exponent, EXPLORER_EXP_CLIP[0], EXPLORER_EXP_CLIP[1])
    r_n = rng.normal(0.0, 1.0, size=dim)
    x_new = r_n * np.exp(exponent)
    return np.clip(x_new, lb, ub)


def follower_step(
    x_i: np.ndarray,
    x_best: np.ndarray,
    omega: float,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unified Followers update (Eq. 11)."""
    dim = x_i.size
    r_d = rng.uniform(1.0, max(1.0, float(dim)))
    x_new = x_i + omega * r_d * (x_best - x_i)
    return np.clip(x_new, lb, ub)


def loser_step(
    x_i: np.ndarray,
    x_best: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unified Losers update (Eq. 12)."""
    dim = x_i.size
    r_n = rng.normal(0.0, 1.0, size=dim)
    x_new = x_best + (x_best - x_i) * r_n
    return np.clip(x_new, lb, ub)
