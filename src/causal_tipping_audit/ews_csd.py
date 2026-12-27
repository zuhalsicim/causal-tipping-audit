# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Critical Slowing Down (CSD) early-warning signal audit under Kelvin baseline offset."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from causal_tipping_audit.causal_reversal import round_bf16


@dataclass(frozen=True)
class EwsPrecisionResult:
    mode: str
    mean_tau_ar1_tipping: float
    mean_tau_ar1_null: float
    auroc_ar1: float
    auroc_var: float
    mean_unique_states: float
    frozen_trajectories: int
    n_trajectories: int


def _rolling_ar1_and_var(x: NDArray[np.float64], win: int = 300) -> tuple[
    NDArray[np.float64], NDArray[np.float64]
]:
    n = len(x)
    m = n - win + 1
    ar1 = np.full(m, np.nan, dtype=np.float64)
    var = np.full(m, np.nan, dtype=np.float64)
    stride = 10
    idx = np.arange(0, m, stride)
    for pos in idx:
        seg = x[pos : pos + win]
        seg_c = seg - float(np.mean(seg))
        v = float(np.mean(seg_c * seg_c))
        var[pos] = v
        denom = float(np.dot(seg_c[:-1], seg_c[:-1]))
        if denom > 1e-30:
            ar1[pos] = float(np.dot(seg_c[:-1], seg_c[1:]) / denom)
    return ar1[idx], var[idx]


def kendall_tau(series: NDArray[np.float64]) -> float:
    """Exact Kendall's tau against monotonic time index."""
    vals = series[np.isfinite(series)]
    m = len(vals)
    if m < 8:
        return float("nan")
    num = 0
    for i in range(m - 1):
        diff = vals[i + 1 :] - vals[i]
        num += int(np.sum(diff > 0.0)) - int(np.sum(diff < 0.0))
    return float(num) / (0.5 * m * (m - 1))


def auroc_scores(pos: list[float], neg: list[float]) -> float:
    """Exact Mann-Whitney AUROC; NaN scores map to 0.0 (uninformative detector)."""
    p_clean = [0.0 if not math.isfinite(v) else v for v in pos]
    n_clean = [0.0 if not math.isfinite(v) else v for v in neg]
    wins = 0.0
    for pv in p_clean:
        for nv in n_clean:
            if pv > nv:
                wins += 1.0
            elif pv == nv:
                wins += 0.5
    return wins / float(len(p_clean) * len(n_clean))


def _simulate_batch(
    mu_schedule: NDArray[np.float64],
    eps_batch: NDArray[np.float64],
    mode: str,
    dt: float = 0.02,
    sigma: float = 1.2e-4,
    t0: float = 288.15,
) -> NDArray[np.float64]:
    """Vectorized batch rollout of dX = (mu(t) X - X^3) dt + sigma dW around T0=288.15 K."""
    n_traj, steps = eps_batch.shape
    noise_dt = sigma * math.sqrt(dt)
    out = np.empty((n_traj, steps), dtype=np.float64)

    if mode == "fp64_kelvin":
        t_cur = np.full(n_traj, t0, dtype=np.float64)
        for k in range(steps):
            x = t_cur - t0
            t_cur = t_cur + dt * (mu_schedule[k] * x - x * x * x) + noise_dt * eps_batch[:, k]
            out[:, k] = t_cur
    elif mode == "fp32_kelvin_raw":
        t0_f = np.float32(t0)
        dt_f = np.float32(dt)
        t_cur32 = np.full(n_traj, t0_f, dtype=np.float32)
        for k in range(steps):
            x32 = t_cur32 - t0_f
            mu_f = np.float32(mu_schedule[k])
            inc = (noise_dt * eps_batch[:, k]).astype(np.float32)
            t_cur32 = (t_cur32 + dt_f * (mu_f * x32 - x32 * x32 * x32) + inc).astype(np.float32)
            out[:, k] = t_cur32.astype(np.float64)
    elif mode == "fp32_perturbation":
        dt_f = np.float32(dt)
        x32 = np.zeros(n_traj, dtype=np.float32)
        for k in range(steps):
            mu_f = np.float32(mu_schedule[k])
            inc = (noise_dt * eps_batch[:, k]).astype(np.float32)
            x32 = (x32 + dt_f * (mu_f * x32 - x32 * x32 * x32) + inc).astype(np.float32)
            out[:, k] = t0 + x32.astype(np.float64)
    elif mode == "fp16_kelvin_raw":
        t0_h = np.float16(t0)
        dt_h = np.float16(dt)
        t_cur16 = np.full(n_traj, t0_h, dtype=np.float16)
        for k in range(steps):
            x16 = t_cur16 - t0_h
            mu_h = np.float16(mu_schedule[k])
            inc = (noise_dt * eps_batch[:, k]).astype(np.float16)
            t_cur16 = (t_cur16 + dt_h * (mu_h * x16 - x16 * x16 * x16) + inc).astype(np.float16)
            out[:, k] = t_cur16.astype(np.float64)
    elif mode == "bf16_kelvin_raw":
        t_cur = round_bf16(np.full(n_traj, t0, dtype=np.float64))
        t0_b = float(round_bf16(np.array([t0]))[0])
        for k in range(steps):
            x = round_bf16(t_cur - t0_b)
            drift = round_bf16(mu_schedule[k] * x - x * x * x)
            t_cur = round_bf16(t_cur + dt * drift + noise_dt * eps_batch[:, k])
            out[:, k] = t_cur
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return out


def run_csd_ews_audit(
    n_trajectories: int = 32,
    steps: int = 2400,
    seed: int = 42,
) -> list[EwsPrecisionResult]:
    """Compare approaching-bifurcation vs stable-null CSD AUROC across precision modes."""
    rng = np.random.default_rng(seed)
    eps_tip = rng.standard_normal((n_trajectories, steps))
    eps_null = rng.standard_normal((n_trajectories, steps))
    mu_tip = np.linspace(-1.2, -0.05, steps, dtype=np.float64)
    mu_null = np.full(steps, -0.8, dtype=np.float64)

    modes = [
        "fp64_kelvin",
        "fp32_perturbation",
        "fp32_kelvin_raw",
        "fp16_kelvin_raw",
        "bf16_kelvin_raw",
    ]
    results: list[EwsPrecisionResult] = []
    for mode in modes:
        tip_batch = _simulate_batch(mu_tip, eps_tip, mode=mode)
        null_batch = _simulate_batch(mu_null, eps_null, mode=mode)
        tau_ar1_tip: list[float] = []
        tau_var_tip: list[float] = []
        tau_ar1_null: list[float] = []
        tau_var_null: list[float] = []
        uniques: list[int] = []
        frozen = 0
        for i in range(n_trajectories):
            ar1_t, var_t = _rolling_ar1_and_var(tip_batch[i], win=300)
            ar1_n, var_n = _rolling_ar1_and_var(null_batch[i], win=300)
            tau_ar1_tip.append(kendall_tau(ar1_t))
            tau_var_tip.append(kendall_tau(var_t))
            tau_ar1_null.append(kendall_tau(ar1_n))
            tau_var_null.append(kendall_tau(var_n))
            u = int(len(np.unique(tip_batch[i])))
            uniques.append(u)
            if u <= 1:
                frozen += 1

        valid_tip = [v for v in tau_ar1_tip if math.isfinite(v)]
        valid_null = [v for v in tau_ar1_null if math.isfinite(v)]
        results.append(
            EwsPrecisionResult(
                mode=mode,
                mean_tau_ar1_tipping=(
                    float(np.mean(valid_tip)) if valid_tip else float("nan")
                ),
                mean_tau_ar1_null=(
                    float(np.mean(valid_null)) if valid_null else float("nan")
                ),
                auroc_ar1=auroc_scores(tau_ar1_tip, tau_ar1_null),
                auroc_var=auroc_scores(tau_var_tip, tau_var_null),
                mean_unique_states=float(np.mean(uniques)),
                frozen_trajectories=frozen,
                n_trajectories=n_trajectories,
            )
        )
    return results
