# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Precision-induced causal reversal audit for unidirectional coupled systems (X -> Y)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CausalReversalCase:
    name: str
    precision: str
    baseline_x0: float
    sigma_x: float
    ulp_x0: float
    ulp_over_sigma: float
    granger_f_xy: float
    granger_f_yx: float
    partial_corr_xy: float
    partial_corr_yx: float
    spurious_reverse_detected: bool


def round_bf16(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact IEEE-754 round-to-nearest-even bfloat16 rounding in pure NumPy."""
    f32 = np.asarray(arr, dtype=np.float32)
    u = f32.view(np.uint32).copy()
    finite = np.isfinite(f32)
    u_fin = u[finite]
    lsb = (u_fin >> np.uint32(16)) & np.uint32(1)
    rounded = (u_fin + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    u[finite] = rounded
    return np.asarray(u.view(np.float32), dtype=np.float64)


def ulp_at(value: float, precision: str) -> float:
    """Return spacing (1 ULP) at |value| for fp64, fp32, fp16, or bf16."""
    if value == 0.0:
        return 0.0
    exp = math.floor(math.log2(abs(value)))
    mantissa_bits = {"fp64": 52, "fp32": 23, "fp16": 10, "bf16": 7}[precision]
    return float(2.0 ** (exp - mantissa_bits))


def _quantize_1d(arr: NDArray[np.float64], precision: str) -> NDArray[np.float64]:
    if precision == "fp64":
        return arr.astype(np.float64, copy=True)
    if precision == "fp32":
        return arr.astype(np.float32).astype(np.float64)
    if precision == "fp16":
        return arr.astype(np.float16).astype(np.float64)
    if precision == "bf16":
        return round_bf16(arr)
    raise ValueError(f"Unsupported precision: {precision}")


def granger_f_and_partial_corr(
    cause: NDArray[np.float64],
    effect: NDArray[np.float64],
    lag: int = 3,
) -> tuple[float, float]:
    """Compute OLS Granger F-statistic and lag-1 partial correlation controlling for own lags."""
    n = len(effect) - lag
    y = effect[lag:]
    x_own = np.column_stack(
        [np.ones(n)] + [effect[lag - k : len(effect) - k] for k in range(1, lag + 1)]
    )
    x_full = np.column_stack(
        [x_own] + [cause[lag - k : len(cause) - k] for k in range(1, lag + 1)]
    )
    beta_r, *_ = np.linalg.lstsq(x_own, y, rcond=None)
    beta_u, *_ = np.linalg.lstsq(x_full, y, rcond=None)
    rss_r = float(np.sum((y - x_own @ beta_r) ** 2))
    rss_u = float(np.sum((y - x_full @ beta_u) ** 2))
    df1 = lag
    df2 = n - x_full.shape[1]
    if rss_r <= 1e-30:
        f_stat = 0.0
    else:
        f_stat = max(0.0, ((rss_r - rss_u) / df1) / max(rss_u / df2, 1e-30))

    # Lag-1 partial correlation corr(cause_{t-1}, effect_t | effect_{t-1..t-lag})
    res_y = y - x_own @ beta_r
    c_lag1 = cause[lag - 1 : len(cause) - 1]
    beta_c, *_ = np.linalg.lstsq(x_own, c_lag1, rcond=None)
    res_c = c_lag1 - x_own @ beta_c
    denom = math.sqrt(float(np.dot(res_y, res_y)) * float(np.dot(res_c, res_c)))
    pcorr = float(np.dot(res_y, res_c) / denom) if denom > 1e-30 else 0.0
    return f_stat, pcorr


def generate_unidirectional_series(
    n_steps: int = 20000,
    seed: int = 2026,
    a_x: float = 0.92,
    a_y: float = 0.70,
    c_xy: float = 0.85,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate unit-scale strictly unidirectional AR(1) pair X -> Y (c_{Y->X} = 0)."""
    rng = np.random.default_rng(seed)
    dx = np.zeros(n_steps, dtype=np.float64)
    y = np.zeros(n_steps, dtype=np.float64)
    ex = rng.standard_normal(n_steps)
    ey = rng.standard_normal(n_steps) * (1.0 / 3.0)
    for t in range(1, n_steps):
        dx[t] = a_x * dx[t - 1] + ex[t]
        y[t] = a_y * y[t - 1] + c_xy * dx[t - 1] + ey[t]
    return dx, y


def run_causal_reversal_audit(
    n_steps: int = 20000,
    seed: int = 2026,
) -> tuple[list[CausalReversalCase], list[CausalReversalCase]]:
    """Run named physical baseline cases plus a dimensionless ulp(X0)/sigma_X sweep."""
    dx_unit, y_unit = generate_unidirectional_series(n_steps=n_steps, seed=seed)

    def _eval(name: str, precision: str, x0: float, sigma: float) -> CausalReversalCase:
        dx = dx_unit * sigma
        y = y_unit * sigma
        xo = _quantize_1d(x0 + dx, precision) - x0
        yo = _quantize_1d(y, precision)
        f_xy, pc_xy = granger_f_and_partial_corr(xo, yo, lag=3)
        f_yx, pc_yx = granger_f_and_partial_corr(yo, xo, lag=3)
        u = ulp_at(x0, precision)
        # Critical F(3, ~20000) at p = 1e-4 is 6.91; use conservative 10.0 (~p < 1.3e-6)
        return CausalReversalCase(
            name=name,
            precision=precision,
            baseline_x0=x0,
            sigma_x=sigma,
            ulp_x0=u,
            ulp_over_sigma=u / sigma if sigma > 0.0 else 0.0,
            granger_f_xy=f_xy,
            granger_f_yx=f_yx,
            partial_corr_xy=pc_xy,
            partial_corr_yx=pc_yx,
            spurious_reverse_detected=f_yx > 10.0,
        )

    named = [
        _eval("fp64 absolute (T0=288.15 K, sigma=0.05 K)", "fp64", 288.15, 0.05),
        _eval("fp32 anomaly (dX=X-T0, Y)", "fp32", 0.0, 0.05),
        _eval("fp32 absolute pressure (P0=101325 Pa, sigma=0.004 Pa)", "fp32", 101325.0, 0.004),
        _eval("fp16 absolute Kelvin (T0=288.15 K, sigma=0.05 K)", "fp16", 288.15, 0.05),
        _eval("bf16 absolute Kelvin (T0=288.15 K, sigma=0.40 K)", "bf16", 288.15, 0.40),
        _eval("bf16 anomaly (dX=X-T0, Y, sigma=0.40 K)", "bf16", 0.0, 0.40),
    ]

    # Dimensionless sweep: vary sigma under fp16 at X0=288.15 (ulp = 0.25)
    u_fp16 = ulp_at(288.15, "fp16")
    ratios = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0]
    sweep = [
        _eval(f"ulp/sigma={r:.2f}", "fp16", 288.15, u_fp16 / r)
        for r in ratios
    ]
    return named, sweep
