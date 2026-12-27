# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Ritchie et al. (2023) 3-bus power-grid rate-induced voltage collapse audit."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from causal_tipping_audit.causal_reversal import round_bf16


@dataclass(frozen=True)
class PowerGridAuditRow:
    name: str
    method: str
    precision: str
    dt: float
    r_crit: float
    tipped_count: int
    total_ramps: int
    false_safe: int
    false_collapse: int


def _cast_precision(arr: NDArray[np.float64], precision: str) -> NDArray[np.float64]:
    if precision == "fp64":
        return arr.astype(np.float64, copy=False)
    if precision == "fp32":
        return arr.astype(np.float32).astype(np.float64)
    if precision == "fp16":
        return arr.astype(np.float16).astype(np.float64)
    if precision == "bf16":
        return round_bf16(arr)
    raise ValueError(f"Unsupported precision: {precision}")


def power_grid_drift(
    state: NDArray[np.float64],
    q1: NDArray[np.float64],
    precision: str = "fp64",
) -> NDArray[np.float64]:
    """4D power-grid ODE drift (Ritchie et al. 2023; Budd & Wilson 2002)."""
    m_gen, d_m, p_m = 0.3, 0.05, 1.0
    k_pw, k_pv, k_qw, k_qv, k_qv2 = 0.4, 0.3, -0.03, -2.8, 2.1
    t_load, p_0, q_0, p_1 = 8.5, 0.6, 1.3, 5.0
    v_m, y_m, theta_m = 1.0, 5.0, -5.0 * math.pi / 180.0
    v_0p, y_0p, theta_0p = 2.5, 8.0, -12.0 * math.pi / 180.0
    sin_tm, cos_tm = math.sin(theta_m), math.cos(theta_m)
    sin_t0, cos_t0 = math.sin(theta_0p), math.cos(theta_0p)

    dm = state[..., 0]
    wm = state[..., 1]
    delta = state[..., 2]
    volt = state[..., 3]

    p_l = (
        -v_0p * volt * y_0p * np.sin(delta + theta_0p)
        - v_m * volt * y_m * np.sin(delta - dm + theta_m)
        + (y_0p * sin_t0 + y_m * sin_tm) * (volt * volt)
    )
    q_l = (
        v_0p * volt * y_0p * np.cos(delta + theta_0p)
        + v_m * volt * y_m * np.cos(delta - dm + theta_m)
        - (y_0p * cos_t0 + y_m * cos_tm) * (volt * volt)
    )
    p_e = -v_m * volt * y_m * np.sin(delta - dm - theta_m) - (v_m * v_m) * y_m * sin_tm

    ddm = wm
    dwm = (-d_m * wm + p_m - p_e) / m_gen
    dd = (-k_qv * volt - k_qv2 * (volt * volt) + q_l - q_0 - q1) / k_qw
    dv = (
        k_pw * k_qv2 * (volt * volt)
        + (k_pw * k_qv - k_qw * k_pv) * volt
        + k_pw * (q_0 + q1 - q_l)
        - k_qw * (p_0 + p_1 - p_l)
    ) / (t_load * k_qw * k_pv)
    out = np.stack([ddm, dwm, dd, dv], axis=-1)
    return _cast_precision(out, precision)


def simulate_power_grid_batch(
    r_vals: NDArray[np.float64],
    dt: float,
    method: str = "rk4",
    precision: str = "fp64",
    q_shift: float = 4.5,
) -> NDArray[np.bool_]:
    """Return boolean collapse mask (V < 0.5) across a vector of ramp rates r."""
    n = len(r_vals)
    init = np.array([0.0695047955, 0.0, -0.0923121198, 1.51506595], dtype=np.float64)
    y = _cast_precision(np.tile(init, (n, 1)), precision)
    t_vals = np.arange(-1.0, 0.5, dt, dtype=np.float64)
    collapsed = np.zeros(n, dtype=np.bool_)

    def q_of(t_scalar: float) -> NDArray[np.float64]:
        if t_scalar < 0.0:
            arg = np.clip(r_vals * t_scalar, -50.0, 0.0)
            q = 5.0 + q_shift / np.cosh(arg)
        else:
            q = np.full(n, 5.0 + q_shift, dtype=np.float64)
        return _cast_precision(q, precision)

    for t in t_vals[:-1]:
        qc = q_of(float(t))
        qm = q_of(float(t + 0.5 * dt))
        qn = q_of(float(t + dt))
        if method == "rk4":
            k1 = power_grid_drift(y, qc, precision)
            k2 = power_grid_drift(_cast_precision(y + 0.5 * dt * k1, precision), qm, precision)
            k3 = power_grid_drift(_cast_precision(y + 0.5 * dt * k2, precision), qm, precision)
            k4 = power_grid_drift(_cast_precision(y + dt * k3, precision), qn, precision)
            nxt = _cast_precision(y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), precision)
        elif method == "euler":
            k1 = power_grid_drift(y, qc, precision)
            nxt = _cast_precision(y + dt * k1, precision)
        else:
            raise ValueError(f"Unsupported method: {method}")
        bad = collapsed | (nxt[:, 3] <= 0.0) | (~np.isfinite(nxt).all(axis=1))
        y = np.where(bad[:, None], y, nxt)
        y[bad, 3] = 0.0
        collapsed = bad
    return np.asarray(y[:, 3] < 0.5, dtype=np.bool_)


def run_power_grid_audit() -> list[PowerGridAuditRow]:
    """Sweep ramp rates r in [30, 130] across integrators and floating-point precisions."""
    r_grid = np.linspace(30.0, 130.0, 101, dtype=np.float64)
    ref = simulate_power_grid_batch(r_grid, dt=0.0005, method="rk4", precision="fp64")
    configs: list[tuple[str, str, str, float]] = [
        ("RK4 fp64 (ref, dt=5e-4)", "rk4", "fp64", 0.0005),
        ("RK4 fp32 (dt=5e-4)", "rk4", "fp32", 0.0005),
        ("RK4 fp16 (dt=5e-4)", "rk4", "fp16", 0.0005),
        ("RK4 bf16 (dt=5e-4)", "rk4", "bf16", 0.0005),
        ("RK4 fp64 (dt=5e-3)", "rk4", "fp64", 0.005),
        ("Euler fp64 (dt=5e-4)", "euler", "fp64", 0.0005),
        ("Euler fp64 (dt=2e-3)", "euler", "fp64", 0.002),
        ("Euler fp64 (dt=5e-3)", "euler", "fp64", 0.005),
    ]
    rows: list[PowerGridAuditRow] = []
    for name, method, prec, dt in configs:
        got = (
            ref
            if (method == "rk4" and prec == "fp64" and dt == 0.0005)
            else simulate_power_grid_batch(r_grid, dt=dt, method=method, precision=prec)
        )
        r_crit = float(r_grid[int(np.argmax(got))]) if bool(got.any()) else float("nan")
        rows.append(
            PowerGridAuditRow(
                name=name,
                method=method,
                precision=prec,
                dt=dt,
                r_crit=r_crit,
                tipped_count=int(got.sum()),
                total_ramps=len(r_grid),
                false_safe=int((ref & ~got).sum()),
                false_collapse=int((~ref & got).sum()),
            )
        )
    return rows
