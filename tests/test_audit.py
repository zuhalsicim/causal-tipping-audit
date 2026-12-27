# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Regression tests verifying tipping, CSD EWS, causal reversal, and SVG determinism."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from causal_tipping_audit.causal_reversal import (
    round_bf16,
    run_causal_reversal_audit,
    ulp_at,
)
from causal_tipping_audit.ews_csd import run_csd_ews_audit
from causal_tipping_audit.plotting import render_summary_svg
from causal_tipping_audit.power_grid import run_power_grid_audit

ROOT = Path(__file__).resolve().parents[1]


def test_bf16_rounding_and_ulp_at_kelvin() -> None:
    assert ulp_at(288.15, "bf16") == 2.0
    assert ulp_at(288.15, "fp16") == 0.25
    assert math.isclose(ulp_at(288.15, "fp32"), 2.0 ** (8 - 23))
    arr = np.array([288.15, 289.1, 287.9], dtype=np.float64)
    rounded = round_bf16(arr)
    assert np.allclose(rounded, [288.0, 290.0, 288.0])


def test_power_grid_euler_false_safe_shift() -> None:
    rows = {r.name: r for r in run_power_grid_audit()}
    ref = rows["RK4 fp64 (ref, dt=5e-4)"]
    assert ref.r_crit == 51.0
    assert rows["RK4 fp32 (dt=5e-4)"].false_safe == 0
    euler_coarse = rows["Euler fp64 (dt=5e-3)"]
    assert euler_coarse.r_crit > ref.r_crit + 15.0
    assert euler_coarse.false_safe >= 20


def test_csd_perturbation_restores_auroc() -> None:
    rows = {r.mode: r for r in run_csd_ews_audit(n_trajectories=16, steps=1600, seed=7)}
    ref = rows["fp64_kelvin"]
    pert = rows["fp32_perturbation"]
    raw_f32 = rows["fp32_kelvin_raw"]
    raw_f16 = rows["fp16_kelvin_raw"]
    raw_bf16 = rows["bf16_kelvin_raw"]
    assert ref.auroc_var > 0.70
    assert abs(pert.auroc_var - ref.auroc_var) < 1e-6
    assert raw_f32.mean_unique_states < 100.0
    assert raw_f16.frozen_trajectories == raw_f16.n_trajectories
    assert raw_bf16.frozen_trajectories == raw_bf16.n_trajectories


def test_causal_reversal_hallucination_and_anomaly_fix() -> None:
    named, sweep = run_causal_reversal_audit(n_steps=20000, seed=2026)
    by_name = {c.name: c for c in named}
    assert not by_name["fp64 absolute (T0=288.15 K, sigma=0.05 K)"].spurious_reverse_detected
    assert not by_name["fp32 anomaly (dX=X-T0, Y)"].spurious_reverse_detected
    assert not by_name["bf16 anomaly (dX=X-T0, Y, sigma=0.40 K)"].spurious_reverse_detected
    assert by_name["fp16 absolute Kelvin (T0=288.15 K, sigma=0.05 K)"].granger_f_yx > 100.0
    assert by_name["bf16 absolute Kelvin (T0=288.15 K, sigma=0.40 K)"].granger_f_yx > 100.0
    assert by_name["fp32 absolute pressure (P0=101325 Pa, sigma=0.004 Pa)"].granger_f_yx > 10.0
    assert sweep[0].granger_f_yx < 5.0
    assert sweep[-1].granger_f_yx > 100.0


def test_saved_summary_and_svg_are_deterministic() -> None:
    summary_path = ROOT / "results" / "audit_summary.json"
    svg_path = ROOT / "docs" / "causal_tipping_summary.svg"
    assert summary_path.exists()
    assert svg_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert svg_path.read_text(encoding="utf-8") == render_summary_svg(summary)
