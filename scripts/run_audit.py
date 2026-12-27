# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Run full CPU audit, write JSON summary, and render deterministic SVG."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from causal_tipping_audit.causal_reversal import run_causal_reversal_audit
from causal_tipping_audit.ews_csd import run_csd_ews_audit
from causal_tipping_audit.plotting import render_summary_svg
from causal_tipping_audit.power_grid import run_power_grid_audit

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "audit_summary.json"
OUT_SVG = ROOT / "docs" / "causal_tipping_summary.svg"


def main() -> None:
    pg_rows = run_power_grid_audit()
    ews_rows = run_csd_ews_audit(n_trajectories=32, steps=2400, seed=42)
    named_cr, sweep_cr = run_causal_reversal_audit(n_steps=20000, seed=2026)

    summary = {
        "power_grid": [dataclasses.asdict(r) for r in pg_rows],
        "ews_csd": [dataclasses.asdict(r) for r in ews_rows],
        "causal_reversal_named": [dataclasses.asdict(r) for r in named_cr],
        "causal_reversal_sweep": [dataclasses.asdict(r) for r in sweep_cr],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    OUT_SVG.write_text(render_summary_svg(summary), encoding="utf-8")

    print("=== 1. Ritchie 3-Bus Power Grid R-Tipping ===")
    for r in pg_rows:
        print(
            f"  {r.name:26s} | r_crit={r.r_crit:5.1f} | tipped={r.tipped_count:3d} "
            f"| FS={r.false_safe:2d} | FC={r.false_collapse:2d}"
        )
    print("\n=== 2. Kelvin CSD Early-Warning AUROC (288.15 K) ===")
    for r in ews_rows:
        print(
            f"  {r.mode:20s} | AUROC(AR1)={r.auroc_ar1:.3f} | AUROC(Var)={r.auroc_var:.3f} "
            f"| unique={r.mean_unique_states:6.1f} "
            f"| frozen={r.frozen_trajectories}/{r.n_trajectories}"
        )
    print("\n=== 3. ULP-Asymmetry Causal Reversal (True: X -> Y ONLY) ===")
    for r in named_cr:
        print(
            f"  {r.name:56s} | ulp/sig={r.ulp_over_sigma:5.2f} "
            f"| F(X->Y)={r.granger_f_xy:8.1f} | F(Y->X)={r.granger_f_yx:6.2f} "
            f"| pcorr(Y->X)={r.partial_corr_yx:+.4f}"
        )


if __name__ == "__main__":
    main()
