# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0
"""Deterministic zero-dependency 3-panel SVG figure for causal-tipping-audit."""

from __future__ import annotations

import math
from typing import Any


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_summary_svg(summary: dict[str, Any]) -> str:
    """Render a 3-panel vector summary (R-tipping, CSD AUROC, ULP causal reversal)."""
    w, h = 1140, 410
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Integrator and precision audit for tipping points and causal discovery">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        "    .title { font-size: 16px; font-weight: 700; fill: #0f172a; }",
        "    .sub { font-size: 11px; fill: #475569; }",
        "    .ptitle { font-size: 13px; font-weight: 700; fill: #0f172a; }",
        "    .lbl { font-size: 10.5px; fill: #1e293b; }",
        "    .val { font-size: 10px; font-weight: 600; fill: #0f172a; }",
        "    .axis { stroke: #94a3b8; stroke-width: 1; }",
        "    .grid { stroke: #e2e8f0; stroke-width: 1; stroke-dasharray: 3 3; }",
        "  </style>",
        f'  <rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        '  <text x="24" y="30" class="title">'
        "Precision and Integrator Failure Modes in Tipping Points and Causal Discovery</text>",
        '  <text x="24" y="48" class="sub">'
        "Deterministic CPU + Blackwell sm_120 measurements: Ritchie 3-bus R-tipping, "
        "Kelvin CSD AUROC, and ULP-asymmetry causal reversal</text>",
    ]

    # Panel A: Power-grid r_crit shift (x=24..372)
    px0, py0, pw, ph = 24, 68, 344, 316
    lines.append(
        f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{px0 + 12}" y="{py0 + 22}" class="ptitle">'
        "A. Ritchie 3-Bus R-Tipping Critical Rate</text>"
    )
    pg_rows = summary["power_grid"]
    ref_rc = float(pg_rows[0]["r_crit"])
    bar_x0 = px0 + 148
    bar_w = 152.0
    max_rc = max(
        (float(r["r_crit"]) for r in pg_rows if math.isfinite(float(r["r_crit"]))),
        default=80.0,
    )
    max_rc = max(max_rc, 80.0)
    ref_x = bar_x0 + (ref_rc / max_rc) * bar_w
    lines.append(
        f'  <line x1="{ref_x:.1f}" y1="{py0 + 36}" x2="{ref_x:.1f}" y2="{py0 + 286}" '
        f'stroke="#0f766e" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    for i, row in enumerate(pg_rows):
        y = py0 + 44 + i * 30
        rc = float(row["r_crit"])
        fs = int(row["false_safe"])
        fc = int(row["false_collapse"])
        short_name = str(row["name"]).replace(" (ref, dt=5e-4)", " ref").replace(" (dt=", " ")
        short_name = short_name.rstrip(")")
        lines.append(f'  <text x="{px0 + 10}" y="{y + 13}" class="lbl">{_esc(short_name)}</text>')
        if math.isfinite(rc):
            bw = max(2.0, (rc / max_rc) * bar_w)
            fill = "#0d9488" if (fs == 0 and fc == 0) else ("#dc2626" if fs > 0 else "#d97706")
            lines.append(
                f'  <rect x="{bar_x0}" y="{y + 1}" width="{bw:.1f}" height="16" '
                f'fill="{fill}" rx="3"/>'
            )
            tag = f"{rc:.0f}" + (f" ({fs} FS)" if fs > 0 else (f" ({fc} FC)" if fc > 0 else ""))
            lines.append(
                f'  <text x="{bar_x0 + bw + 5:.1f}" y="{y + 13}" class="val">{_esc(tag)}</text>'
            )
        else:
            lines.append(
                f'  <text x="{bar_x0 + 4}" y="{y + 13}" class="val" fill="#dc2626">'
                "no tip (100% FS)</text>"
            )
    lines.append(
        f'  <text x="{px0 + 12}" y="{py0 + 303}" class="sub">'
        f"Dashed line: exact RK4 fp64 r_crit = {ref_rc:.0f} (FS = false safe)</text>"
    )

    # Panel B: Critical Slowing Down AUROC (x=392..740)
    bx0 = 392
    lines.append(
        f'  <rect x="{bx0}" y="{py0}" width="{pw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{bx0 + 12}" y="{py0 + 22}" class="ptitle">'
        "B. Kelvin CSD Early-Warning AUROC (288.15 K)</text>"
    )
    ews_rows = summary["ews_csd"]
    bx_start = bx0 + 124
    bw_max = 175.0
    chance_x = bx_start + 0.5 * bw_max
    lines.append(
        f'  <line x1="{chance_x:.1f}" y1="{py0 + 40}" x2="{chance_x:.1f}" y2="{py0 + 278}" '
        f'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4 3"/>'
    )
    for i, row in enumerate(ews_rows):
        y = py0 + 50 + i * 45
        mode = str(row["mode"])
        auc_a = float(row["auroc_ar1"])
        auc_v = float(row["auroc_var"])
        lines.append(f'  <text x="{bx0 + 10}" y="{y + 14}" class="lbl">{_esc(mode)}</text>')
        w_a = max(2.0, auc_a * bw_max)
        w_v = max(2.0, auc_v * bw_max)
        lines.append(
            f'  <rect x="{bx_start}" y="{y + 1}" width="{w_a:.1f}" height="12" '
            f'fill="#2563eb" rx="2"/>'
        )
        lines.append(
            f'  <text x="{bx_start + w_a + 4:.1f}" y="{y + 11}" class="val">'
            f"AR1 {auc_a:.2f}</text>"
        )
        lines.append(
            f'  <rect x="{bx_start}" y="{y + 16}" width="{w_v:.1f}" height="12" '
            f'fill="#0d9488" rx="2"/>'
        )
        lines.append(
            f'  <text x="{bx_start + w_v + 4:.1f}" y="{y + 26}" class="val">'
            f"Var {auc_v:.2f}</text>"
        )
    lines.append(
        f'  <text x="{bx0 + 12}" y="{py0 + 303}" class="sub">'
        "Dashed line: 0.50 random chance; perturbation fp32 matches fp64</text>"
    )

    # Panel C: ULP-Asymmetry Causal Reversal Curve (x=760..1116)
    cx0, cw = 760, 356
    lines.append(
        f'  <rect x="{cx0}" y="{py0}" width="{cw}" height="{ph}" '
        f'fill="#f8fafc" stroke="#e2e8f0" rx="6"/>'
    )
    lines.append(
        f'  <text x="{cx0 + 12}" y="{py0 + 22}" class="ptitle">'
        "C. False Reverse Granger F(Y -&gt; X) vs ulp(X0)/sigma</text>"
    )
    sweep = summary["causal_reversal_sweep"]
    plot_l, plot_r = cx0 + 54, cx0 + cw - 20
    plot_t, plot_b = py0 + 42, py0 + 264
    lines.append(
        f'  <line x1="{plot_l}" y1="{plot_b}" x2="{plot_r}" y2="{plot_b}" class="axis"/>'
    )
    lines.append(
        f'  <line x1="{plot_l}" y1="{plot_t}" x2="{plot_l}" y2="{plot_b}" class="axis"/>'
    )
    max_r = max(float(s["ulp_over_sigma"]) for s in sweep)
    max_f = max(float(s["granger_f_yx"]) for s in sweep)
    y_cap = max(max_f * 1.1, 20.0)

    def _xy(ratio: float, fval: float) -> tuple[float, float]:
        xx = plot_l + (ratio / max_r) * (plot_r - plot_l)
        yy = plot_b - (min(fval, y_cap) / y_cap) * (plot_b - plot_t)
        return xx, yy

    # p < 1e-6 threshold line at F = 10
    _, y_thr = _xy(0.0, 10.0)
    lines.append(
        f'  <line x1="{plot_l}" y1="{y_thr:.1f}" x2="{plot_r}" y2="{y_thr:.1f}" '
        f'stroke="#dc2626" stroke-width="1" stroke-dasharray="4 3"/>'
    )
    lines.append(
        f'  <text x="{plot_l + 4}" y="{y_thr - 4:.1f}" class="sub" fill="#dc2626">'
        "F=10 (p&lt;1e-6 false edge)</text>"
    )
    pts: list[str] = []
    for s in sweep:
        xx, yy = _xy(float(s["ulp_over_sigma"]), float(s["granger_f_yx"]))
        pts.append(f"{xx:.1f},{yy:.1f}")
    lines.append(
        f'  <polyline fill="none" stroke="#b91c1c" stroke-width="2.4" points="{" ".join(pts)}"/>'
    )
    for idx_pt, s in enumerate(sweep):
        xx, yy = _xy(float(s["ulp_over_sigma"]), float(s["granger_f_yx"]))
        lines.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.6" fill="#991b1b"/>')
        if idx_pt in (0, len(sweep) - 1):
            lines.append(
                f'  <text x="{xx - 16:.1f}" y="{yy - 8:.1f}" class="val">'
                f"{float(s['granger_f_yx']):.1f}</text>"
            )
    lines.append(
        f'  <text x="{plot_l}" y="{plot_b + 16}" class="sub">0.0</text>'
    )
    lines.append(
        f'  <text x="{plot_r - 22}" y="{plot_b + 16}" class="sub">{max_r:.1f}</text>'
    )
    lines.append(
        f'  <text x="{cx0 + 12}" y="{py0 + 303}" class="sub">'
        "True coupling is strictly X -&gt; Y (c_{Y-&gt;X} = 0); anomaly dX stays clean</text>"
    )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"
