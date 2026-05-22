"""Plot generators and markdown report writer.

Plots:
  * piper_diagram          - Standard Piper trilinear plot for one or many wells
  * stiff_diagram          - Stiff pattern (signed bar plot) for one well
  * si_bar_chart           - Saturation indices bar chart
  * breakthrough_plot      - Concentration breakthrough curves at the column outlet

All functions return a matplotlib Figure for Streamlit/notebook embedding.
write_markdown_report assembles the agent's narrative + a metrics appendix.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from geochem_agent.data.bro_ingest import GroundwaterRecord


# ---------------------------------------------------------------------------
# Helpers: convert mg/L to meq/L for the diamond / triangle plots
# ---------------------------------------------------------------------------

_EQ_WEIGHTS = {
    "Ca": 20.04, "Mg": 12.15, "Na": 22.99, "K": 39.10,
    "HCO3": 61.02, "SO4": 48.03, "Cl": 35.45,
}


def _meq_fractions(record: GroundwaterRecord) -> dict[str, float]:
    cat = {
        "Ca": record.Ca_mg_L / _EQ_WEIGHTS["Ca"],
        "Mg": record.Mg_mg_L / _EQ_WEIGHTS["Mg"],
        "NaK": record.Na_mg_L / _EQ_WEIGHTS["Na"] + record.K_mg_L / _EQ_WEIGHTS["K"],
    }
    an = {
        "HCO3": record.HCO3_mg_L / _EQ_WEIGHTS["HCO3"],
        "SO4": record.SO4_mg_L / _EQ_WEIGHTS["SO4"],
        "Cl": record.Cl_mg_L / _EQ_WEIGHTS["Cl"],
    }
    cat_sum = sum(cat.values()) or 1.0
    an_sum = sum(an.values()) or 1.0
    return {
        "Ca%": 100 * cat["Ca"] / cat_sum,
        "Mg%": 100 * cat["Mg"] / cat_sum,
        "NaK%": 100 * cat["NaK"] / cat_sum,
        "HCO3%": 100 * an["HCO3"] / an_sum,
        "SO4%": 100 * an["SO4"] / an_sum,
        "Cl%": 100 * an["Cl"] / an_sum,
    }


# ---------------------------------------------------------------------------
# Piper diagram
# ---------------------------------------------------------------------------

def piper_diagram(
    records: Sequence[GroundwaterRecord],
    target: GroundwaterRecord | None = None,
) -> matplotlib.figure.Figure:
    """Render a Piper diagram (two triangles + central diamond)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.set_aspect("equal")
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 100)
    ax.set_axis_off()

    # Triangle vertices (cation triangle on left, anion on right)
    cat_origin = np.array([0.0, 0.0])
    an_origin = np.array([60.0, 0.0])
    diamond_origin = np.array([30.0, 40.0])

    def _draw_triangle(origin, label_left, label_right, label_top):
        v = np.array(
            [
                origin,
                origin + np.array([40.0, 0.0]),
                origin + np.array([20.0, 34.64]),
            ]
        )
        ax.add_patch(plt.Polygon(v, fill=False, edgecolor="black"))
        ax.text(v[0, 0] - 2, v[0, 1] - 4, label_left, fontsize=9, ha="right")
        ax.text(v[1, 0] + 2, v[1, 1] - 4, label_right, fontsize=9, ha="left")
        ax.text(v[2, 0], v[2, 1] + 2, label_top, fontsize=9, ha="center")

    _draw_triangle(cat_origin, "Ca", "Na+K", "Mg")
    _draw_triangle(an_origin, "Cl", "HCO3", "SO4")

    # Diamond
    diamond_pts = np.array(
        [
            diamond_origin + np.array([0.0, 0.0]),
            diamond_origin + np.array([20.0, 34.64]),
            diamond_origin + np.array([40.0, 0.0]),
            diamond_origin + np.array([20.0, -34.64]),
        ]
    )
    ax.add_patch(plt.Polygon(diamond_pts, fill=False, edgecolor="black"))

    def _project_cation(ca, mg, nak):
        # ca + nak along the bottom (x), mg up
        x = (nak + 0.5 * mg) * 0.40
        y = mg * 0.40 * np.sqrt(3) / 2.0 * 2  # 34.64 / (50)*100 simplification
        # Recompute properly: triangle width 40, height 34.64
        x = cat_origin[0] + (nak + 0.5 * mg) * 0.40
        y = cat_origin[1] + mg * (34.64 / 100.0)
        return x, y

    def _project_anion(cl, hco3, so4):
        x = an_origin[0] + (cl + 0.5 * so4) * 0.40
        y = an_origin[1] + so4 * (34.64 / 100.0)
        return x, y

    def _project_diamond(ca_mg_pct, so4_cl_pct):
        # Project to the diamond using standard Piper construction
        # Approximate: midpoint between cation-corner projection and anion-corner projection
        x = diamond_origin[0] + (so4_cl_pct + ca_mg_pct - 100.0) * 0.20 + 20.0
        y = diamond_origin[1] + (ca_mg_pct + so4_cl_pct - 100.0) * (34.64 / 100.0)
        return x, y

    def _plot_record(rec, color, marker, size, label=None):
        f = _meq_fractions(rec)
        xc, yc = _project_cation(f["Ca%"], f["Mg%"], f["NaK%"])
        xa, ya = _project_anion(f["Cl%"], f["HCO3%"], f["SO4%"])
        # For the diamond we use Ca+Mg vs SO4+Cl
        x_d, y_d = _project_diamond(f["Ca%"] + f["Mg%"], f["SO4%"] + f["Cl%"])
        ax.scatter(xc, yc, color=color, marker=marker, s=size, label=label, alpha=0.8,
                   edgecolor="black", linewidth=0.5)
        ax.scatter(xa, ya, color=color, marker=marker, s=size, alpha=0.8,
                   edgecolor="black", linewidth=0.5)
        ax.scatter(x_d, y_d, color=color, marker=marker, s=size, alpha=0.8,
                   edgecolor="black", linewidth=0.5)

    for r in records:
        _plot_record(r, color="steelblue", marker="o", size=18)

    if target is not None:
        _plot_record(target, color="red", marker="*", size=200, label=f"Target: {target.name}")

    ax.set_title(f"Piper diagram ({len(records)} wells)")
    if target is not None:
        ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Stiff diagram (signed bar pattern)
# ---------------------------------------------------------------------------

def stiff_diagram(record: GroundwaterRecord) -> matplotlib.figure.Figure:
    """Render a Stiff diagram: cations (left, negative) vs anions (right)."""
    f = _meq_fractions(record)

    # Use absolute meq/L for the magnitude
    cat_meq = {
        "Na+K": record.Na_mg_L / _EQ_WEIGHTS["Na"] + record.K_mg_L / _EQ_WEIGHTS["K"],
        "Ca": record.Ca_mg_L / _EQ_WEIGHTS["Ca"],
        "Mg": record.Mg_mg_L / _EQ_WEIGHTS["Mg"],
    }
    an_meq = {
        "Cl": record.Cl_mg_L / _EQ_WEIGHTS["Cl"],
        "HCO3": record.HCO3_mg_L / _EQ_WEIGHTS["HCO3"],
        "SO4": record.SO4_mg_L / _EQ_WEIGHTS["SO4"],
    }

    fig, ax = plt.subplots(figsize=(6, 4.5))
    y = np.arange(3)
    cat_vals = -np.array([cat_meq["Na+K"], cat_meq["Ca"], cat_meq["Mg"]])
    an_vals = np.array([an_meq["Cl"], an_meq["HCO3"], an_meq["SO4"]])

    ax.barh(y, cat_vals, color="steelblue", alpha=0.85, edgecolor="black")
    ax.barh(y, an_vals, color="indianred", alpha=0.85, edgecolor="black")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} | {a}" for c, a in zip(cat_meq.keys(), an_meq.keys())])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("meq/L  (cations ← | → anions)")
    ax.set_title(f"Stiff diagram — {record.name} ({record.well_id})")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# SI bar chart
# ---------------------------------------------------------------------------

def si_bar_chart(
    saturation_indices: dict[str, float], top_n: int = 10
) -> matplotlib.figure.Figure:
    """Bar chart of saturation indices, sorted by |SI| descending, top N shown."""
    items = sorted(saturation_indices.items(), key=lambda kv: -abs(kv[1]))[:top_n]
    names = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["seagreen" if v > 0 else "indianred" for v in values]

    fig, ax = plt.subplots(figsize=(7, 0.45 * len(items) + 1.2))
    y = np.arange(len(items))
    ax.barh(y, values, color=colors, edgecolor="black", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Saturation Index (log₁₀ IAP/K)")
    ax.set_title("Mineral saturation indices (top by |SI|)")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Breakthrough plot
# ---------------------------------------------------------------------------

def breakthrough_plot(
    times_s: np.ndarray,
    concentrations: dict[str, np.ndarray],
    title: str = "Outlet breakthrough curves",
) -> matplotlib.figure.Figure:
    """Plot concentration vs time at a column outlet for one or more species."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for sp, c in concentrations.items():
        ax.plot(times_s / 3600.0, c, label=sp, linewidth=1.6)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Concentration (mol/L)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Markdown report writer
# ---------------------------------------------------------------------------

@dataclass
class ReportContext:
    record: GroundwaterRecord
    facies_label: str
    agent_markdown: str
    analogue_names: Sequence[str] = ()
    surrogate_metrics: dict | None = None
    benchmark_metrics: dict | None = None


def write_markdown_report(ctx: ReportContext, out_path: str | Path) -> Path:
    """Write a full markdown report to out_path and return the path."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append(f"# GeochemAgent report — {ctx.record.name}")
    lines.append("")
    lines.append(f"- **Well ID:** {ctx.record.well_id}")
    lines.append(f"- **Sample date:** {ctx.record.sample_date}")
    lines.append(
        f"- **Coordinates:** ({ctx.record.latitude:.4f}, {ctx.record.longitude:.4f})"
    )
    lines.append(f"- **Depth:** {ctx.record.depth_m:.1f} m")
    lines.append(f"- **Facies cluster:** {ctx.facies_label}")
    if ctx.analogue_names:
        lines.append(f"- **Nearest analogues:** {', '.join(ctx.analogue_names)}")
    lines.append("")

    lines.append("## Agent narrative")
    lines.append("")
    lines.append(ctx.agent_markdown.strip() or "_(none)_")
    lines.append("")

    if ctx.surrogate_metrics:
        lines.append("## Surrogate accuracy")
        lines.append("")
        for k, v in ctx.surrogate_metrics.items():
            lines.append(f"- **{k}:** {v}")
        lines.append("")

    if ctx.benchmark_metrics:
        lines.append("## Transport benchmark")
        lines.append("")
        for k, v in ctx.benchmark_metrics.items():
            lines.append(f"- **{k}:** {v}")
        lines.append("")

    p.write_text("\n".join(lines), encoding="utf-8")
    return p
