"""Generate all 10 publication-grade vector PDF figures for the EMWM NeurIPS 2025 paper.

Reads exclusively from committed read-only project artifacts under reports/v2/,
configs/, and data/. Outputs pure vector PDFs into paper/figures/.

Figures produced:
  Main body (Figs 2-5; Fig 1 is TikZ directly in paper.tex):
    - fig2_trajectories.pdf             (2x4 WTI & ULSD crack trajectories across 4 events)
    - fig3_mechanistic_flows.pdf        (2x2: COT corr, cum flows, Say-Do vs JODI, ensembling)
    - fig4_audit_scaling_ablations.pdf  (3-panel: anti-memorization, 7B->32B scaling, ablations)
    - fig5_uncertainty_ucb.pdf          (3-panel: WTI epistemic calib, 40-grid, recall curves)
  Appendices (Figs A1-A6):
    - figA1_layer1_seasonality_convexity.pdf  (52w seasonal norms, Working convexity & VaR caps)
    - figA2_symmetry_regimes.pdf              (3-panel: temporal regimes, unwinds, error distribution)
    - figA3_per_event_heatmap.pdf             (18-event x 6-variant WTI & Crack RMSE matrix)
    - figA4_crack_epistemic_and_trajectories.pdf (crack epistemic calib + 4 more events)
    - figA5_sanity_and_var_isolation.pdf      (monotonicity/symmetry, storage ratio, 32B 2x2 VaR)
    - figA6_ucb_step_trajectory.pdf           (peak tail impact curve & 16-step UCB sequence)

Usage:
    uv run python paper/generate_paper_figures.py
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "v2"
CFG = ROOT / "configs"
DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "figures"

# Consistent colorblind-safe NeurIPS palette
C_EMWM = "#1D4ED8"      # Deep Royal Blue
C_EMWM_LIGHT = "#93C5FD"
C_EMWM_MID = "#3B82F6"
C_ACTUAL = "#111827"    # Charcoal Black
C_ARX = "#0F766E"       # Deep Teal
C_ARX_FROZ = "#14B8A6"  # Lighter Teal
C_DIRECT = "#D97706"    # Burnt Orange
C_CHRONOS = "#7C3AED"   # Purple
C_RSSM = "#BE185D"      # Crimson/Rose
C_GRAY = "#64748B"      # Slate Gray
C_LGRAY = "#CBD5E1"
C_GREEN = "#059669"     # Emerald (realized JODI / positive)
C_RED = "#DC2626"       # Red (cut / downside risk)

SHORT_EVENT_LABELS: dict[str, str] = {
    "2018_05_us_iran_jcpoa_withdrawal": "May'18 Iran JCPOA (-1.0)",
    "2019_09_abqaiq_khurais_attack": "Sep'19 Abqaiq (-2.0)",
    "2020_03_opec_price_war": "Mar'20 Price War (+2.5)",
    "2021_07_opec_400kbd_unwind": "Jul'21 OPEC Unwind (+0.4)",
    "2021_11_us_spr_50mbbl_release": "Nov'21 US SPR (+0.5)",
    "2022_03_us_spr_release": "Mar'22 US SPR (+1.0)",
    "2022_10_opec_2mbd_cut": "Oct'22 OPEC Cut (-1.1)",
    "2023_02_eu_ru_diesel_ban": "Feb'23 EU Diesel Ban (-1.1)",
    "2023_06_saudi_1mbd_voluntary_cut": "Jun'23 Saudi Cut (-1.0)",
    "2023_09_ru_diesel_ban": "Sep'23 RU Diesel Ban (-0.9)",
    "2025_01_us_ru_shadow_sanctions": "Jan'25 Shadow Sanct. (-0.8)",
    "2025_04_opec_accelerated_unwind": "Apr'25 OPEC Unwind (+0.4)",
    "2025_06_israel_iran_hormuz_risk": "Jun'25 Hormuz Risk (-1.0)",
    "2025_08_opec_547kbd_final_unwind": "Aug'25 OPEC Final (+0.6)",
    "2025_10_us_rosneft_lukoil_sanctions": "Oct'25 Rosneft/Lukoil (-1.2)",
    "2026_03_opec_resume_unwind": "Mar'26 OPEC Resume (+0.2)",
    "2026_06_eu_shadow_fleet_package": "Jun'26 EU Shadow Pkg (-0.7)",
    "2026_09_us_sanctioning_ru_iran_act": "Sep'26 RU/Iran Act (-1.5)",
}


def setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "grid.color": "#CBD5E1",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.55,
        "savefig.dpi": 300,
    })


def _mean_path(results_list: list[dict[str, Any]], key: str) -> np.ndarray:
    arr = np.array([[s[key] for s in r["weekly_states"]] for r in results_list], dtype=float)
    return arr.mean(axis=0)


def _mean_direct_ensemble(direct_ev: dict[str, list[dict[str, Any]]], key: str) -> np.ndarray:
    per_model = [_mean_path(rs, key) for rs in direct_ev.values()]
    return np.mean(per_model, axis=0)


def _mean_emwm_cot_flow(emwm_ev: dict[str, list[dict[str, Any]]], group: str) -> np.ndarray:
    """Mean cumulative net COT flow (in thousands of contracts) relative to t=0."""
    per_model = []
    for rs in emwm_ev.values():
        arr = np.array(
            [[(s["cot_net_by_group"][group] - r["weekly_states"][0]["cot_net_by_group"][group]) / 1000.0
              for s in r["weekly_states"]]
             for r in rs],
            dtype=float,
        )
        per_model.append(arr.mean(axis=0))
    return np.mean(per_model, axis=0)


def _actual_cot_flow(actual_states: list[dict[str, Any]], group: str) -> np.ndarray:
    base = actual_states[0]["cot_net_by_group"][group]
    return np.array([(s["cot_net_by_group"][group] - base) / 1000.0 for s in actual_states], dtype=float)


def _rhu(val: float, decimals: int = 2) -> float:
    """Round half-up (avoids Python banker's rounding e.g. +0.245 -> +0.24)."""
    q = Decimal("1") if decimals == 0 else Decimal(f"1e-{decimals}")
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _rmse(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred[1:] - actual[1:]) ** 2)))


# =============================================================================
# Figure 2: Main-body 2x4 Trajectories (WTI & ULSD Crack)
# =============================================================================
def plot_fig2_trajectories(rollouts: dict[str, Any], summary: dict[str, Any]) -> None:
    events = [
        ("2023_09_ru_diesel_ban", "Sep '23 RU Diesel Ban\nPre-2025 Cut (−0.90 mb/d)"),
        ("2025_04_opec_accelerated_unwind", "Apr '25 OPEC Unwind\nPost-Cutoff (+0.41 mb/d)"),
        ("2025_08_opec_547kbd_final_unwind", "Aug '25 OPEC Final Unwind\nPost-Cutoff (+0.55 mb/d)"),
        ("2026_09_us_sanctioning_ru_iran_act", "Sep '26 RU/Iran Act\nRegime Break (−1.50 mb/d)"),
    ]
    _plot_trajectory_grid(
        rollouts, summary, events,
        out_path=OUT / "fig2_trajectories.pdf",
        figsize=(7.2, 3.25),
    )


def _plot_trajectory_grid(
    rollouts: dict[str, Any],
    summary: dict[str, Any],
    events: list[tuple[str, str]],
    out_path: Path,
    figsize: tuple[float, float],
) -> None:
    weeks = np.arange(9)
    fig, axes = plt.subplots(2, len(events), figsize=figsize, sharex=True)
    for col, (eid, title) in enumerate(events):
        act_wti = np.array([s["wti_price"] for s in rollouts["actual_by_event"][eid]])
        act_crk = np.array([s["crack_spread"] for s in rollouts["actual_by_event"][eid]])
        dec = summary["decompositions"][eid]
        emwm_wti = np.array(dec["weekly_wti_mean"])
        emwm_wti_tot = np.sqrt(np.array(dec["weekly_wti_stat_std"])**2 + np.array(dec["weekly_wti_epistemic_std"])**2)
        emwm_wti_epi = np.array(dec["weekly_wti_epistemic_std"])
        emwm_crk = np.array(dec["weekly_crack_mean"])
        emwm_crk_tot = np.sqrt(np.array(dec["weekly_crack_stat_std"])**2 + np.array(dec["weekly_crack_epistemic_std"])**2)

        arx_wti = np.array([s["wti_price"] for s in rollouts["arx_results"][eid]["weekly_states"]])
        arx_crk = np.array([s["crack_spread"] for s in rollouts["arx_results"][eid]["weekly_states"]])
        dir_wti = _mean_direct_ensemble(rollouts["direct_named"][eid], "wti_price")
        dir_crk = _mean_direct_ensemble(rollouts["direct_named"][eid], "crack_spread")
        chr_wti = np.array([s["wti_price"] for s in rollouts["chronos_results"][eid]["weekly_states"]])
        chr_crk = np.array([s["crack_spread"] for s in rollouts["chronos_results"][eid]["weekly_states"]])
        rss_wti = np.array([s["wti_price"] for s in rollouts["rssm_results"][eid]["weekly_states"]])
        rss_crk = np.array([s["crack_spread"] for s in rollouts["rssm_results"][eid]["weekly_states"]])

        ax_w = axes[0, col]
        ax_w.fill_between(weeks, emwm_wti - emwm_wti_tot, emwm_wti + emwm_wti_tot, color=C_EMWM_LIGHT, alpha=0.45, linewidth=0, label="EMWM ±1σ Total")
        ax_w.fill_between(weeks, emwm_wti - emwm_wti_epi, emwm_wti + emwm_wti_epi, color=C_EMWM_MID, alpha=0.22, linewidth=0)
        ax_w.plot(weeks, act_wti, color=C_ACTUAL, lw=1.75, marker="o", markersize=2.6, zorder=6, label="Actual")
        ax_w.plot(weeks, emwm_wti, color=C_EMWM, lw=1.65, marker="s", markersize=2.3, zorder=5, label="EMWM (Ours)")
        ax_w.plot(weeks, arx_wti, color=C_ARX, lw=1.05, ls=":", zorder=4, label="ARX/GARCH")
        ax_w.plot(weeks, dir_wti, color=C_DIRECT, lw=1.05, ls="--", zorder=4, label="Direct LLM")
        ax_w.plot(weeks, chr_wti, color=C_CHRONOS, lw=1.0, ls="-.", zorder=3, label="Chronos-Bolt")
        ax_w.plot(weeks, rss_wti, color=C_RSSM, lw=0.95, ls=(0, (3, 1, 1, 1)), zorder=2, label="ESN-MLP")
        ax_w.set_title(title, fontsize=7.6, pad=4)
        ax_w.grid(True)
        wti_rmse = _rmse(emwm_wti, act_wti)
        ax_w.text(0.03, 0.05, f"EMWM: ${wti_rmse:.2f}", transform=ax_w.transAxes,
                  fontsize=6.5, fontweight="bold", color=C_EMWM,
                  bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_EMWM_LIGHT, alpha=0.9, lw=0.6))
        if col == 0:
            ax_w.set_ylabel("WTI Spot ($/bbl)", fontsize=8.0)
        ymin, ymax = ax_w.get_ylim()
        ax_w.set_ylim(ymin - 0.10 * (ymax - ymin), ymax)

        ax_c = axes[1, col]
        ax_c.fill_between(weeks, emwm_crk - emwm_crk_tot, emwm_crk + emwm_crk_tot, color=C_EMWM_LIGHT, alpha=0.45, linewidth=0)
        ax_c.plot(weeks, act_crk, color=C_ACTUAL, lw=1.75, marker="o", markersize=2.6, zorder=6)
        ax_c.plot(weeks, emwm_crk, color=C_EMWM, lw=1.65, marker="s", markersize=2.3, zorder=5)
        ax_c.plot(weeks, arx_crk, color=C_ARX, lw=1.05, ls=":", zorder=4)
        ax_c.plot(weeks, dir_crk, color=C_DIRECT, lw=1.05, ls="--", zorder=4)
        ax_c.plot(weeks, chr_crk, color=C_CHRONOS, lw=1.0, ls="-.", zorder=3)
        ax_c.plot(weeks, rss_crk, color=C_RSSM, lw=0.95, ls=(0, (3, 1, 1, 1)), zorder=2)
        ax_c.grid(True)
        crk_rmse = _rmse(emwm_crk, act_crk)
        ax_c.text(0.03, 0.05, f"EMWM: ${crk_rmse:.2f}", transform=ax_c.transAxes,
                  fontsize=6.5, fontweight="bold", color=C_EMWM,
                  bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_EMWM_LIGHT, alpha=0.9, lw=0.6))
        ax_c.set_xticks([0, 2, 4, 6, 8])
        ax_c.set_xlabel("Weeks Since Event ($t$)", fontsize=7.6)
        if col == 0:
            ax_c.set_ylabel("ULSD Crack ($/bbl)", fontsize=8.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.015),
        ncol=7, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0",
        columnspacing=0.9, handletextpad=0.4, handlelength=1.8, fontsize=6.7,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), w_pad=0.8, h_pad=0.7)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Appendix Figure A2: Temporal Regimes, Supply Unwinds, & Error Distribution (3-panel)
# =============================================================================
def plot_figA2_symmetry_regimes(summary: dict[str, Any], events_meta: list[dict[str, Any]]) -> None:
    mbv = summary["metrics_by_variant"]
    pre_ids = [e["event_id"] for e in events_meta if e["split"] == "dev_pre2025"]
    y25_ids = [e["event_id"] for e in events_meta if e["event_id"].startswith("2025_")]
    y26_ids = [e["event_id"] for e in events_meta if e["event_id"].startswith("2026_")]
    unw_ids = [e["event_id"] for e in events_meta if e["initial_supply_shock_mbd"] > 0]
    all_ids = [e["event_id"] for e in events_meta]

    families = [
        ("emwm_ensemble", "EMWM\n(Ours)", C_EMWM),
        ("direct_ensemble", "Direct\nLLM", C_DIRECT),
        ("arx_garch", "ARX/\nGARCH", C_ARX),
        ("chronos", "Chronos-\nBolt", C_CHRONOS),
        ("rssm", "ESN-\nMLP", C_RSSM),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.22, 1.08, 1.05]})

    # Panel A: Temporal Regime Breakdown (Pre-2025, 2025 Post-Cutoff, 2026 Macro Shift)
    ax = axes[0]
    regimes = [("Pre-2025\n(N=10)", pre_ids), ("2025 Post\n(N=5)", y25_ids), ("2026 Shift\n(N=3)", y26_ids)]
    x = np.arange(len(regimes))
    bw = 0.155
    for i, (var, lbl, col) in enumerate(families):
        vals = [np.mean([mbv[var][eid]["wti_rmse_usd"] for eid in ids]) for _, ids in regimes]
        bars = ax.bar(x + (i - 2) * bw, vals, width=bw * 0.92, color=col, edgecolor="white", lw=0.4,
                      label=lbl.replace("\n", " "))
        for j, b in enumerate(bars):
            if (j == 1 and i == 0) or (j == 0 and i == 0):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{vals[j]:.1f}",
                        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_EMWM)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=7.2)
    ax.set_ylabel("Mean WTI RMSE ($/bbl)", fontsize=7.9)
    ax.set_title("A. WTI RMSE by Temporal Regime", fontsize=8.4, pad=5)
    ax.set_ylim(0, 27.5)
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=5.9, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2,
              columnspacing=0.6, handlelength=1.0, handletextpad=0.35)

    # Panel B: Supply Unwinds / Expansions (N=7) — Mean RMSE + 8w Dir badge
    ax = axes[1]
    xu = np.arange(len(families))
    unw_means = [np.mean([mbv[v][e]["wti_rmse_usd"] for e in unw_ids]) for v, _, _ in families]
    unw_dirs = [np.mean([1.0 if mbv[v][e]["wti_cum_dir_match"] else 0.0 for e in unw_ids]) * 100.0 for v, _, _ in families]
    cols = [c for _, _, c in families]
    bars = ax.bar(xu, unw_means, width=0.64, color=cols, edgecolor="white", lw=0.5, alpha=0.92)
    for idx, (b, val, dacc) in enumerate(zip(bars, unw_means, unw_dirs)):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"${val:.2f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold" if idx == 0 else "normal",
                color=C_EMWM if idx == 0 else "#1E293B")
        ax.text(b.get_x() + b.get_width() / 2, val * 0.48, f"{dacc:.0f}%\n8w dir",
                ha="center", va="center", fontsize=5.5, color="white", fontweight="bold")
    ax.set_xticks(xu)
    ax.set_xticklabels([f[1] for f in families], fontsize=6.5)
    ax.set_ylabel("Unwind WTI RMSE ($/bbl)", fontsize=7.9)
    ax.set_title(r"B. Supply Unwinds ($\Delta S_0 > 0$, $N=7$)", fontsize=8.4, pad=5)
    ax.set_ylim(0, 17.5)
    ax.grid(axis="y")

    # Panel C: Per-Event WTI Error Distribution (Boxplot + Median Highlight)
    ax = axes[2]
    data = [[mbv[v][e]["wti_rmse_usd"] for e in all_ids] for v, _, _ in families]
    bp = ax.boxplot(
        data, positions=xu, widths=0.56, patch_artist=True, showfliers=False,
        medianprops=dict(color="white", linewidth=1.4),
        whiskerprops=dict(color="#64748B", linewidth=0.8),
        capprops=dict(color="#64748B", linewidth=0.8),
        boxprops=dict(linewidth=0.6, edgecolor="#334155"),
    )
    rng = np.random.default_rng(7)
    for idx, (patch, vals, col) in enumerate(zip(bp["boxes"], data, cols)):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, s=7, color=col, alpha=0.55, edgecolors="none", zorder=3)
        med_val = float(np.median(vals))
        ax.text(idx, med_val + 14.5 if idx == 9 else -2.15, f"{med_val:.2f}",
                ha="center", va="top", fontsize=5.8, fontweight="bold" if idx == 0 else "normal",
                color=C_EMWM if idx == 0 else "#475569")
    ax.set_xticks(xu)
    ax.set_xticklabels([f[1] for f in families], fontsize=6.5)
    ax.set_ylabel("Event WTI RMSE ($/bbl)", fontsize=7.9)
    ax.set_title("C. Error Spread (N=18; Med. Below)", fontsize=8.4, pad=5)
    ax.set_ylim(-3.8, 35.5)
    ax.axhline(0, color="#94A3B8", lw=0.5, ls="--")
    ax.grid(axis="y")

    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "figA2_symmetry_regimes.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 3: Mechanistic Validation (2x2: COT Corr, Cum Flows, Say-Do, Ensembling)
# =============================================================================
def plot_fig3_mechanistic_flows(rollouts: dict[str, Any], summary: dict[str, Any]) -> None:
    mbv = summary["metrics_by_variant"]
    all_ids = list(mbv["emwm_ensemble"].keys())

    fig = plt.figure(figsize=(7.2, 3.95))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.26, height_ratios=[1.0, 1.04])

    # Panel A: Mean Weekly CFTC COT Flow Pearson Correlation (18 Events)
    ax_a = fig.add_subplot(outer[0, 0])
    groups = [
        ("Producer /\nMerchant", "cot_flow_corr_producer"),
        ("Swap\nDealers", "cot_flow_corr_swap_dealer"),
        ("Managed\nMoney", "cot_flow_corr_managed_money"),
        ("Mean\nAll Groups", "cot_flow_corr_mean"),
    ]
    x = np.arange(len(groups))
    bw = 0.25
    models_a = [
        ("emwm_ensemble", "EMWM (Ours)", C_EMWM),
        ("arx_garch", "ARX/GARCH", C_ARX),
        ("rssm", "ESN-MLP", C_RSSM),
    ]
    for i, (var, lbl, col) in enumerate(models_a):
        vals = [float(np.mean([mbv[var][e][k] for e in all_ids if mbv[var][e][k] is not None])) for _, k in groups]
        bars = ax_a.bar(x + (i - 1) * bw, vals, width=bw * 0.92, color=col, edgecolor="white", lw=0.4, label=lbl)
        for b, v in zip(bars, vals):
            off = 0.018 if v >= 0 else -0.022
            va = "bottom" if v >= 0 else "top"
            ax_a.text(b.get_x() + b.get_width() / 2, v + off, f"{_rhu(v, 2):+.2f}",
                      ha="center", va=va, fontsize=5.6,
                      fontweight="bold" if (i == 0 and v > 0.1) else "normal",
                      color=col if i == 0 else "#334155")
    ax_a.axhline(0, color="#334155", lw=0.7)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([g[0] for g in groups], fontsize=6.9)
    ax_a.set_ylabel("Mean Weekly Pearson $r$", fontsize=7.9)
    ax_a.set_title("A. CFTC COT Flow Correlation (18 Events)", fontsize=8.4, pad=5)
    ax_a.set_ylim(-0.23, 0.41)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper center", ncol=3, fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E2E8F0",
                columnspacing=0.6, handlelength=1.1, handletextpad=0.35)

    # Panel B: Split Cum COT Flows (Sep'23 RU Diesel Ban | Apr'25 OPEC Unwind)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.22)
    b_events = [
        ("2023_09_ru_diesel_ban", "B1. Sep '23 RU Ban"),
        ("2025_04_opec_accelerated_unwind", "B2. Apr '25 Unwind"),
    ]
    weeks = np.arange(9)
    for j, (eid, title) in enumerate(b_events):
        ax_b = fig.add_subplot(gs_b[0, j])
        act_mm = _actual_cot_flow(rollouts["actual_by_event"][eid], "managed_money")
        sim_mm = _mean_emwm_cot_flow(rollouts["emwm_named"][eid], "managed_money")
        act_pr = _actual_cot_flow(rollouts["actual_by_event"][eid], "producer")
        sim_pr = _mean_emwm_cot_flow(rollouts["emwm_named"][eid], "producer")
        ax_b.plot(weeks, act_mm, color=C_EMWM, lw=1.05, ls="--", alpha=0.85, label="MM Actual")
        ax_b.plot(weeks, sim_mm, color=C_EMWM, lw=1.6, marker="s", ms=2.1, label="MM Sim.")
        ax_b.plot(weeks, act_pr, color="#B45309", lw=1.05, ls="--", alpha=0.85, label="Prod. Actual")
        ax_b.plot(weeks, sim_pr, color="#B45309", lw=1.6, marker="^", ms=2.3, label="Prod. Sim.")
        ax_b.axhline(0, color="#64748B", lw=0.6)
        ax_b.set_title(title, fontsize=7.6, pad=4)
        ax_b.set_xticks([0, 2, 4, 6, 8])
        ax_b.set_xlabel("Week ($t$)", fontsize=7.2)
        if j == 0:
            ax_b.set_ylabel("Cum. Net Flow (k ctr.)", fontsize=7.6)
        ax_b.grid(True)
        if j == 0:
            ax_b.legend(loc="lower left", fontsize=5.2, frameon=True, facecolor="white", edgecolor="#E2E8F0",
                        handlelength=1.4, borderpad=0.25)

    # Panel C: National Champion Aggregate Say vs. Do vs. Realized JODI/IEA/OPEC
    ax_c = fig.add_subplot(outer[1, 0])
    actors = summary["actor_say_do"]
    xa = np.arange(len(actors))
    bw_c = 0.25
    names_c = ["Saudi\nArabia", "Russia", "US Shale\n/ SPR", "China\nSOEs", "EU / IEA\nBloc", "India /\nRefiners"]
    say_v = [a["mean_say"] for a in actors]
    do_v = [a["mean_do"] for a in actors]
    real_v = [a["mean_realized"] for a in actors]
    redir_pct = [a["redirect_high_pct"] for a in actors]

    ax_c.bar(xa - bw_c, say_v, width=bw_c * 0.92, color="#94A3B8", edgecolor="white", lw=0.4, label="Implied \"Say\"")
    ax_c.bar(xa, do_v, width=bw_c * 0.92, color=C_EMWM, edgecolor="white", lw=0.4, label="Sim. \"Do\" (% spare)")
    ax_c.bar(xa + bw_c, real_v, width=bw_c * 0.92, color=C_GREEN, edgecolor="white", lw=0.4, label="Realized JODI/IEA")
    ax_c.axhline(0, color="#334155", lw=0.7)
    for idx, (a, rp) in enumerate(zip(actors, redir_pct)):
        y_top = max(say_v[idx], do_v[idx], real_v[idx], 0.0)
        ax_c.text(idx, y_top + 0.025, f"MAE\n{a['mean_realized_error']:.2f}",
                  ha="center", va="bottom", fontsize=5.3, color="#1E293B", linespacing=0.95)
        if rp >= 25.0:
            y_bot = min(say_v[idx], do_v[idx], real_v[idx], 0.0)
            ax_c.text(idx, y_bot - 0.022, f"{rp:.0f}% redir.",
                      ha="center", va="top", fontsize=5.2, fontweight="bold", color=C_RED)
    ax_c.set_xticks(xa)
    ax_c.set_xticklabels(names_c, fontsize=6.4)
    ax_c.set_ylabel("Fraction of Spare Capacity", fontsize=7.9)
    ax_c.set_title("C. Champion Say–Do vs. JODI/IEA Ground Truth", fontsize=8.4, pad=5)
    ax_c.set_ylim(-0.23, 0.23)
    ax_c.grid(axis="y")
    ax_c.legend(loc="lower right", fontsize=5.7, frameon=True, facecolor="white", edgecolor="#E2E8F0",
                handlelength=1.0, borderpad=0.25)

    # Panel D: Grounding vs. Ensembling Decomposition (Say-Do Realized MAE)
    ax_d = fig.add_subplot(outer[1, 1])
    nodoss = summary["no_dossiers_actor_say_do"]
    qwen7_sd_ev = mbv["emwm_seed0:qwen2.5-7b-5090"]
    # Compute grounded seed=0 Qwen2.5-7B per-actor MAE from rollouts_v2.json
    real_yaml = yaml.safe_load((DATA / "processed" / "champion_realized_deltas.yaml").read_text(encoding="utf-8"))["events"]
    grounded_qwen_errs: dict[str, list[float]] = {a["actor"]: [] for a in actors}
    for eid, ev_models in rollouts["emwm_named"].items():
        r0 = ev_models["qwen2.5-7b-5090"][0]
        by_act: dict[str, list[float]] = {}
        for wk_list in r0["champion_actions"].values():
            for c in wk_list:
                by_act.setdefault(c["actor"], []).append(c["actual_supply_delta_pct_spare"])
        for act_id, vals in by_act.items():
            if act_id in real_yaml[eid]["actors"]:
                gt = real_yaml[eid]["actors"][act_id]["realized_delta_pct_spare"]
                grounded_qwen_errs[act_id].append(abs(float(np.mean(vals)) - float(gt)))

    e_nodoss = [a["mean_realized_error"] for a in nodoss]
    e_qwen_gr = [float(np.mean(grounded_qwen_errs[a["actor"]])) for a in actors]
    e_ens = [a["mean_realized_error"] for a in actors]

    ax_d.bar(xa - bw_c, e_nodoss, width=bw_c * 0.92, color="#CBD5E1", edgecolor="#64748B", lw=0.4,
             label="Qwen2.5-7B (No Dossiers, 0.30)")
    ax_d.bar(xa, e_qwen_gr, width=bw_c * 0.92, color=C_DIRECT, edgecolor="white", lw=0.4,
             label="Qwen2.5-7B (Grounded, 0.33)")
    ax_d.bar(xa + bw_c, e_ens, width=bw_c * 0.92, color=C_EMWM, edgecolor="white", lw=0.4,
             label="3-Family Ensemble (0.19)")
    for idx in range(len(actors)):
        ax_d.text(idx + bw_c, e_ens[idx] + 0.01, f"{e_ens[idx]:.2f}",
                  ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_EMWM)
    ax_d.set_xticks(xa)
    ax_d.set_xticklabels(names_c, fontsize=6.4)
    ax_d.set_ylabel("Realized MAE (↓ better)", fontsize=7.9)
    ax_d.set_title("D. Ensembling Resolves Single-Model Over-Reaction", fontsize=8.4, pad=5)
    ax_d.set_ylim(0, 0.49)
    ax_d.grid(axis="y")
    ax_d.legend(loc="upper left", fontsize=5.55, frameon=True, facecolor="white", edgecolor="#E2E8F0",
                handlelength=1.0, borderpad=0.25)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.10)
    fig.savefig(OUT / "fig3_mechanistic_flows.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 4: Anti-Memorization, 7B->32B Scaling & Component Ablations (3-panel)
# =============================================================================
def plot_fig4_audit_scaling_ablations(summary: dict[str, Any], events_meta: list[dict[str, Any]]) -> None:
    mbv = summary["metrics_by_variant"]
    pre_ids = [e["event_id"] for e in events_meta if e["split"] == "dev_pre2025"]
    post_ids = [e["event_id"] for e in events_meta if e["split"] == "test_post_cutoff"]
    all_ids = [e["event_id"] for e in events_meta]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.30), gridspec_kw={"width_ratios": [1.08, 1.15, 1.05]})

    # Panel A: Named vs Anonymized 8w Directional Accuracy Slopegraph
    ax = axes[0]
    pairs = [
        ("EMWM Ens.", "emwm_seed0_ensemble", "emwm_anon_ensemble", C_EMWM, "-", 2.1, "o"),
        ("EMWM Qwen", "emwm_seed0:qwen2.5-7b-5090", "emwm_anon:qwen2.5-7b-5090", C_EMWM_MID, "--", 1.1, "s"),
        ("EMWM Llama", "emwm_seed0:llama3.1-8b-5090", "emwm_anon:llama3.1-8b-5090", "#60A5FA", ":", 1.1, "^"),
        ("Direct Ens.", "direct_seed0_ensemble", "direct_anon_ensemble", C_DIRECT, "-", 2.1, "o"),
        ("Direct Llama", "direct_seed0:llama3.1-8b-5090", "direct_anon:llama3.1-8b-5090", "#F59E0B", "--", 1.1, "D"),
    ]
    for lbl, kn, ka, col, ls, lw, mk in pairs:
        yn = float(np.mean([1.0 if mbv[kn][e]["wti_cum_dir_match"] else 0.0 for e in pre_ids])) * 100.0
        ya = float(np.mean([1.0 if mbv[ka][e]["wti_cum_dir_match"] else 0.0 for e in pre_ids])) * 100.0
        ax.plot([0, 1], [yn, ya], color=col, ls=ls, lw=lw, marker=mk, ms=4.5, label=lbl, zorder=4 if lw > 1.5 else 3)
    ax.text(-0.05, 70.0, "70%", fontsize=6.1, fontweight="bold", color=C_EMWM, ha="right", va="center")
    ax.text(-0.05, 60.0, "60%", fontsize=6.0, fontweight="bold", color=C_DIRECT, ha="right", va="center")
    ax.text(1.05, 70.0, "70%", fontsize=6.1, fontweight="bold", color=C_EMWM, ha="left", va="center")
    ax.text(1.05, 30.0, "30%", fontsize=6.0, fontweight="bold", color=C_DIRECT, ha="left", va="center")
    ax.text(1.05, 20.0, "20%", fontsize=5.6, color="#B45309", ha="left", va="center")
    ax.text(0.50, 73.5, "(+$0.19)", fontsize=5.6, fontweight="bold", color=C_EMWM, ha="center", va="bottom")
    ax.text(0.56, 48.0, "(−30 pp)", fontsize=5.5, fontweight="bold", color=C_DIRECT, ha="left", va="bottom")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Named\n(Real Entities)", "Anonymized\n(Idx=100, Masked)"], fontsize=6.9)
    ax.set_xlim(-0.24, 1.32)
    ax.set_ylim(10, 82)
    ax.set_ylabel("8-Week Directional Acc. (%)", fontsize=7.8)
    ax.set_title("A. Memorization Audit (Pre-2025)", fontsize=8.3, pad=5)
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=5.5, frameon=True, facecolor="white", edgecolor="#E2E8F0", handlelength=1.4)

    # Panel B: Positive vs. Inverse Scaling (Qwen2.5 7B -> 32B, Post-Cutoff N=8)
    ax = axes[1]
    def _m(var: str, key: str) -> float:
        return float(np.mean([mbv[var][e][key] for e in post_ids if mbv[var][e][key] is not None]))

    # Compute % improvement (positive = better) from 7B to 32B
    wti_emwm_imp = (1.0 - _m("scale_emwm:qwen2.5-32b-5090", "wti_rmse_usd") / _m("emwm:qwen2.5-7b-5090", "wti_rmse_usd")) * 100
    crk_emwm_imp = (1.0 - _m("scale_emwm:qwen2.5-32b-5090", "crack_rmse_usd") / _m("emwm:qwen2.5-7b-5090", "crack_rmse_usd")) * 100
    cot_emwm_imp = ((_m("scale_emwm:qwen2.5-32b-5090", "cot_flow_corr_mean") / _m("emwm:qwen2.5-7b-5090", "cot_flow_corr_mean")) - 1.0) * 100
    sd_emwm_imp = (1.0 - _m("scale_emwm:qwen2.5-32b-5090", "say_do_realized_error") / _m("emwm:qwen2.5-7b-5090", "say_do_realized_error")) * 100
    wti_dir_imp = (1.0 - _m("scale_direct:qwen2.5-32b-5090", "wti_rmse_usd") / _m("direct:qwen2.5-7b-5090", "wti_rmse_usd")) * 100
    d8_dir_imp = (
        np.mean([1.0 if mbv["scale_direct:qwen2.5-32b-5090"][e]["wti_cum_dir_match"] else 0.0 for e in post_ids])
        - np.mean([1.0 if mbv["direct:qwen2.5-7b-5090"][e]["wti_cum_dir_match"] else 0.0 for e in post_ids])
    ) * 100.0  # percentage points

    labels_b = ["Direct\n8w Dir (pp)", "Direct\nWTI RMSE", "EMWM\nCOT Mean $r$", "EMWM\nWTI RMSE", "EMWM\nCrack RMSE", "EMWM\nSay–Do MAE"]
    vals_b = [d8_dir_imp, wti_dir_imp, cot_emwm_imp, wti_emwm_imp, crk_emwm_imp, sd_emwm_imp]
    cols_b = [C_DIRECT, C_DIRECT, C_EMWM, C_EMWM, C_EMWM, C_EMWM]
    yb = np.arange(len(labels_b))
    bars = ax.barh(yb, vals_b, height=0.62, color=cols_b, edgecolor="white", lw=0.4, alpha=0.92)
    ax.axvline(0, color="#334155", lw=0.8)
    for b, v in zip(bars, vals_b):
        if v >= 0:
            ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"+{v:.1f}%", va="center", ha="left", fontsize=5.8, color=C_EMWM, fontweight="bold")
        else:
            unit = "pp" if v < -30 else "%"
            ax.text(v - 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}{unit}", va="center", ha="right", fontsize=5.8, color="#B45309", fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels(labels_b, fontsize=6.4)
    ax.set_xlabel("7B → 32B Change (Right = Better)", fontsize=7.5)
    ax.set_title("B. Scaling: Qwen2.5 7B → 32B (Post N=8)", fontsize=8.3, pad=5)
    ax.set_xlim(-67, 29)
    ax.grid(axis="x")

    # Panel C: Component Ablations (COT MM Correlation & 1w WTI Dir Acc, N=18)
    ax = axes[2]
    ab_vars = [
        ("Full Qwen2.5-7B\n(seed=0)", "emwm_seed0:qwen2.5-7b-5090", C_EMWM_MID),
        ("No\nDossiers", "ablation_no_dossiers", "#94A3B8"),
        ("No VaR/\nBounds", "ablation_no_constraints", C_RED),
        ("No 52w\nSeason.", "ablation_no_seasonality", C_DIRECT),
    ]
    xc = np.arange(len(ab_vars))
    mm_vals = [float(np.mean([mbv[v][e]["cot_flow_corr_managed_money"] for e in all_ids if mbv[v][e]["cot_flow_corr_managed_money"] is not None])) for _, v, _ in ab_vars]
    d1_vals = [float(np.mean([mbv[v][e]["wti_weekly_dir_acc"] for e in all_ids])) * 100.0 for _, v, _ in ab_vars]

    bars = ax.bar(xc, mm_vals, width=0.58, color=[c for _, _, c in ab_vars], edgecolor="white", lw=0.4)
    for b, v, d1 in zip(bars, mm_vals, d1_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:+.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, v * 0.45, f"1w:\n{d1:.1f}%", ha="center", va="center", fontsize=5.6, color="white", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([a[0] for a in ab_vars], fontsize=6.2)
    ax.set_ylabel("COT Managed Money Corr. ($r$)", fontsize=7.6)
    ax.set_title("C. Component Ablations (N=18)", fontsize=8.3, pad=5)
    ax.set_ylim(0, 0.34)
    ax.grid(axis="y")

    fig.tight_layout(w_pad=0.95)
    fig.savefig(OUT / "fig4_audit_scaling_ablations.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Figure 5: Uncertainty Calibration & Two-Sided GP-UCB Discovery (3-panel)
# =============================================================================
def plot_fig5_uncertainty_ucb(summary: dict[str, Any], ucb: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.30), gridspec_kw={"width_ratios": [1.05, 1.12, 1.05]})

    # Panel A: 3-Family Epistemic Std vs Realized WTI RMSE
    ax = axes[0]
    decomps = summary["decompositions"]
    cal = summary["uncertainty_calibration"]
    pre_x, pre_y, post_x, post_y = [], [], [], []
    ann_pts = {
        "2026_09_us_sanctioning_ru_iran_act": ("Sep '26 Act", (-14, -12)),
        "2026_06_eu_shadow_fleet_package": ("Jun '26 EU", (6, 4)),
        "2026_03_opec_resume_unwind": ("Mar '26 OPEC", (6, -3)),
        "2020_03_opec_price_war": ("Mar '20 War", (6, -3)),
        "2022_10_opec_2mbd_cut": ("Oct '22 Cut", (5, -8)),
    }
    for eid, d in decomps.items():
        ex, ey = d["wti_path_mean_epistemic_std"], d["ensemble_wti_rmse_usd"]
        if eid.startswith("2025_") or eid.startswith("2026_"):
            post_x.append(ex); post_y.append(ey)
        else:
            pre_x.append(ex); pre_y.append(ey)
        if eid in ann_pts:
            txt, off = ann_pts[eid]
            ax.annotate(txt, (ex, ey), xytext=off, textcoords="offset points", fontsize=5.6, color="#334155")

    ax.scatter(pre_x, pre_y, s=28, color=C_EMWM, marker="o", alpha=0.88, edgecolors="white", lw=0.5, label="Pre-2025 (N=10)", zorder=4)
    ax.scatter(post_x, post_y, s=30, color=C_RED, marker="D", alpha=0.88, edgecolors="white", lw=0.5, label="Post-Cutoff (N=8)", zorder=5)
    xs_all = np.array(pre_x + post_x)
    ys_all = np.array(pre_y + post_y)
    m, b = np.polyfit(xs_all, ys_all, 1)
    xg = np.linspace(xs_all.min() - 0.1, xs_all.max() + 0.15, 50)
    ax.plot(xg, m * xg + b, color="#334155", lw=1.0, ls="--", label="OLS Fit")
    ax.set_xlabel("Cross-Model Epistemic Std ($/bbl)", fontsize=7.6)
    ax.set_ylabel("Realized 8w WTI RMSE ($/bbl)", fontsize=7.6)
    ax.set_title(f"A. Epistemic Calib. (r={cal['epistemic_vs_wti_rmse_corr']:+.2f}; Crk ρ={cal['epistemic_vs_crack_rmse_spearman']:+.2f})", fontsize=7.6, pad=5)
    ax.set_xlim(0.2, 4.7)
    ax.set_ylim(-1.0, 38.0)
    ax.grid(True)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), fontsize=5.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Panel B: Two-Sided 40-Scenario Fragility Landscape
    ax = axes[1]
    rng = np.random.default_rng(11)
    sel = set(ucb["ucb_selected_order"])
    up_x, up_y, up_s, dn_x, dn_y, dn_s = [], [], [], [], [], []
    ex_x, ex_y = [], []
    for sc in ucb["all_scenarios"]:
        jx = sc["shock_mbd"] + rng.uniform(-0.12, 0.12)
        sy = sc["tail_impact"]
        sz = 18 + sc["var_cascade_intensity"] * 18
        if sc["shock_mbd"] < 0:
            up_x.append(jx); up_y.append(sy); up_s.append(sz)
        else:
            dn_x.append(jx); dn_y.append(sy); dn_s.append(sz)
        if sc["scenario_id"] in sel:
            ex_x.append(jx); ex_y.append(sy)
        if sc["scenario_id"] == "severe_permanent_tight_neutral":
            ax.annotate("#1 (27.0)", (jx, sy), xytext=(6, -2), textcoords="offset points", fontsize=5.7, fontweight="bold", color=C_RED)
        elif sc["scenario_id"] == "severe_unwind_permanent_tight_crowded":
            ax.annotate("#2 VaR Crash\n(26.5, VaR=1.04)", (jx, sy), xytext=(-0.92, 24.4),
                        fontsize=5.0, fontweight="bold", color=C_EMWM, ha="center", va="center",
                        arrowprops=dict(arrowstyle="->", color=C_EMWM, lw=0.75, shrinkA=2, shrinkB=4))

    ax.scatter(up_x, up_y, s=up_s, color=C_RED, alpha=0.72, marker="o", edgecolors="white", lw=0.4, label="Cut (<0 mb/d)")
    ax.scatter(dn_x, dn_y, s=dn_s, color=C_EMWM_MID, alpha=0.78, marker="D", edgecolors="white", lw=0.4, label="Unwind (>0 mb/d)")
    ax.scatter(ex_x, ex_y, s=66, facecolors="none", edgecolors=C_ACTUAL, lw=1.05, label="UCB Explored", zorder=6)
    ax.axvline(0, color="#64748B", lw=0.75, ls="--")
    ax.set_xlabel(r"Supply Shock $\Delta S_0$ (mb/d)", fontsize=7.6)
    ax.set_ylabel("Tail Impact Score", fontsize=7.6)
    ax.set_title("B. Two-Sided 40-Grid Fragility Map", fontsize=8.2, pad=5)
    ax.set_xlim(-3.45, 2.55)
    ax.set_ylim(2, 29.8)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#E2E8F0",
              markerscale=0.72, handletextpad=0.35)

    # Panel C: Top-4 Fragility Discovery Recall Curves
    ax = axes[2]
    steps = np.arange(1, ucb["budget"] + 1)
    sm = ucb["summary_metrics"]
    ax.plot(steps, np.array(ucb["curves"]["ucb"]["top_k_recall"]) * 100, color=C_EMWM, lw=1.9, marker="o", ms=3.0,
            label=f"GP-UCB (AUC={sm['ucb_auc_recall']:.3f})")
    ax.plot(steps, np.array(ucb["curves"]["naive_largest_shock"]["top_k_recall"]) * 100, color=C_DIRECT, lw=1.4, ls="--",
            label=rf"Naive $|\Delta S_0|$ (AUC={sm['naive_auc_recall']:.3f})")
    ax.plot(steps, np.array(ucb["curves"]["random"]["top_k_recall"]) * 100, color=C_GRAY, lw=1.2, ls=":",
            label=f"Random (AUC={sm['random_auc_recall']:.3f})")
    ax.axvline(8, color="#94A3B8", lw=0.7, ls="-.")
    ax.text(8.2, 2.0, "Downside Top-2 @ 8:\nUCB 100% vs Naive 0%", fontsize=5.2, fontweight="bold",
            color=C_EMWM, bbox=dict(boxstyle="round,pad=0.18", facecolor="#EFF6FF", edgecolor=C_EMWM_LIGHT, lw=0.6))
    ax.set_xlabel("Rollout Budget (Scenarios)", fontsize=7.6)
    ax.set_ylabel("Top-4 Recall (%)", fontsize=7.6)
    ax.set_title("C. Active Discovery Recall (B=16)", fontsize=8.2, pad=5)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_ylim(-4, 108)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.tight_layout(w_pad=0.95)
    fig.savefig(OUT / "fig5_uncertainty_ucb.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Appendix Figure A1: 52w Seasonality, Working Convexity & VaR Position Caps
# =============================================================================
def plot_figA1_seasonality_convexity() -> None:
    norms = yaml.safe_load((CFG / "seasonal_norms.yaml").read_text(encoding="utf-8"))["norms"]
    traders = yaml.safe_load((CFG / "traders_v2.yaml").read_text(encoding="utf-8"))["personas"]
    weeks = np.arange(1, 53)
    stocks = np.array([norms["distillate_stocks_kbbl"][w] / 1000.0 for w in weeks])
    util = np.array([norms["refinery_util_pct"][w] for w in weeks])
    crack = np.array([norms["crack_spread_usd"][w] for w in weeks])

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))

    # A: 52-week seasonal norms (stocks + refinery util)
    ax = axes[0]
    l1 = ax.plot(weeks, stocks, color=C_EMWM, lw=1.6, label="Distillate Stocks (Mbbl)")
    ax.set_xlabel("ISO Week ($w$)", fontsize=7.6)
    ax.set_ylabel("Stocks (Mbbl)", color=C_EMWM, fontsize=7.6)
    ax.tick_params(axis="y", labelcolor=C_EMWM)
    ax.set_xticks([1, 13, 26, 39, 52])
    ax.grid(True)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(weeks, util, color=C_DIRECT, lw=1.4, ls="--", label="Refinery Util. (%)")
    ax2.set_ylabel("Refinery Util. (%)", color=C_DIRECT, fontsize=7.6)
    ax2.tick_params(axis="y", labelcolor=C_DIRECT)
    ax.set_ylim(128.5, 152.5)
    ax2.set_ylim(83.2, 94.0)
    lns = l1 + l2
    ax.legend(lns, [l.get_label() for l in lns], loc="upper center", ncol=1, fontsize=5.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax.set_title("A. 52w Seasonal Norms (2010–21)", fontsize=8.1, pad=5)

    # B: Working storage-tightness multiplier m(z_t)
    ax = axes[1]
    z = np.linspace(-3.0, 3.0, 120)
    m = np.exp(-0.30 * np.clip(z, -3, 3))
    ax.plot(z, m, color=C_RSSM, lw=1.8, label="$m(z_t) = e^{-0.30\\,\\mathrm{clip}(z_t,-3,3)}$")
    ax.axhline(1.0, color="#64748B", lw=0.7, ls="--")
    ax.scatter([-1.5, 0.0, 1.5], [math.exp(0.45), 1.0, math.exp(-0.45)], color=C_RSSM, s=26, zorder=5)
    ax.text(-1.42, math.exp(0.45) + 0.14, "Tight (−1.5σ)\n1.57×", fontsize=5.6, color=C_RSSM, ha="left")
    ax.text(1.5, 0.24, "Ample (+1.5σ)\n0.64×", fontsize=5.5, color="#334155", ha="center", va="bottom")
    ax.set_xlabel("Inventory Seasonal $z$-Score ($z_t$)", fontsize=7.6)
    ax.set_ylabel("Shock Multiplier $m(z_t)$", fontsize=7.6)
    ax.set_title("B. Working Scarcity Convexity", fontsize=8.1, pad=5)
    ax.set_ylim(0.2, 2.75)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # C: 99% EWMA VaR Position Cap vs Annualized Volatility
    ax = axes[2]
    vols = np.linspace(0.15, 0.85, 100)
    z99 = 2.3263478740408408
    palette = [C_EMWM, C_EMWM_MID, "#60A5FA", C_ARX, C_DIRECT, "#94A3B8"]
    short_names = {
        "mm_trend_cta_1": "MM CTA (0.06)",
        "mm_macro_1": "MM Macro (0.09)",
        "mm_fundamental_1": "MM Fund. (0.11)",
        "swap_dealer_1": "Swap Dealer (0.10)",
        "hedger_refiner_1": "Refiner (0.15)",
        "hedger_producer_1": "Producer (0.16)",
    }
    order = ["mm_trend_cta_1", "mm_macro_1", "swap_dealer_1", "mm_fundamental_1", "hedger_refiner_1", "hedger_producer_1"]
    t_map = {t["persona_id"]: t for t in traders}
    for col, pid in zip(palette, order):
        vl = t_map[pid]["var_limit"]
        cap = np.minimum(1.0, vl / (z99 * vols / math.sqrt(52.0)))
        ax.plot(vols, cap, color=col, lw=1.35, label=short_names[pid])
    ax.axvline(0.58, color=C_RED, lw=0.75, ls="--", alpha=0.8)
    ax.text(0.59, 0.90, r"Crowded" + "\n" + r"$\sigma_0=0.58$", fontsize=5.3, color=C_RED)
    ax.set_xlabel("Annualized EWMA Vol. ($\\sigma_t$)", fontsize=7.6)
    ax.set_ylabel("Max Position $|q_i^{\\max}|$", fontsize=7.6)
    ax.set_title("C. 99% EWMA VaR Position Caps", fontsize=8.1, pad=5)
    ax.set_ylim(0.15, 1.06)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=5.2, frameon=True, facecolor="white", edgecolor="#E2E8F0", handlelength=1.2, borderpad=0.22)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "figA1_layer1_seasonality_convexity.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Appendix Figure A5: Sanity Checks & 32B 2x2 VaR Isolation
# =============================================================================
def plot_figA5_sanity_and_var_isolation() -> None:
    models = [
        ("qwen2.5-7b-5090", "Qwen2.5-7B", C_EMWM),
        ("llama3.1-8b-5090", "Llama-3.1-8B", C_ARX),
        ("gemma2-9b-5090", "Gemma2-9B", C_CHRONOS),
        ("qwen2.5-32b-5090", "Qwen2.5-32B", C_DIRECT),
    ]
    loaded = {m: json.loads((REP / f"sanity_checks_v2_5090_{m}.json").read_text(encoding="utf-8")) for m, _, _ in models}
    var_diag = json.loads((REP / "var_cascade_32b_diagnostic.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))

    # A: Monotonicity & Positive-Shock Symmetry (Peak/End WTI)
    ax = axes[0]
    shocks_x = np.array([-1.5, 0.5, 1.5, 3.0])
    shocks_lbl = ["+1.5\n(Unwind)", "−0.5\n(5%)", "−1.5\n(15%)", "−3.0\n(30%)"]
    xi = np.arange(4)
    for m, lbl, col in models:
        cm = {c["name"]: c["metrics"] for c in loaded[m]["checks"]}
        vals = [
            cm["positive_shock_symmetry"]["end_wti_pos"],
            cm["monotonicity"]["peak_wti"]["5pct"],
            cm["monotonicity"]["peak_wti"]["15pct"],
            cm["monotonicity"]["peak_wti"]["30pct"],
        ]
        ax.plot(xi, vals, color=col, lw=1.45, marker="o", ms=3.5, label=lbl)
    ax.axhline(80.0, color="#64748B", lw=0.7, ls="--")
    ax.text(0.05, 80.5, "Base $80", fontsize=5.5, color="#475569")
    ax.set_xticks(xi)
    ax.set_xticklabels(shocks_lbl, fontsize=6.5)
    ax.set_ylabel("WTI Price ($/bbl)", fontsize=7.6)
    ax.set_title("A. Symmetry & Monotonicity", fontsize=8.1, pad=5)
    ax.set_ylim(71.5, 90.0)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # B: Tight vs Ample Inventory Amplification Ratio
    ax = axes[1]
    xm = np.arange(len(models))
    ratios = []
    for m, _, _ in models:
        cm = {c["name"]: c["metrics"] for c in loaded[m]["checks"]}
        ratios.append(cm["inventory_tightness"]["wti_amplification_ratio"])
    bars = ax.bar(xm, ratios, width=0.58, color=[c for _, _, c in models], edgecolor="white", lw=0.4)
    ax.axhline(2.46, color=C_RSSM, lw=0.9, ls="--", label="Engine $m(-1.5)/m(+1.5)=2.46\\times$")
    for idx_b, (b, r) in enumerate(zip(bars, ratios)):
        if idx_b == 1:
            ax.text(b.get_x() + b.get_width() / 2, 1.75, f"{r:.2f}×", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white")
        else:
            ax.text(b.get_x() + b.get_width() / 2, r + 0.08, f"{r:.2f}×", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    short_model_labels = ["Qwen2.5\n7B", "Llama-3.1\n8B", "Gemma2\n9B", "Qwen2.5\n32B"]
    ax.set_xticks(xm)
    ax.set_xticklabels(short_model_labels, fontsize=6.4)
    ax.set_ylabel("Tight / Ample Peak Jump Ratio", fontsize=7.5)
    ax.set_title("B. Storage Convexity Amplification", fontsize=8.1, pad=5)
    ax.set_ylim(0, 4.35)
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=5.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # C: 32B 2x2 Controlled VaR Isolation Decomposition
    ax = axes[2]
    eff_labels = ["Combined\nOriginal\nToggle", "Isolated\nVaR Stop\nEffect", "Isolated\nTightness\nReset"]
    eff_vals = [
        var_diag["original_wti_difference_usd"],
        var_diag["matched_action_var_only_price_effect_usd"],
        var_diag["matched_action_tightness_price_effect_usd"],
    ]
    eff_cols = [C_GRAY, C_EMWM, C_DIRECT]
    xe = np.arange(3)
    bars = ax.bar(xe, eff_vals, width=0.56, color=eff_cols, edgecolor="white", lw=0.5)
    ax.axhline(0, color="#334155", lw=0.8)
    for b, v in zip(bars, eff_vals):
        off = 0.008 if v >= 0 else -0.010
        va = "bottom" if v >= 0 else "top"
        sign = "+" if v >= 0 else "−"
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{sign}${abs(v):.4f}", ha="center", va=va, fontsize=6.0, fontweight="bold")
    ax.set_xticks(xe)
    ax.set_xticklabels(eff_labels, fontsize=6.4)
    ax.set_ylabel("Week-1 WTI Price Effect ($/bbl)", fontsize=7.5)
    ax.set_title("C. Qwen2.5-32B Check-2 Isolation", fontsize=8.1, pad=5)
    ax.set_ylim(-0.175, 0.215)
    ax.grid(axis="y")

    fig.tight_layout(w_pad=0.95)
    fig.savefig(OUT / "figA5_sanity_and_var_isolation.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Appendix Figure A3: Complete 18-Event x 5-Family WTI & Crack RMSE Heatmap
# =============================================================================
def plot_figA3_per_event_heatmap(summary: dict[str, Any], events_meta: list[dict[str, Any]]) -> None:
    mbv = summary["metrics_by_variant"]
    fams = [
        ("emwm_ensemble", "EMWM\n(Ours)"),
        ("direct_ensemble", "Direct\nLLM"),
        ("arx_garch", "ARX\n(Exp.)"),
        ("arx_garch_frozen_2021", "ARX\n(Froz.)"),
        ("chronos", "Chronos-\nBolt"),
        ("rssm", "ESN-\nMLP"),
    ]
    eids = [e["event_id"] for e in events_meta]
    ylabels = [SHORT_EVENT_LABELS[eid] for eid in eids]

    mat_wti = np.array([[mbv[v][eid]["wti_rmse_usd"] for v, _ in fams] for eid in eids], dtype=float)
    mat_crk = np.array([[mbv[v][eid]["crack_rmse_usd"] for v, _ in fams] for eid in eids], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.9), sharey=True)
    for ax, mat, title in [(axes[0], mat_wti, "A. 8-Week WTI Spot RMSE ($/bbl)"),
                           (axes[1], mat_crk, "B. 8-Week ULSD Crack RMSE ($/bbl)")]:
        # Row-relative log normalization for visual contrast while displaying exact $
        vmax = 34.0 if "WTI" in title else 43.0
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.5, vmax=vmax)
        for r in range(mat.shape[0]):
            row_min = int(np.argmin(mat[r]))
            for c in range(mat.shape[1]):
                val = mat[r, c]
                txt_col = "white" if val > vmax * 0.56 else "#0F172A"
                ax.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=6.0,
                        fontweight="bold" if c == row_min else "normal", color=txt_col)
                if c == row_min:
                    rect = plt.Rectangle((c - 0.48, r - 0.46), 0.96, 0.92, fill=False,
                                         edgecolor=C_RED, linewidth=0.95, zorder=4)
                    ax.add_patch(rect)
        # Split separator lines (after event 10 and after event 15)
        ax.axhline(9.5, color="#0F172A", lw=1.35, ls="--")
        ax.axhline(14.5, color="#0F172A", lw=1.0, ls=":")
        ax.set_xticks(np.arange(len(fams)))
        ax.set_xticklabels([f[1] for f in fams], fontsize=6.8)
        ax.set_title(title, fontsize=8.4, pad=6)
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.025)
        cbar.ax.tick_params(labelsize=6.5)

    axes[0].set_yticks(np.arange(len(eids)))
    axes[0].set_yticklabels(ylabels, fontsize=6.4)
    axes[0].text(-0.56, 4.5, "Pre-2025", rotation=90, va="center", ha="center", fontsize=6.0, fontweight="bold", color=C_GRAY, transform=axes[0].get_yaxis_transform())
    axes[0].text(-0.56, 12.0, "2025", rotation=90, va="center", ha="center", fontsize=6.0, fontweight="bold", color=C_EMWM, transform=axes[0].get_yaxis_transform())
    axes[0].text(-0.56, 16.0, "2026", rotation=90, va="center", ha="center", fontsize=6.0, fontweight="bold", color=C_RED, transform=axes[0].get_yaxis_transform())
    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "figA3_per_event_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Appendix Figure A6: UCB Peak Discovery Curve & Step-by-Step Selection
# =============================================================================
def plot_figA6_ucb_step_trajectory(ucb: dict[str, Any]) -> None:
    steps = np.arange(1, ucb["budget"] + 1)
    by_id = {sc["scenario_id"]: sc for sc in ucb["all_scenarios"]}
    oracle = ucb["summary_metrics"]["oracle_max_tail_impact"]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # A: Cumulative Peak Tail Impact Discovered
    ax = axes[0]
    ax.plot(steps, ucb["curves"]["ucb"]["cum_best_impact"], color=C_EMWM, lw=1.9, marker="o", ms=3.0, label="GP-UCB (Ours)")
    ax.plot(steps, ucb["curves"]["naive_largest_shock"]["cum_best_impact"], color=C_DIRECT, lw=1.4, ls="--", label=r"Naive $|\Delta S_0|$")
    ax.plot(steps, ucb["curves"]["random"]["cum_best_impact"], color=C_GRAY, lw=1.2, ls=":", label="Random (50-run)")
    ax.axhline(oracle, color=C_ACTUAL, lw=0.9, ls="-.", label=f"40-Grid Oracle ({oracle:.2f})")
    ax.set_xlabel("Rollout Budget (Scenarios)", fontsize=7.6)
    ax.set_ylabel("Best Tail Impact Found", fontsize=7.6)
    ax.set_title("A. Cumulative Peak Fragility Discovered", fontsize=8.2, pad=5)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_ylim(2, 29.5)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # B: Step-by-step GP-UCB selection sequence
    ax = axes[1]
    sel_ids = ucb["ucb_selected_order"]
    vals = [by_id[sid]["tail_impact"] for sid in sel_ids]
    dirs = [by_id[sid]["shock_direction"] for sid in sel_ids]
    v_int = [by_id[sid]["var_cascade_intensity"] for sid in sel_ids]
    cols = [C_EMWM_MID if d == "downside" else C_RED for d in dirs]
    bars = ax.bar(steps, vals, width=0.68, color=cols, edgecolor="white", lw=0.4, alpha=0.9)
    for st, b, v, vi in zip(steps, bars, vals, v_int):
        if st <= 3:
            b.set_hatch("//")
            b.set_edgecolor("#1E293B")
        if vi >= 1.0:
            ax.text(st, v + 0.5, f"VaR\n{vi:.1f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=C_ACTUAL, linespacing=0.9)
    ax.axhline(23.37, color=C_GREEN, lw=0.8, ls="--")
    ax.text(11.0, 24.0, "Top-4 threshold", ha="center", fontsize=5.3, color=C_GREEN, fontweight="bold")
    legend_handles = [
        Patch(facecolor=C_RED, edgecolor="white", label="Upside Cut (<0 mb/d)"),
        Patch(facecolor=C_EMWM_MID, edgecolor="white", label="Downside Unwind (>0 mb/d)"),
        Patch(facecolor="#E2E8F0", edgecolor="#1E293B", hatch="//", label="Warm-Start Anchors (t=1–3)"),
    ]
    ax.set_xticks(steps)
    ax.set_xlabel("GP-UCB Selection Step", fontsize=7.6)
    ax.set_ylabel("Scenario Tail Impact", fontsize=7.6)
    ax.set_title("B. 16-Step GP-UCB Exploration Trace", fontsize=8.2, pad=5)
    ax.set_ylim(0, 36.2)
    ax.grid(axis="y")
    ax.legend(handles=legend_handles, loc="upper left", fontsize=5.2, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2)

    fig.tight_layout(w_pad=0.95)
    fig.savefig(OUT / "figA6_ucb_step_trajectory.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Appendix Figure A4: Crack Epistemic Calibration & 4 Additional Trajectories
# =============================================================================
def plot_figA4_crack_epistemic_and_trajectories(rollouts: dict[str, Any], summary: dict[str, Any]) -> None:
    events = [
        ("2022_03_us_spr_release", "Mar '22 US SPR\nPre-2025 (+1.00 mb/d)"),
        ("2022_10_opec_2mbd_cut", "Oct '22 OPEC+ 2 mb/d\nPre-2025 (−1.10 mb/d)"),
        ("2025_06_israel_iran_hormuz_risk", "Jun '25 Hormuz Risk\nPost-Cutoff (−1.00 mb/d)"),
        ("2025_10_us_rosneft_lukoil_sanctions", "Oct '25 Rosneft/Lukoil\nPost-Cutoff (−1.20 mb/d)"),
    ]
    fig = plt.figure(figsize=(7.2, 3.85))
    gs = gridspec.GridSpec(2, 5, figure=fig, width_ratios=[1.35, 1.0, 1.0, 1.0, 1.0], wspace=0.50, hspace=0.42)

    # Col 0 (spanning both rows): Crack Epistemic Std vs Realized Crack RMSE
    ax_e = fig.add_subplot(gs[:, 0])
    decomps = summary["decompositions"]
    cal = summary["uncertainty_calibration"]
    px, py, qx, qy = [], [], [], []
    ann_map = {
        "2022_03_us_spr_release": ("Mar'22 SPR", (5, -2)),
        "2022_10_opec_2mbd_cut": ("Oct'22 Cut", (5, 4)),
        "2026_03_opec_resume_unwind": ("Mar'26 OPEC", (5, -8)),
        "2026_09_us_sanctioning_ru_iran_act": ("Sep'26 Act", (-44, 8)),
    }
    for eid, d in decomps.items():
        ex, ey = d["crack_path_mean_epistemic_std"], d["ensemble_crack_rmse_usd"]
        if eid.startswith("2025_") or eid.startswith("2026_"):
            qx.append(ex); qy.append(ey)
        else:
            px.append(ex); py.append(ey)
        if eid in ann_map:
            lbl, off = ann_map[eid]
            ax_e.annotate(lbl, (ex, ey), xytext=off, textcoords="offset points", fontsize=5.1, color="#334155")
    ax_e.scatter(px, py, s=22, color=C_EMWM, marker="o", edgecolors="white", lw=0.4, label="Pre-2025")
    ax_e.scatter(qx, qy, s=24, color=C_RED, marker="D", edgecolors="white", lw=0.4, label="Post-Cutoff")
    xs = np.array(px + qx); ys = np.array(py + qy)
    m, b = np.polyfit(xs, ys, 1)
    xg = np.linspace(xs.min() - 0.1, xs.max() + 0.15, 40)
    ax_e.plot(xg, m * xg + b, color="#334155", lw=0.95, ls="--")
    ax_e.set_xlabel("Crack Epistemic Std ($/bbl)", fontsize=7.4)
    ax_e.set_ylabel("Realized 8w Crack RMSE ($/bbl)", fontsize=7.4)
    ax_e.set_title(f"A. Crack Epistemic\nr={cal['epistemic_vs_crack_rmse_corr']:+.2f}, ρ={cal['epistemic_vs_crack_rmse_spearman']:+.2f}", fontsize=7.6, pad=5)
    ax_e.set_xlim(-0.8, 14.0)
    ax_e.grid(True)
    ax_e.legend(loc="lower right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    weeks = np.arange(9)
    for col_idx, (eid, title) in enumerate(events, start=1):
        act_w = np.array([s["wti_price"] for s in rollouts["actual_by_event"][eid]])
        act_c = np.array([s["crack_spread"] for s in rollouts["actual_by_event"][eid]])
        dec = summary["decompositions"][eid]
        ew = np.array(dec["weekly_wti_mean"])
        ew_s = np.sqrt(np.array(dec["weekly_wti_stat_std"])**2 + np.array(dec["weekly_wti_epistemic_std"])**2)
        ec = np.array(dec["weekly_crack_mean"])
        ec_s = np.sqrt(np.array(dec["weekly_crack_stat_std"])**2 + np.array(dec["weekly_crack_epistemic_std"])**2)
        aw = np.array([s["wti_price"] for s in rollouts["arx_results"][eid]["weekly_states"]])
        ac = np.array([s["crack_spread"] for s in rollouts["arx_results"][eid]["weekly_states"]])
        dw = _mean_direct_ensemble(rollouts["direct_named"][eid], "wti_price")
        dc = _mean_direct_ensemble(rollouts["direct_named"][eid], "crack_spread")
        cw = np.array([s["wti_price"] for s in rollouts["chronos_results"][eid]["weekly_states"]])
        cc = np.array([s["crack_spread"] for s in rollouts["chronos_results"][eid]["weekly_states"]])

        ax_w = fig.add_subplot(gs[0, col_idx])
        ax_w.fill_between(weeks, ew - ew_s, ew + ew_s, color=C_EMWM_LIGHT, alpha=0.45, lw=0)
        ax_w.plot(weeks, act_w, color=C_ACTUAL, lw=1.45, marker="o", ms=2.0, label="Actual")
        ax_w.plot(weeks, ew, color=C_EMWM, lw=1.4, label="EMWM")
        ax_w.plot(weeks, aw, color=C_ARX, lw=0.95, ls=":", label="ARX")
        ax_w.plot(weeks, dw, color=C_DIRECT, lw=0.95, ls="--", label="Direct")
        ax_w.plot(weeks, cw, color=C_CHRONOS, lw=0.9, ls="-.", label="Chronos")
        ax_w.set_title(title, fontsize=6.6, pad=3)
        ax_w.set_xticks([0, 4, 8])
        ax_w.grid(True)
        if col_idx == 1:
            ax_w.set_ylabel("WTI ($/bbl)", fontsize=7.2)

        ax_c = fig.add_subplot(gs[1, col_idx])
        ax_c.fill_between(weeks, ec - ec_s, ec + ec_s, color=C_EMWM_LIGHT, alpha=0.45, lw=0)
        ax_c.plot(weeks, act_c, color=C_ACTUAL, lw=1.45, marker="o", ms=2.0)
        ax_c.plot(weeks, ec, color=C_EMWM, lw=1.4)
        ax_c.plot(weeks, ac, color=C_ARX, lw=0.95, ls=":")
        ax_c.plot(weeks, dc, color=C_DIRECT, lw=0.95, ls="--")
        ax_c.plot(weeks, cc, color=C_CHRONOS, lw=0.9, ls="-.")
        ax_c.set_xticks([0, 4, 8])
        ax_c.set_xlabel("Week ($t$)", fontsize=6.9)
        ax_c.grid(True)
        if col_idx == 1:
            ax_c.set_ylabel("Crack ($/bbl)", fontsize=7.2)

    handles = [
        Line2D([0], [0], color=C_ACTUAL, lw=1.5, marker="o", ms=2.5, label="Actual"),
        Line2D([0], [0], color=C_EMWM, lw=1.5, label="EMWM (±1σ band)"),
        Line2D([0], [0], color=C_ARX, lw=1.1, ls=":", label="ARX/GARCH"),
        Line2D([0], [0], color=C_DIRECT, lw=1.1, ls="--", label="Direct LLM"),
        Line2D([0], [0], color=C_CHRONOS, lw=1.0, ls="-.", label="Chronos-Bolt"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.60, 1.02),
               ncol=5, fontsize=6.4, frameon=True, facecolor="#F8FAFC", edgecolor="#E2E8F0")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.86, bottom=0.12)
    fig.savefig(OUT / "figA4_crack_epistemic_and_trajectories.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_rc()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((REP / "v2_summary_v2.json").read_text(encoding="utf-8"))
    rollouts = json.loads((REP / "rollouts_v2.json").read_text(encoding="utf-8"))
    ucb = json.loads((REP / "ucb_exploration_v2.json").read_text(encoding="utf-8"))
    events_meta = yaml.safe_load((DATA / "events" / "golden_events.yaml").read_text(encoding="utf-8"))["events"]

    plot_fig2_trajectories(rollouts, summary)
    plot_fig3_mechanistic_flows(rollouts, summary)
    plot_fig4_audit_scaling_ablations(summary, events_meta)
    plot_fig5_uncertainty_ucb(summary, ucb)
    plot_figA1_seasonality_convexity()
    plot_figA2_symmetry_regimes(summary, events_meta)
    plot_figA3_per_event_heatmap(summary, events_meta)
    plot_figA4_crack_epistemic_and_trajectories(rollouts, summary)
    plot_figA5_sanity_and_var_isolation()
    plot_figA6_ucb_step_trajectory(ucb)

    pdfs = sorted(OUT.glob("*.pdf"))
    print(f"Generated {len(pdfs)} vector PDF figures in {OUT}:")
    for p in pdfs:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
