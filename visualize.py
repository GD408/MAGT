"""
visualize.py
------------
RAVEN Supply Chain Visibility Framework — Visualization Suite

Plots:
  1. supply_chain_network()   — SCDN visual map (Plotly interactive)
  2. resilience_curve()       — Three-phase Q(t) + phase annotations (Seaborn)
  3. visibility_heatmap()     — Agent × Node belief heatmap (Seaborn)
  4. cost_breakdown()         — Cost per action per tier (Seaborn)
  5. action_distribution()    — Action frequency by agent type (Seaborn)
  6. full_dashboard()         — All panels in one figure (Seaborn)
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Colour palette — consistent across all plots
# ---------------------------------------------------------------------------

TIER_COLOURS = {
    0: "#C0392B",   # OEM — deep red
    1: "#2471A3",   # Tier-1 — steel blue
    2: "#117A65",   # Tier-2 — teal
    3: "#7D3C98",   # Tier-3 — purple (hidden/unknown)
}

TIER_LABELS = {0: "OEM", 1: "Tier-1", 2: "Tier-2", 3: "Tier-3"}

ACTION_COLOURS = {
    "Elicit":           "#2471A3",
    "Forecast":         "#117A65",
    "Observe":          "#148F77",
    "Disclose":         "#1E8449",
    "Conceal":          "#C0392B",
    "Defer":            "#85929E",
    "AlternateSource":  "#D68910",
    "AlternateOffering":"#7D3C98",
}

PHASE_COLOURS = {
    "pre_disruption": "#AED6F1",
    "absorption":     "#F1948A",
    "degradation":    "#E59866",
    "recovery":       "#A9DFBF",
}

sns.set_theme(style="whitegrid", font_scale=1.0)


# ---------------------------------------------------------------------------
# 1. Supply chain network visual map (Plotly interactive)
# ---------------------------------------------------------------------------

def supply_chain_network(model, title: str = "RAVEN — Supply Chain Network (SCDN)"):
    """
    Interactive Plotly network visualisation.
    Node colour = tier. Node size = BOM criticality.
    Edge width = relationship strength. Red border = disrupted.
    """
    G = model.graph

    # Layout — hierarchical by tier
    pos = _hierarchical_layout(G, model)

    # --- Edge traces ---
    edge_traces = []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        w = data.get("weight", 0.5)
        edge_traces.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            mode="lines",
            line=dict(width=max(0.5, w * 3), color=f"rgba(150,150,150,{0.3 + w * 0.5})"),
            hoverinfo="none",
            showlegend=False,
        ))

    # --- Node traces per tier ---
    node_traces = []
    for tier in range(4):
        ids = {0: model.oem_ids, 1: model.tier1_ids,
               2: model.tier2_ids, 3: model.tier3_ids}[tier]

        x_vals, y_vals, sizes, colours, texts, symbols = [], [], [], [], [], []
        for uid in ids:
            agent = model.get_agent(uid)
            if agent is None or uid not in pos:
                continue
            x, y = pos[uid]
            bom_w = model.get_bom_weight(uid)
            disrupted = agent.state.disrupted
            vis = agent.collective_visibility()

            x_vals.append(x)
            y_vals.append(y)
            sizes.append(20 + bom_w * 25)
            colours.append("#FF0000" if disrupted else TIER_COLOURS[tier])
            symbols.append("x" if disrupted else "circle")
            texts.append(
                f"<b>{agent.label}</b><br>"
                f"Tier: {tier}<br>"
                f"Capacity: {agent.state.capacity:.2f}<br>"
                f"Disrupted: {disrupted}<br>"
                f"ESG: {agent.state.esg_score:.2f}<br>"
                f"Geo Risk: {agent.state.geo_risk:.2f}<br>"
                f"Visibility: {vis:.2f}<br>"
                f"Cost incurred: ${agent.total_cost_incurred:,.0f}"
            )

        node_traces.append(go.Scatter(
            x=x_vals, y=y_vals,
            mode="markers+text",
            marker=dict(size=sizes, color=colours,
                        line=dict(width=2, color="white"),
                        symbol=symbols),
            text=[model.get_agent(uid).label for uid in ids
                  if model.get_agent(uid) is not None and uid in pos],
            textposition="top center",
            textfont=dict(size=9, color="#2C3E50"),
            hovertext=texts,
            hoverinfo="text",
            name=TIER_LABELS[tier],
            legendgroup=f"tier{tier}",
        ))

    # --- Tier labels on left axis ---
    annotations = []
    tier_y = {0: 0.85, 1: 0.55, 2: 0.28, 3: 0.02}
    for tier, y_frac in tier_y.items():
        annotations.append(dict(
            x=-0.08, y=y_frac, xref="paper", yref="paper",
            text=f"<b>{TIER_LABELS[tier]}</b>",
            showarrow=False,
            font=dict(size=12, color=TIER_COLOURS[tier]),
            xanchor="right",
        ))

    fig = go.Figure(data=edge_traces + node_traces)
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#2C3E50"), x=0.5),
        showlegend=True,
        legend=dict(title="Tier", x=1.01, y=1),
        hovermode="closest",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#F8F9FA",
        paper_bgcolor="white",
        margin=dict(l=80, r=120, t=60, b=40),
        annotations=annotations,
        height=600,
    )
    return fig


def _hierarchical_layout(G, model) -> dict:
    """Place nodes in horizontal tiers."""
    pos = {}
    tier_groups = {
        0: model.oem_ids,
        1: model.tier1_ids,
        2: model.tier2_ids,
        3: model.tier3_ids,
    }
    y_positions = {0: 0.85, 1: 0.57, 2: 0.28, 3: 0.0}

    for tier, ids in tier_groups.items():
        n = len(ids)
        if n == 0:
            continue
        xs = np.linspace(0.05, 0.95, n)
        for i, uid in enumerate(ids):
            pos[uid] = (xs[i], y_positions[tier])

    return pos


# ---------------------------------------------------------------------------
# 2. Three-phase resilience curve (Seaborn / Matplotlib)
# ---------------------------------------------------------------------------

def resilience_curve(step_df: pd.DataFrame,
                     resilience_metrics: dict,
                     figsize=(12, 5)) -> plt.Figure:
    """
    Plot Q(t) performance curve with three-phase annotations.
    Mirrors the resilience figure style from Ding et al. (IJPE 2026).
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # --- Left: Q(t) with phase shading ---
    ax = axes[0]
    steps = step_df["step"].values
    Q = step_df["Q_t"].values

    t0 = resilience_metrics.get("t0")
    t1 = resilience_metrics.get("t1")
    t2 = resilience_metrics.get("t2")

    # Phase shading
    if t0 is not None:
        ax.axvspan(0, t0, alpha=0.15, color=PHASE_COLOURS["pre_disruption"],
                   label="Pre-disruption")
        t1_end = t1 if t1 else (t0 + 3)
        ax.axvspan(t0, t1_end, alpha=0.25, color=PHASE_COLOURS["absorption"],
                   label="Phase I: Absorption")
        t2_start = t1_end
        t2_end = t2 if t2 else (t2_start + 3)
        ax.axvspan(t2_start, min(t2_end, steps[-1]), alpha=0.25,
                   color=PHASE_COLOURS["degradation"], label="Phase II: Degradation")
        if t2 and t2 < steps[-1]:
            ax.axvspan(t2, steps[-1], alpha=0.2, color=PHASE_COLOURS["recovery"],
                       label="Phase III: Recovery")

    # Q(t) line
    ax.plot(steps, Q, color="#1A252F", linewidth=2.2, label="Q(t) — Performance")
    ax.axhline(y=resilience_metrics.get("Q0", 1.0), color="#2471A3",
               linestyle="--", linewidth=1.2, alpha=0.7, label=f"Q₀ = {resilience_metrics.get('Q0', 1.0):.3f}")
    ax.axhline(y=resilience_metrics.get("Q_min", 0.5), color="#C0392B",
               linestyle=":", linewidth=1.2, alpha=0.7, label=f"Q_min = {resilience_metrics.get('Q_min', 0.5):.3f}")

    # Disruption onset marker
    if t0 is not None:
        ax.axvline(x=t0, color="#C0392B", linewidth=1.5, linestyle="-.", alpha=0.8)
        ax.annotate("Disruption\nonset", xy=(t0, Q[t0] if t0 < len(Q) else 0.8),
                    xytext=(t0 + 1, Q[t0] * 0.9 if t0 < len(Q) else 0.7),
                    fontsize=8, color="#C0392B",
                    arrowprops=dict(arrowstyle="->", color="#C0392B"))

    ax.set_xlabel("Simulation Step", fontsize=11)
    ax.set_ylabel("Network Performance Q(t)", fontsize=11)
    ax.set_title("Three-Phase Resilience Model", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8, loc="lower right")

    # --- Right: Resilience metrics bar chart ---
    ax2 = axes[1]
    metrics = {
        "R_total\n(Overall)": resilience_metrics.get("R_total", 0),
        "R_absorption\n(Phase I)": resilience_metrics.get("R_absorption", 0),
        "R_degradation\n(Phase II)": resilience_metrics.get("R_degradation", 0),
        "R_recovery\n(Phase III)": resilience_metrics.get("R_recovery", 0),
    }
    colours_bar = [PHASE_COLOURS["absorption"],
                   PHASE_COLOURS["absorption"],
                   PHASE_COLOURS["degradation"],
                   PHASE_COLOURS["recovery"]]
    bar_colours = ["#2C3E50", "#E74C3C", "#E67E22", "#27AE60"]

    bars = ax2.barh(list(metrics.keys()), list(metrics.values()),
                    color=bar_colours, edgecolor="white", height=0.55)
    for bar, val in zip(bars, metrics.values()):
        ax2.text(min(val + 0.02, 1.02), bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=10, fontweight="bold",
                 color="#2C3E50")

    ax2.set_xlim(0, 1.2)
    ax2.set_xlabel("Resilience Score", fontsize=11)
    ax2.set_title("Resilience Decomposition\n(Ding et al. 3-Phase Model)", fontsize=12,
                  fontweight="bold")
    ax2.axvline(x=1.0, color="grey", linewidth=0.8, linestyle="--", alpha=0.5)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Visibility heatmap — OEM belief over tier-3 nodes
# ---------------------------------------------------------------------------

def visibility_heatmap(model, figsize=(12, 4)) -> plt.Figure:
    """
    Heatmap of OEM agent(s) visibility Ψ^n_{v_j}(t) over all tier-3 nodes.
    Rows = OEM agents. Columns = tier-3 supplier nodes.
    """
    oem_labels = []
    t3_labels = [model.get_agent(t3).label for t3 in model.tier3_ids]
    vis_matrix = []

    for oem_id in model.oem_ids:
        oem = model.get_agent(oem_id)
        oem_labels.append(oem.label)
        row = [oem.node_visibility.get(t3, 0.0) for t3 in model.tier3_ids]
        vis_matrix.append(row)

    df_vis = pd.DataFrame(vis_matrix, index=oem_labels, columns=t3_labels)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(df_vis, ax=ax, cmap="YlOrRd", vmin=0, vmax=1,
                annot=True, fmt=".2f", linewidths=0.5,
                cbar_kws={"label": "Ψ³ Node Visibility", "shrink": 0.8},
                annot_kws={"size": 8})

    ax.set_title("Tier-3 Visibility Heatmap — OEM Belief States Ψ³(t)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Tier-3 Supplier Nodes", fontsize=10)
    ax.set_ylabel("OEM Agents", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=9)

    # Add red border around disrupted nodes
    for j, t3_id in enumerate(model.tier3_ids):
        agent = model.get_agent(t3_id)
        if agent and agent.state.disrupted:
            ax.add_patch(plt.Rectangle((j, 0), 1, len(model.oem_ids),
                                        fill=False, edgecolor="#C0392B",
                                        linewidth=2.5, zorder=5))

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Cost breakdown per action per tier (Seaborn)
# ---------------------------------------------------------------------------

def cost_breakdown(model, figsize=(13, 5)) -> plt.Figure:
    """
    Stacked bar chart of total costs per action type, broken down by tier.
    """
    from collections import defaultdict
    cost_data = defaultdict(lambda: defaultdict(float))

    for uid, agent in model._agent_map.items():
        tier_label = TIER_LABELS[agent.tier]
        for entry in agent.cost_ledger:
            action = entry.get("action", "Unknown")
            cost = entry.get("cost", 0.0)
            cost_data[action][tier_label] += cost

    rows = []
    for action, tier_costs in cost_data.items():
        for tier, cost in tier_costs.items():
            rows.append({"Action": action, "Tier": tier, "Cost_USD": cost})

    if not rows:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No cost data yet — run more steps",
                ha="center", va="center", transform=ax.transAxes)
        return fig

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="Action", columns="Tier",
                           values="Cost_USD", aggfunc="sum", fill_value=0)

    tier_order = ["OEM", "Tier-1", "Tier-2", "Tier-3"]
    cols_present = [c for c in tier_order if c in pivot.columns]
    pivot = pivot[cols_present]

    tier_plot_colours = {"OEM": TIER_COLOURS[0], "Tier-1": TIER_COLOURS[1],
                         "Tier-2": TIER_COLOURS[2], "Tier-3": TIER_COLOURS[3]}
    plot_colours = [tier_plot_colours.get(c, "#888") for c in cols_present]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Stacked bar
    ax = axes[0]
    pivot.plot(kind="bar", stacked=True, ax=ax,
               color=plot_colours, edgecolor="white", width=0.65)
    ax.set_title("Total Cost by Action and Tier", fontsize=12, fontweight="bold")
    ax.set_xlabel("Action", fontsize=10)
    ax.set_ylabel("Total Cost (USD)", fontsize=10)
    ax.tick_params(axis="x", rotation=35, labelsize=9)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K" if x < 1e6 else f"${x/1e6:.1f}M"))
    ax.legend(title="Tier", fontsize=8, title_fontsize=9)

    # Action cost proportions — pie
    ax2 = axes[1]
    action_totals = pivot.sum(axis=1).sort_values(ascending=False)
    action_colours = [ACTION_COLOURS.get(a, "#888") for a in action_totals.index]
    wedges, texts, autotexts = ax2.pie(
        action_totals.values,
        labels=action_totals.index,
        colors=action_colours,
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.82,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
    )
    for t in texts:
        t.set_fontsize(8)
    for at in autotexts:
        at.set_fontsize(7)
    ax2.set_title("Cost Distribution by Action Type", fontsize=12, fontweight="bold")

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Action distribution — frequency by agent type (Seaborn)
# ---------------------------------------------------------------------------

def action_distribution(model, figsize=(12, 4)) -> plt.Figure:
    """
    Count plot of action frequencies per tier across the simulation.
    """
    rows = []
    for uid, agent in model._agent_map.items():
        for entry in agent.action_history:
            rows.append({
                "Action": entry["action"],
                "Tier": TIER_LABELS[agent.tier],
                "step": entry["step"],
            })

    if not rows:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No action data yet", ha="center", va="center",
                transform=ax.transAxes)
        return fig

    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Action frequency by tier
    ax = axes[0]
    action_order = list(ACTION_COLOURS.keys())
    present_actions = [a for a in action_order if a in df["Action"].unique()]
    tier_order = ["OEM", "Tier-1", "Tier-2", "Tier-3"]

    ct = df.groupby(["Tier", "Action"]).size().reset_index(name="Count")
    ct = ct[ct["Action"].isin(present_actions)]

    pivot_ct = ct.pivot_table(index="Action", columns="Tier",
                               values="Count", fill_value=0)
    cols_present = [c for c in tier_order if c in pivot_ct.columns]
    pivot_ct = pivot_ct[cols_present]

    pivot_ct.plot(kind="bar", ax=ax,
                  color=[TIER_COLOURS[i] for i, c in enumerate(tier_order)
                         if c in cols_present],
                  edgecolor="white", width=0.7)
    ax.set_title("Action Frequency by Tier", fontsize=12, fontweight="bold")
    ax.set_xlabel("Action", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.tick_params(axis="x", rotation=35, labelsize=9)
    ax.legend(title="Tier", fontsize=8)

    # Visibility evolution over time
    ax2 = axes[1]
    if "step" in df.columns:
        step_df = pd.DataFrame(model.step_data)
        if not step_df.empty and "Psi3" in step_df.columns:
            ax2.plot(step_df["step"], step_df["Psi3"],
                     color=TIER_COLOURS[3], linewidth=2.2, label="Ψ³ (Tier-3 Visibility)")
            ax2.fill_between(step_df["step"], 0, step_df["Psi3"],
                             color=TIER_COLOURS[3], alpha=0.15)
            if "disruption_active" in step_df.columns:
                disrupt_start = step_df[step_df["disruption_active"]]["step"].min()
                if not pd.isna(disrupt_start):
                    ax2.axvline(x=disrupt_start, color="#C0392B",
                                linestyle="--", linewidth=1.5, alpha=0.8,
                                label="Disruption onset")
    ax2.set_title("Collective Tier-3 Visibility Ψ³(t) Over Time",
                  fontsize=12, fontweight="bold")
    ax2.set_xlabel("Simulation Step", fontsize=10)
    ax2.set_ylabel("Ψ³ — Collective Visibility", fontsize=10)
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Full dashboard (all panels)
# ---------------------------------------------------------------------------

def full_dashboard(model, step_df: pd.DataFrame,
                   resilience_metrics: dict,
                   figsize=(18, 14)) -> plt.Figure:
    """
    Combined dashboard with all key panels arranged in a 2×3 grid.
    """
    fig = plt.figure(figsize=figsize)
    fig.suptitle("RAVEN — Supply Chain Visibility Framework Dashboard",
                 fontsize=15, fontweight="bold", y=0.98, color="#1A252F")

    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

    # --- Panel 1: Q(t) resilience curve (row 0, cols 0-1) ---
    ax1 = fig.add_subplot(gs[0, :2])
    steps = step_df["step"].values
    Q = step_df["Q_t"].values
    t0 = resilience_metrics.get("t0")
    t1 = resilience_metrics.get("t1")
    t2 = resilience_metrics.get("t2")

    if t0 is not None:
        ax1.axvspan(0, t0, alpha=0.12, color=PHASE_COLOURS["pre_disruption"])
        t1e = t1 if t1 else t0 + 3
        ax1.axvspan(t0, t1e, alpha=0.25, color=PHASE_COLOURS["absorption"])
        t2s = t1e
        t2e = t2 if t2 else t2s + 3
        ax1.axvspan(t2s, min(t2e, steps[-1]), alpha=0.25, color=PHASE_COLOURS["degradation"])
        if t2 and t2 < steps[-1]:
            ax1.axvspan(t2, steps[-1], alpha=0.2, color=PHASE_COLOURS["recovery"])

    ax1.plot(steps, Q, color="#1A252F", lw=2.2, zorder=5)
    ax1.axhline(resilience_metrics.get("Q0", 1.0), color="#2471A3",
                ls="--", lw=1.2, alpha=0.7, label=f"Q₀={resilience_metrics.get('Q0',1):.3f}")
    ax1.axhline(resilience_metrics.get("Q_min", 0.5), color="#C0392B",
                ls=":", lw=1.2, alpha=0.7, label=f"Q_min={resilience_metrics.get('Q_min',0):.3f}")
    if t0:
        ax1.axvline(t0, color="#C0392B", lw=1.5, ls="-.", alpha=0.7)

    legend_patches = [
        mpatches.Patch(color=PHASE_COLOURS["pre_disruption"], alpha=0.5, label="Pre-disruption"),
        mpatches.Patch(color=PHASE_COLOURS["absorption"], alpha=0.6, label="Phase I: Absorption"),
        mpatches.Patch(color=PHASE_COLOURS["degradation"], alpha=0.6, label="Phase II: Degradation"),
        mpatches.Patch(color=PHASE_COLOURS["recovery"], alpha=0.5, label="Phase III: Recovery"),
    ]
    ax1.legend(handles=legend_patches, fontsize=7.5, loc="lower right", ncol=2)
    ax1.set_title("Network Performance Q(t) — Three-Phase Resilience", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Q(t)", fontsize=9)
    ax1.set_xlabel("Step", fontsize=9)
    ax1.set_ylim(0, 1.12)

    # --- Panel 2: Resilience metrics (row 0, col 2) ---
    ax2 = fig.add_subplot(gs[0, 2])
    metrics = {
        "R_total": resilience_metrics.get("R_total", 0),
        "R_absorption": resilience_metrics.get("R_absorption", 0),
        "R_degradation": resilience_metrics.get("R_degradation", 0),
        "R_recovery": resilience_metrics.get("R_recovery", 0),
    }
    bar_cols = ["#2C3E50", "#E74C3C", "#E67E22", "#27AE60"]
    bars = ax2.barh(list(metrics.keys()), list(metrics.values()),
                    color=bar_cols, edgecolor="white", height=0.55)
    for bar, val in zip(bars, metrics.values()):
        ax2.text(min(val + 0.02, 1.05), bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, 1.2)
    ax2.axvline(1.0, color="grey", lw=0.8, ls="--", alpha=0.5)
    ax2.set_title("Resilience\nDecomposition", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Score", fontsize=8)
    ax2.tick_params(labelsize=8)

    # --- Panel 3: Visibility Ψ³(t) over time (row 1, cols 0-1) ---
    ax3 = fig.add_subplot(gs[1, :2])
    if "Psi3" in step_df.columns:
        ax3.plot(step_df["step"], step_df["Psi3"],
                 color=TIER_COLOURS[3], lw=2.2, label="Ψ³ (Tier-3 Visibility)")
        ax3.fill_between(step_df["step"], 0, step_df["Psi3"],
                         color=TIER_COLOURS[3], alpha=0.15)
        if t0:
            ax3.axvline(t0, color="#C0392B", ls="--", lw=1.4, alpha=0.7,
                        label="Disruption onset")
    ax3.set_title("Collective Tier-3 Visibility Ψ³(t)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Ψ³", fontsize=9)
    ax3.set_xlabel("Step", fontsize=9)
    ax3.set_ylim(0, 1.05)
    ax3.legend(fontsize=8)

    # --- Panel 4: Cost accumulation (row 1, col 2) ---
    ax4 = fig.add_subplot(gs[1, 2])
    if "total_cost_usd" in step_df.columns:
        ax4.plot(step_df["step"], step_df["total_cost_usd"] / 1e3,
                 color="#D68910", lw=2.0)
        ax4.fill_between(step_df["step"], 0, step_df["total_cost_usd"] / 1e3,
                         color="#D68910", alpha=0.15)
    ax4.set_title("Cumulative\nCost ($K)", fontsize=10, fontweight="bold")
    ax4.set_ylabel("Cost ($K)", fontsize=8)
    ax4.set_xlabel("Step", fontsize=8)
    ax4.tick_params(labelsize=8)

    # --- Panel 5: Agent summary scatter (row 2, cols 0-1) ---
    ax5 = fig.add_subplot(gs[2, :2])
    agent_df = model.get_agent_summary()
    for tier in range(4):
        sub = agent_df[agent_df["tier"] == tier]
        if sub.empty:
            continue
        ax5.scatter(sub["visibility_score"], sub["total_cost_usd"] / 1e3,
                    c=TIER_COLOURS[tier], s=80 + sub["fin_distress"] * 200,
                    alpha=0.75, label=TIER_LABELS[tier], edgecolors="white",
                    linewidths=0.8, zorder=4)
        for _, row in sub.iterrows():
            ax5.annotate(row["label"],
                         (row["visibility_score"], row["total_cost_usd"] / 1e3),
                         fontsize=6.5, ha="left", va="bottom",
                         xytext=(3, 3), textcoords="offset points", color="#444")
    ax5.set_xlabel("Agent Visibility Score", fontsize=9)
    ax5.set_ylabel("Total Cost Incurred ($K)", fontsize=9)
    ax5.set_title("Agent Visibility vs Cost (size ∝ financial distress risk)",
                  fontsize=10, fontweight="bold")
    ax5.legend(fontsize=8, loc="upper left")

    # --- Panel 6: Conceal events over time (row 2, col 2) ---
    ax6 = fig.add_subplot(gs[2, 2])
    if "conceal_events" in step_df.columns and step_df["conceal_events"].max() > 0:
        ax6.bar(step_df["step"], step_df["conceal_events"].diff().fillna(0).clip(0),
                color="#C0392B", alpha=0.7, width=0.8, label="New Conceal events")
        ax6.plot(step_df["step"], step_df["conceal_events"],
                 color="#922B21", lw=1.5, linestyle="--", label="Cumulative")
        ax6.legend(fontsize=7)
    else:
        ax6.text(0.5, 0.5, "No Conceal\nevents recorded",
                 ha="center", va="center", transform=ax6.transAxes, fontsize=9,
                 color="#888")
    ax6.set_title("Conceal Action\nDetection Events", fontsize=10, fontweight="bold")
    ax6.set_xlabel("Step", fontsize=8)
    ax6.set_ylabel("Events", fontsize=8)
    ax6.tick_params(labelsize=8)

    return fig