"""
costs.py
--------
Industrially-calibrated cost functions for RAVEN visibility action space.

All costs in USD. Calibrated to semiconductor industry benchmarks.

Action space: {Elicit, Forecast, Observe, Disclose, Conceal,
               Defer, AlternateSource, AlternateOffering}

Cost components map to real budget lines:
  - Staff time (analyst, procurement, legal)
  - Vendor data (LSEG/Bloomberg)
  - Relationship capital (trust erosion, NDA exposure)
  - Operational overhead (travel, audit, qualification)
  - Risk exposure (legal liability, reputational damage)
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ActionCosts:
    """
    Base cost parameters per action per tier.
    Tier 0 = OEM, 1 = Tier-1, 2 = Tier-2, 3 = Tier-3
    """

    # Elicit: formal supplier disclosure request
    ELICIT_BASE = {0: 8_000, 1: 5_000, 2: 3_500, 3: 1_500}
    ELICIT_LEGAL = {0: 12_000, 1: 8_000, 2: 4_000, 3: 2_000}
    ELICIT_DELAY_PER_DAY = {0: 800, 1: 600, 2: 450, 3: 300}

    # Forecast: internal analytics exercise
    FORECAST_ANALYST = {0: 4_000, 1: 2_500, 2: 1_500, 3: 600}
    FORECAST_DATA_QUERY = {0: 1_500, 1: 800, 2: 200, 3: 50}
    FORECAST_ERROR_RISK_PER_ORDER_PCT = 0.03  # 3% of order value if wrong

    # Observe: passive external signal monitoring
    OBSERVE_LSEG_ANNUAL = 55_000  # enterprise licence, amortised
    OBSERVE_BLOOMBERG_ANNUAL = 24_000  # per seat
    OBSERVE_ANALYST_PER_HOUR = {0: 60, 1: 45, 2: 35, 3: 20}
    OBSERVE_HOURS_PER_NODE = 0.5  # analyst time per node per day

    # Disclose: voluntary information sharing
    DISCLOSE_LEGAL_REVIEW = {0: 20_000, 1: 12_000, 2: 8_000, 3: 3_000}
    DISCLOSE_STRATEGIC_LOSS_PCT = 0.05  # 5% of contract value lost asymmetry
    DISCLOSE_NDA_BREACH_RISK = {0: 50_000, 1: 35_000, 2: 20_000, 3: 8_000}

    # Conceal: strategic deception
    CONCEAL_MAINTENANCE_PER_STEP = {0: 2_000, 1: 1_500, 2: 1_000, 3: 500}
    CONCEAL_DETECTION_PENALTY = {
        0: 5_000_000,   # OEM: SEC/regulatory exposure
        1: 1_000_000,   # T1: contract termination
        2: 300_000,     # T2: qualification removal
        3: 80_000,      # T3: approved vendor delisting
    }
    CONCEAL_PR_LEGAL = {0: 300_000, 1: 80_000, 2: 30_000, 3: 10_000}

    # Defer: zero direct cost, non-zero opportunity cost
    DEFER_MISSED_DISRUPTION_BASE = {0: 2_000_000, 1: 500_000, 2: 100_000, 3: 20_000}

    # Alternate Sourcing: identify and validate backup supplier
    ALT_SOURCE_SEARCH = {0: 50_000, 1: 20_000, 2: 10_000, 3: 5_000}
    ALT_SOURCE_QUALIFICATION = {0: 500_000, 1: 100_000, 2: 30_000, 3: 8_000}
    ALT_SOURCE_LEGAL = {0: 30_000, 1: 15_000, 2: 7_000, 3: 3_000}

    # Alternate Offering: signal substitute product downstream
    ALT_OFFERING_ENGINEERING = {0: 0, 1: 50_000, 2: 20_000, 3: 8_000}
    ALT_OFFERING_CANNIB_PCT = 0.10   # 10% revenue cannibalization risk
    ALT_OFFERING_MARGIN_SACRIFICE = 0.10   # margin concession to customer


def compute_action_cost(action: str, tier: int, **kwargs) -> float:
    """
    Compute the full cost of an action for a given tier agent.

    Parameters
    ----------
    action : str  — action name from action space
    tier   : int  — agent tier (0=OEM, 1=T1, 2=T2, 3=T3)
    **kwargs      — action-specific parameters

    Returns
    -------
    float — total cost in USD
    """
    c = ActionCosts()

    # ------------------------------------------------------------------
    # ELICIT — formal upstream supplier disclosure request
    # C_elicit = C_base * (1/(1+rel)) + C_legal * I[restricted] + C_delay * E[τ]
    # ------------------------------------------------------------------
    if action == "Elicit":
        rel_strength = kwargs.get("rel_strength", 0.5)          # ρ^rel ∈ [0,1]
        restricted_geo = kwargs.get("restricted_geo", False)    # I[restricted]
        expected_delay_days = kwargs.get("expected_delay_days", 10)

        base = c.ELICIT_BASE[tier] * (1 / (1 + rel_strength))
        legal = c.ELICIT_LEGAL[tier] * (1.5 if restricted_geo else 1.0)
        delay = c.ELICIT_DELAY_PER_DAY[tier] * expected_delay_days
        return round(base + legal + delay, 2)

    # ------------------------------------------------------------------
    # FORECAST — internal analytics on historical order/delivery data
    # C_forecast = C_analyst * h^1.5 + C_data * (1 - ρ^LSEG) + C_stale * decay
    # ------------------------------------------------------------------
    elif action == "Forecast":
        horizon = kwargs.get("horizon", 3)
        staleness = kwargs.get("staleness", 0)
        lseg_coverage = kwargs.get("lseg_coverage", 0.5)

        analyst = c.FORECAST_ANALYST[tier] * (horizon ** 1.2)
        data = c.FORECAST_DATA_QUERY[tier] * (1 - lseg_coverage)
        decay_cost = 200 * staleness * (1.3 ** (staleness / 10))  # exponential staleness
        return round(analyst + data + decay_cost, 2)

    # ------------------------------------------------------------------
    # OBSERVE — passive external LSEG/Bloomberg signal monitoring
    # C_observe ≈ 0 for OEM/T1 (sunk licence), higher for T2/T3
    # ------------------------------------------------------------------
    elif action == "Observe":
        lseg_coverage = kwargs.get("lseg_coverage", 0.5)
        nodes_in_network = kwargs.get("nodes_in_network", 100)

        if tier <= 1:
            # Sunk licence cost amortised per node per day
            daily_licence = (c.OBSERVE_LSEG_ANNUAL + c.OBSERVE_BLOOMBERG_ANNUAL) / (365 * nodes_in_network)
            analyst = c.OBSERVE_ANALYST_PER_HOUR[tier] * c.OBSERVE_HOURS_PER_NODE
            return round(daily_licence + analyst * (1 - lseg_coverage * 0.5), 2)
        else:
            # T2/T3: no licence — manual monitoring
            manual_cost = c.OBSERVE_ANALYST_PER_HOUR[tier] * c.OBSERVE_HOURS_PER_NODE * 2
            tool_cost = 500 * (1 - lseg_coverage)  # cheaper trade press tools
            return round(manual_cost + tool_cost, 2)

    # ------------------------------------------------------------------
    # DISCLOSE — voluntary information sharing with another agent
    # C_disclose = C_legal + C_strategic_loss + C_NDA_risk
    # ------------------------------------------------------------------
    elif action == "Disclose":
        contract_value = kwargs.get("contract_value", 1_000_000)
        strategic_mult = kwargs.get("strategic_mult", 1.0)
        nda_active = kwargs.get("nda_active", True)

        legal = c.DISCLOSE_LEGAL_REVIEW[tier]
        strategic_loss = contract_value * c.DISCLOSE_STRATEGIC_LOSS_PCT * strategic_mult
        nda_risk = c.DISCLOSE_NDA_BREACH_RISK[tier] * 0.15 if nda_active else 0
        return round(legal + strategic_loss + nda_risk, 2)

    # ------------------------------------------------------------------
    # CONCEAL — strategic deception; send distorted signal
    # C_conceal = C_maintenance + P(detect) * C_penalty + C_legal_exposure
    # ------------------------------------------------------------------
    elif action == "Conceal":
        esg_gov = kwargs.get("esg_gov", 0.6)               # governance pillar score
        collective_vis = kwargs.get("collective_visibility", 0.3)  # Ψ³(t)

        # Detection probability increases with collective visibility
        detection_prob = 1 - np.exp(-0.4 * collective_vis * (1 - esg_gov))
        maintenance = c.CONCEAL_MAINTENANCE_PER_STEP[tier]
        expected_penalty = detection_prob * c.CONCEAL_DETECTION_PENALTY[tier]
        legal_exposure = detection_prob * c.CONCEAL_PR_LEGAL[tier] * 0.1
        return round(maintenance + expected_penalty + legal_exposure, 2)

    elif action == "Conceal_Detection":
        esg_gov = kwargs.get("esg_gov", 0.6)
        contract_value = kwargs.get("contract_value", 500_000)
        penalty = c.CONCEAL_DETECTION_PENALTY[tier]
        pr_legal = c.CONCEAL_PR_LEGAL[tier]
        revenue_loss = contract_value * 0.25  # 25% revenue loss on detection
        return round(penalty + pr_legal + revenue_loss, 2)

    # ------------------------------------------------------------------
    # DEFER — skip observation; zero direct cost, opportunity cost only
    # C_defer_opp = BOM_weight * disruption_prob * base_missed_cost
    # ------------------------------------------------------------------
    elif action == "Defer":
        disruption_prob = kwargs.get("disruption_prob", 0.1)
        bom_weight = kwargs.get("bom_weight", 0.5)

        opp_cost = (disruption_prob * bom_weight *
                    c.DEFER_MISSED_DISRUPTION_BASE[tier])
        return round(opp_cost, 2)

    # ------------------------------------------------------------------
    # ALTERNATE SOURCING — identify and validate backup upstream supplier
    # C_alt_source = C_search * (1/|A(v_j)|) + C_qual + C_legal + C_geo
    # ------------------------------------------------------------------
    elif action == "AlternateSource":
        concentration = kwargs.get("concentration", 0.5)   # 1 = monopoly, 0 = many
        restricted_geo = kwargs.get("restricted_geo", False)

        # Fewer alternatives = more expensive to find one
        search = c.ALT_SOURCE_SEARCH[tier] * (1 + 2 * concentration)
        qual = c.ALT_SOURCE_QUALIFICATION[tier]
        legal = c.ALT_SOURCE_LEGAL[tier] * (1.5 if restricted_geo else 1.0)
        return round(search + qual + legal, 2)

    # ------------------------------------------------------------------
    # ALTERNATE OFFERING — signal substitute product to downstream customer
    # C_alt_offer = C_engineering + C_cannibalization + C_margin_sacrifice
    # ------------------------------------------------------------------
    elif action == "AlternateOffering":
        product_revenue = kwargs.get("product_revenue", 500_000)
        margin = kwargs.get("margin", 0.2)  # 20% margin

        engineering = c.ALT_OFFERING_ENGINEERING[tier]
        cannib = product_revenue * c.ALT_OFFERING_CANNIB_PCT
        margin_sac = product_revenue * margin * c.ALT_OFFERING_MARGIN_SACRIFICE
        return round(engineering + cannib + margin_sac, 2)

    else:
        return 0.0


def cost_summary_table() -> dict:
    """
    Return a summary dictionary of representative costs per action per tier.
    Used for display and reporting.
    """
    summary = {}
    actions = {
        "Elicit":           {"rel_strength": 0.4},
        "Forecast":         {"horizon": 3, "staleness": 5},
        "Observe":          {"lseg_coverage": 0.6, "nodes_in_network": 100},
        "Disclose":         {"contract_value": 2_000_000, "strategic_mult": 1.0},
        "Conceal":          {"esg_gov": 0.6, "collective_visibility": 0.3},
        "Defer":            {"disruption_prob": 0.15, "bom_weight": 0.5},
        "AlternateSource":  {"concentration": 0.5},
        "AlternateOffering":{"product_revenue": 500_000},
    }
    for action, params in actions.items():
        summary[action] = {
            f"Tier-{t}": compute_action_cost(action, t, **params)
            for t in range(4)
        }
    return summary