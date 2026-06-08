"""
agents.py
---------
Supply Chain Visibility Framework — Agent Definitions
Based on Dec-POMDP formulation from RAVEN framework.

Agent types: OEM, Tier1Supplier, Tier2Supplier, Tier3Supplier
Action space: {Elicit, Forecast, Observe, Disclose, Conceal, Defer,
               AlternateSource, AlternateOffering}
"""

import mesa
import numpy as np
import random
from dataclasses import dataclass, field
from typing import Optional
from costs import ActionCosts, compute_action_cost


# ---------------------------------------------------------------------------
# Agent state dataclass
# ---------------------------------------------------------------------------

@dataclass
class NodeState:
    """True operational state of a supply chain node (hidden from other agents)."""
    capacity: float = 1.0          # κ_i ∈ [0,1]
    disrupted: bool = False        # d_i(t)
    disruption_severity: float = 0.0
    financial_distress: float = 0.0   # φ_i — Altman Z proxy
    esg_score: float = 0.8            # ρ^ESG_i ∈ [0,1]
    geo_risk: float = 0.2             # ζ_i — geopolitical risk
    lead_time: float = 14.0           # μ_i in days
    commodity_exposure: float = 0.3   # η_i


# ---------------------------------------------------------------------------
# Belief state — what an agent believes about a node
# ---------------------------------------------------------------------------

@dataclass
class BeliefState:
    """Agent n's belief about node j — b^n(s_{v_j})"""
    existence_prob: float = 0.5    # P(node exists in true network)
    disruption_prob: float = 0.1   # P(d_j = 1 | belief)
    capacity_estimate: float = 0.8
    entropy: float = 1.0           # H[b^n(s_{v_j})] — uncertainty
    last_updated: int = 0          # time step of last update
    times_observed: int = 0


# ---------------------------------------------------------------------------
# Base supply chain agent
# ---------------------------------------------------------------------------

class SCAgent(mesa.Agent):
    """
    Base class for all supply chain agents.
    Holds: true NodeState, belief dict over neighbours, 
           action history, cost ledger, visibility score.
    """

    TIER: int = -1  # override in subclasses

    def __init__(self, unique_id, model, tier: int, label: str = ""):
        super().__init__(model)
        self.unique_id = unique_id   # store manually for backward compat
        self.tier = tier
        self.label = label or f"T{tier}-{unique_id}"

        # --- True state (only accessible by simulation, not other agents) ---
        self.state = NodeState(
            capacity=random.uniform(0.7, 1.0),
            financial_distress=random.uniform(0.05, 0.35),
            esg_score=random.uniform(0.5, 0.95),
            geo_risk=random.uniform(0.1, 0.6),
            lead_time=random.uniform(7, 45),
            commodity_exposure=random.uniform(0.1, 0.7),
        )

        # --- Belief states over known neighbours {node_id: BeliefState} ---
        self.beliefs: dict[int, BeliefState] = {}

        # --- Action history and cost ledger ---
        self.action_history: list[dict] = []
        self.total_cost_incurred: float = 0.0
        self.cost_ledger: list[dict] = []

        # --- Visibility score Ψ^n_{v_j}(t) per neighbour ---
        self.node_visibility: dict[int, float] = {}

        # --- Current step action chosen ---
        self.current_action: Optional[str] = None
        self.current_action_target: Optional[int] = None

        # --- Cumulative regret tracking per action ---
        self.cumulative_regret: dict[str, float] = {
            "Elicit": 0.0,
            "Forecast": 0.0,
            "Observe": 0.0,
            "Disclose": 0.0,
            "Conceal": 0.0,
            "Defer": 0.0,
            "AlternateSource": 0.0,
            "AlternateOffering": 0.0,
        }

        # --- Disruption detection flags ---
        self.detected_disruptions: set[int] = set()
        self.missed_disruptions: set[int] = set()

    # -----------------------------------------------------------------------
    # Visibility computation: Ψ^n_{v_j}(t) = 1 − H[b^n(s_{v_j})] / H_max
    # -----------------------------------------------------------------------

    def compute_node_visibility(self, node_id: int) -> float:
        """Node-level visibility for agent n over node v_j."""
        if node_id not in self.beliefs:
            return 0.0
        b = self.beliefs[node_id]
        h_max = np.log2(4)  # 4 possible states: operational/stressed/disrupted/recovered
        vis = max(0.0, 1.0 - (b.entropy / h_max))
        return round(vis, 4)

    def collective_visibility(self) -> float:
        """Aggregate Ψ^n(t) = mean over all known nodes."""
        if not self.node_visibility:
            return 0.0
        return round(np.mean(list(self.node_visibility.values())), 4)

    # -----------------------------------------------------------------------
    # Belief update helpers
    # -----------------------------------------------------------------------

    def _update_belief(self, node_id: int, signal_quality: float,
                       disruption_signal: float, step: int):
        """Bayesian update of belief state from an observation signal."""
        if node_id not in self.beliefs:
            self.beliefs[node_id] = BeliefState()

        b = self.beliefs[node_id]
        # Update disruption probability via likelihood weighting
        likelihood = signal_quality  # LSEG coverage proxy
        b.disruption_prob = np.clip(
            b.disruption_prob * (1 - likelihood) + disruption_signal * likelihood,
            0.01, 0.99
        )
        # Entropy decreases as belief concentrates
        p = b.disruption_prob
        b.entropy = max(0.01, -(p * np.log2(p + 1e-9) + (1 - p) * np.log2(1 - p + 1e-9)))
        b.last_updated = step
        b.times_observed += 1
        b.capacity_estimate = np.clip(
            b.capacity_estimate - disruption_signal * 0.2, 0.1, 1.0
        )
        # Update visibility
        self.node_visibility[node_id] = self.compute_node_visibility(node_id)

    # -----------------------------------------------------------------------
    # Action implementations
    # -----------------------------------------------------------------------

    def action_elicit(self, target_id: int) -> dict:
        """
        Elicit(v_j): Request target agent to reveal its upstream suppliers.
        High information yield — discovers new tier-3 nodes.
        """
        cost = compute_action_cost("Elicit", self.tier,
                                   rel_strength=self.model.get_relationship_strength(
                                       self.unique_id, target_id))
        self.total_cost_incurred += cost

        # Signal quality depends on relationship strength
        rel = self.model.get_relationship_strength(self.unique_id, target_id)
        signal_quality = 0.4 + 0.5 * rel
        target_agent = self.model.get_agent(target_id)

        if target_agent is not None:
            # Receive noisy state of target
            noise = random.gauss(0, 0.1 * (1 - rel))
            disruption_signal = float(target_agent.state.disrupted) + noise
            disruption_signal = np.clip(disruption_signal, 0, 1)
            self._update_belief(target_id, signal_quality, disruption_signal,
                                self.model._steps)

            # Discover target's neighbours (new tier-3 nodes)
            new_nodes = self.model.reveal_neighbours(target_id, prob=rel)
            for nid in new_nodes:
                if nid not in self.beliefs:
                    self.beliefs[nid] = BeliefState(existence_prob=0.7, entropy=0.9)
                    self.node_visibility[nid] = self.compute_node_visibility(nid)

        return {"action": "Elicit", "target": target_id, "cost": cost,
                "signal_quality": round(signal_quality, 3)}

    def action_forecast(self, target_id: int, horizon: int = 3) -> dict:
        """
        Forecast(v_j, h): Use own historical data to infer target state.
        Cost scales with horizon and data staleness.
        """
        staleness = max(0, self.model._steps -
                        self.beliefs.get(target_id, BeliefState()).last_updated)
        cost = compute_action_cost("Forecast", self.tier, horizon=horizon,
                                   staleness=staleness)
        self.total_cost_incurred += cost

        # Forecast accuracy degrades with staleness and horizon
        accuracy = max(0.1, 0.9 * np.exp(-0.05 * staleness) / (1 + 0.1 * horizon))
        target_agent = self.model.get_agent(target_id)

        if target_agent is not None:
            disruption_signal = float(target_agent.state.disrupted)
            self._update_belief(target_id, accuracy, disruption_signal,
                                self.model._steps)

        return {"action": "Forecast", "target": target_id, "cost": cost,
                "accuracy": round(accuracy, 3), "horizon": horizon}

    def action_observe(self, target_id: int) -> dict:
        """
        Observe(v_j): Passively monitor external LSEG/Bloomberg signals.
        Near-free for OEM/T1. More expensive for T2/T3.
        """
        lseg_coverage = self.model.get_lseg_coverage(target_id)
        cost = compute_action_cost("Observe", self.tier,
                                   lseg_coverage=lseg_coverage)
        self.total_cost_incurred += cost

        target_agent = self.model.get_agent(target_id)
        if target_agent is not None:
            # ESG and financial signal observable
            signal_quality = lseg_coverage * 0.6
            disruption_signal = (target_agent.state.financial_distress * 0.4 +
                                 float(target_agent.state.disrupted) * 0.6)
            noise = random.gauss(0, 0.15 * (1 - lseg_coverage))
            self._update_belief(target_id, signal_quality,
                                np.clip(disruption_signal + noise, 0, 1),
                                self.model._steps)

        return {"action": "Observe", "target": target_id, "cost": cost,
                "lseg_coverage": round(lseg_coverage, 3)}

    def action_disclose(self, target_id: int, recipient_id: int) -> dict:
        """
        Disclose(o_t, m): Share private observation with another agent.
        Propagates belief upward. High strategic cost at T2.
        """
        strategic_cost_mult = {0: 0.3, 1: 0.6, 2: 1.0, 3: 0.4}  # by tier
        cost = compute_action_cost(
            "Disclose", self.tier,
            contract_value=self.model.get_contract_value(self.unique_id, recipient_id),
            strategic_mult=strategic_cost_mult.get(self.tier, 1.0))
        self.total_cost_incurred += cost

        recipient = self.model.get_agent(recipient_id)
        if recipient is not None and target_id in self.beliefs:
            # Transfer belief to recipient — collective visibility improves
            b = self.beliefs[target_id]
            if target_id not in recipient.beliefs:
                recipient.beliefs[target_id] = BeliefState()
            # Weighted update — trust-discounted
            trust = self.model.get_trust(self.unique_id, recipient_id)
            recipient._update_belief(
                target_id,
                signal_quality=trust * 0.8,
                disruption_signal=b.disruption_prob,
                step=self.model._steps
            )

        return {"action": "Disclose", "target": target_id,
                "recipient": recipient_id, "cost": cost}

    def action_conceal(self, target_id: int, recipient_id: int) -> dict:
        """
        Conceal(v_j, õ_t, m): Send distorted signal to misrepresent true state.
        Mixed-motive — reduces collective Ψ³. Cost dominated by detection risk.
        """
        esg_gov = self.state.esg_score
        cost = compute_action_cost("Conceal", self.tier,
                                   esg_gov=esg_gov,
                                   collective_visibility=self.model.collective_visibility_t3())
        self.total_cost_incurred += cost

        recipient = self.model.get_agent(recipient_id)
        if recipient is not None:
            # Send inverted / downplayed signal
            true_disruption = float(self.model.get_agent(target_id).state.disrupted
                                    if self.model.get_agent(target_id) else 0)
            # Distorted signal: conceal disruption (signal 0 when truth is 1)
            distorted = max(0.0, true_disruption - random.uniform(0.4, 0.8))
            if target_id not in recipient.beliefs:
                recipient.beliefs[target_id] = BeliefState()
            # Corrupt recipient's belief — Ψ³ decreases
            recipient._update_belief(target_id, 0.5, distorted,
                                     self.model._steps)
            # Detection check
            detection_prob = 1 - np.exp(
                -0.5 * abs(true_disruption - distorted) *
                self.model.collective_visibility_t3()
            )
            if random.random() < detection_prob:
                self.model.register_conceal_detected(self.unique_id, recipient_id)
                detection_penalty = compute_action_cost(
                    "Conceal_Detection", self.tier,
                    esg_gov=esg_gov,
                    contract_value=self.model.get_contract_value(
                        self.unique_id, recipient_id))
                cost += detection_penalty
                self.total_cost_incurred += detection_penalty  # base cost already added

        return {"action": "Conceal", "target": target_id,
                "recipient": recipient_id, "cost": cost}

    def action_defer(self, target_id: int) -> dict:
        """
        Defer(v_j): Skip observation. Zero direct cost, non-zero opportunity cost.
        """
        # Opportunity cost — disruption may go undetected
        disruption_prob = self.model.get_disruption_prob(target_id)
        bom_weight = self.model.get_bom_weight(target_id)
        opp_cost = compute_action_cost("Defer", self.tier,
                                        disruption_prob=disruption_prob,
                                        bom_weight=bom_weight)
        # Defer does not incur direct cost — only record opportunity cost
        return {"action": "Defer", "target": target_id,
                "direct_cost": 0.0, "opportunity_cost": round(opp_cost, 2)}

    def action_alternate_source(self, disrupted_id: int, alt_id: int) -> dict:
        """
        AlternateSource(v_j, v_k): Identify and validate alternative upstream supplier.
        Visibility action — maps alternatives, not an execution switch.
        """
        concentration = self.model.get_supply_concentration(disrupted_id)
        cost = compute_action_cost("AlternateSource", self.tier,
                                   concentration=concentration)
        self.total_cost_incurred += cost

        # New alternative node enters belief network
        if alt_id not in self.beliefs:
            self.beliefs[alt_id] = BeliefState(
                existence_prob=0.8, disruption_prob=0.1, entropy=0.6)
            self.node_visibility[alt_id] = self.compute_node_visibility(alt_id)

        return {"action": "AlternateSource", "disrupted": disrupted_id,
                "alternative": alt_id, "cost": cost}

    def action_alternate_offering(self, product_id: str,
                                   recipient_id: int) -> dict:
        """
        AlternateOffering(p_j, p_k): Signal substitute product to downstream customer.
        Demand-side visibility — updates customer's belief about supply flexibility.
        """
        cost = compute_action_cost("AlternateOffering", self.tier)
        self.total_cost_incurred += cost

        recipient = self.model.get_agent(recipient_id)
        if recipient is not None:
            # Recipient gains option visibility — reduces their disruption belief
            if self.unique_id in recipient.beliefs:
                b = recipient.beliefs[self.unique_id]
                b.disruption_prob = max(0.05, b.disruption_prob * 0.6)
                b.entropy = max(0.01, b.entropy * 0.7)
                recipient.node_visibility[self.unique_id] = \
                    recipient.compute_node_visibility(self.unique_id)

        return {"action": "AlternateOffering", "product": product_id,
                "recipient": recipient_id, "cost": cost}

    # -----------------------------------------------------------------------
    # Step — agents choose action each time step
    # -----------------------------------------------------------------------

    def step(self):
        """Default random policy — override with MARL algorithm later."""
        neighbours = self.model.get_neighbours(self.unique_id)
        if not neighbours:
            return

        target = random.choice(neighbours)
        action = self._choose_action(target)
        result = self._execute_action(action, target)

        self.action_history.append({
            "step": self.model._steps,
            "action": action,
            "target": target,
            "result": result,
        })
        self.cost_ledger.append({
            "step": self.model._steps,
            "action": action,
            "cost": result.get("cost", result.get("direct_cost", 0.0)),
        })

    def _choose_action(self, target: int) -> str:
        """Placeholder — replace with MARL policy."""
        vis = self.node_visibility.get(target, 0.0)
        # Heuristic: low visibility → Elicit; medium → Observe; high → Defer
        if vis < 0.3:
            return random.choice(["Elicit", "Observe", "Forecast"])
        elif vis < 0.7:
            return random.choice(["Observe", "Forecast", "Disclose"])
        else:
            return random.choice(["Defer", "Observe", "AlternateSource"])

    def _execute_action(self, action: str, target: int) -> dict:
        neighbours = self.model.get_neighbours(self.unique_id)
        upstream = self.model.get_upstream(self.unique_id)

        if action == "Elicit" and upstream:
            return self.action_elicit(random.choice(upstream) if upstream else target)
        elif action == "Forecast":
            return self.action_forecast(target)
        elif action == "Observe":
            return self.action_observe(target)
        elif action == "Disclose" and neighbours:
            recipient = random.choice([n for n in neighbours if n != target] or [target])
            return self.action_disclose(target, recipient)
        elif action == "Conceal" and neighbours:
            recipient = random.choice([n for n in neighbours if n != target] or [target])
            return self.action_conceal(target, recipient)
        elif action == "Defer":
            return self.action_defer(target)
        elif action == "AlternateSource":
            alt_candidates = self.model.get_alternate_sources(target)
            alt = random.choice(alt_candidates) if alt_candidates else target
            return self.action_alternate_source(target, alt)
        elif action == "AlternateOffering":
            downstream = self.model.get_downstream(self.unique_id)
            recipient = random.choice(downstream) if downstream else target
            return self.action_alternate_offering("component_A", recipient)
        else:
            return self.action_defer(target)


# ---------------------------------------------------------------------------
# Specialised agent subclasses — different action availability per tier
# ---------------------------------------------------------------------------

class OEMAgent(SCAgent):
    TIER = 0
    def __init__(self, uid, model):
        super().__init__(uid, model, tier=0, label=f"OEM-{uid}")
        self.state.financial_distress = random.uniform(0.01, 0.1)
        self.state.esg_score = random.uniform(0.75, 0.99)
        self.state.geo_risk = random.uniform(0.05, 0.2)


class Tier1Agent(SCAgent):
    TIER = 1
    def __init__(self, uid, model):
        super().__init__(uid, model, tier=1, label=f"T1-{uid}")
        self.state.financial_distress = random.uniform(0.05, 0.2)
        self.state.esg_score = random.uniform(0.6, 0.9)


class Tier2Agent(SCAgent):
    TIER = 2
    def __init__(self, uid, model):
        super().__init__(uid, model, tier=2, label=f"T2-{uid}")
        self.state.financial_distress = random.uniform(0.1, 0.35)
        self.state.esg_score = random.uniform(0.45, 0.8)
        self.state.geo_risk = random.uniform(0.2, 0.55)


class Tier3Agent(SCAgent):
    TIER = 3
    def __init__(self, uid, model):
        super().__init__(uid, model, tier=3, label=f"T3-{uid}")
        self.state.financial_distress = random.uniform(0.15, 0.5)
        self.state.esg_score = random.uniform(0.3, 0.7)
        self.state.geo_risk = random.uniform(0.3, 0.8)
        self.state.commodity_exposure = random.uniform(0.4, 0.9)
        # T3 starts with near-zero visibility from OEM perspective