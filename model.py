"""
model.py
--------
Supply Chain Visibility Simulation Model

Three-phase resilience model from Ding et al. (IJPE 2026):
  Phase I  — Absorption:   t0 → t1  (performance degrades to Q_min)
  Phase II — Degradation:  t1 → t2  (operates at reduced capacity)
  Phase III— Recovery:     t2 → T   (performance recovers toward Q0)

Resilience metric:  R = ∫Q(t)dt / (Q(t0) · T)

Network: Supply Chain Directed Network (SCDN)
  G = (V, E, W)  — nodes=agents, edges=dependencies, weights=BOM criticality
"""

import mesa
import numpy as np
import random
import networkx as nx
import pandas as pd
from typing import Optional

from agents import OEMAgent, Tier1Agent, Tier2Agent, Tier3Agent


# ---------------------------------------------------------------------------
# Three-phase resilience tracker
# ---------------------------------------------------------------------------

class ResilienceTracker:
    """
    Implements the three-phase quantitative resilience model.

    Q(t) = Σ κ_i(t) · w_i^BOM / Σ w_i^BOM

    R = ∫_{t0}^{t0+T} Q(t) dt / (Q(t0) · T)
    """

    def __init__(self):
        self.Q_history: list[float] = []        # performance over time
        self.t_values: list[int] = []           # time steps
        self.Q0: float = 1.0                    # baseline performance
        self.Q_min: float = 1.0                 # minimum performance
        self.t0: Optional[int] = None           # disruption onset
        self.t1: Optional[int] = None           # degradation end
        self.t2: Optional[int] = None           # recovery start
        self.phase: str = "pre_disruption"      # current phase

        # Phase metrics
        self.R_absorption: float = 1.0
        self.R_degradation: float = 1.0
        self.R_recovery: float = 1.0
        self.R_total: float = 1.0

        # Phase-specific performance buffers
        self.phase_performance: dict[str, list[float]] = {
            "absorption": [],
            "degradation": [],
            "recovery": [],
        }

    def record(self, Q_t: float, step: int):
        self.Q_history.append(Q_t)
        self.t_values.append(step)

        if self.phase == "pre_disruption":
            self.Q0 = Q_t

    def on_disruption(self, step: int):
        """Called when disruption is injected at t0."""
        if self.t0 is None:
            self.t0 = step
            self.Q0 = self.Q_history[-1] if self.Q_history else 1.0
            self.phase = "absorption"

    def update_phase(self, Q_t: float, step: int):
        """Update phase transitions based on performance trajectory."""
        if self.phase == "absorption":
            self.phase_performance["absorption"].append(Q_t)
            self.Q_min = min(self.Q_min, Q_t)
            # Transition to degradation when performance stabilises
            if (len(self.phase_performance["absorption"]) >= 3 and
                    abs(Q_t - self.Q_min) < 0.05):
                self.t1 = step
                self.phase = "degradation"

        elif self.phase == "degradation":
            self.phase_performance["degradation"].append(Q_t)
            # Transition to recovery when performance improves
            if (len(self.phase_performance["degradation"]) >= 2 and
                    Q_t > (self.Q_min + 0.05)):
                self.t2 = step
                self.phase = "recovery"

        elif self.phase == "recovery":
            self.phase_performance["recovery"].append(Q_t)

    def compute_resilience(self) -> dict:
        """
        Compute all resilience metrics.

        R_abs  = Q_min / Q0                         (absorption capacity)
        R_deg  = (t1 - t0) / T                      (degradation resistance)
        R_rec  = area_under_recovery / theoretical   (recovery speed)
        R_total= ∫Q(t)dt / (Q0 · T)               (overall resilience)
        """
        if not self.Q_history or self.t0 is None:
            return {"R_total": 1.0, "R_absorption": 1.0,
                    "R_degradation": 1.0, "R_recovery": 1.0,
                    "Q_min": 1.0, "phase": self.phase}

        T = len(self.Q_history)
        Q0 = max(self.Q0, 1e-6)

        # Total resilience — area under performance curve
        R_total = np.trapezoid(self.Q_history) / (Q0 * T) if T > 1 else 1.0

        # Absorption capacity
        Q_min = min(self.Q_history[self.t0:] if self.t0 < len(self.Q_history) else [Q0])
        R_absorption = Q_min / Q0

        # Degradation resistance — how quickly performance fell
        t0_idx = self.t0
        t1_idx = self.t1 if self.t1 else len(self.Q_history)
        R_degradation = min(1.0, (t1_idx - t0_idx) / max(1, T - t0_idx))

        # Recovery speed — area under recovery phase vs theoretical full recovery
        if self.t2 and self.t2 < len(self.Q_history):
            rec_perf = self.Q_history[self.t2:]
            theoretical = Q0 * len(rec_perf)
            R_recovery = (np.trapezoid(rec_perf) / theoretical) if theoretical > 0 else 0.0
        else:
            R_recovery = 0.0

        self.R_total = round(np.clip(R_total, 0, 1), 4)
        self.R_absorption = round(np.clip(R_absorption, 0, 1), 4)
        self.R_degradation = round(np.clip(R_degradation, 0, 1), 4)
        self.R_recovery = round(np.clip(R_recovery, 0, 1), 4)

        return {
            "R_total": self.R_total,
            "R_absorption": self.R_absorption,
            "R_degradation": self.R_degradation,
            "R_recovery": self.R_recovery,
            "Q_min": round(Q_min, 4),
            "Q0": round(Q0, 4),
            "phase": self.phase,
            "t0": self.t0,
            "t1": self.t1,
            "t2": self.t2,
        }


# ---------------------------------------------------------------------------
# Main simulation model
# ---------------------------------------------------------------------------

class SupplyChainModel(mesa.Model):
    """
    RAVEN Supply Chain Visibility Simulation.

    Parameters
    ----------
    n_oems    : int  — number of OEM agents (x)
    n_tier1   : int  — number of Tier-1 supplier agents (y)
    n_tier2   : int  — number of Tier-2 supplier agents (z)
    n_tier3   : int  — number of Tier-3 supplier agents (u)
    disruption_step : int — time step to inject disruption
    disruption_targets : list[int] — agent IDs to disrupt (empty = random T3)
    seed      : int  — random seed
    """

    def __init__(self,
                 n_oems: int = 2,
                 n_tier1: int = 4,
                 n_tier2: int = 8,
                 n_tier3: int = 16,
                 disruption_step: int = 10,
                 disruption_targets: Optional[list] = None,
                 seed: int = 42):

        super().__init__()
        random.seed(seed)
        np.random.seed(seed)

        self.n_oems = n_oems
        self.n_tier1 = n_tier1
        self.n_tier2 = n_tier2
        self.n_tier3 = n_tier3
        self.disruption_step = disruption_step
        self.disruption_targets_init = disruption_targets or []
        self.disruption_active = False

        # --- Step counter (mesa 3: use self.time; no RandomActivation) ---
        self._steps: int = 0

        # --- Network (SCDN) ---
        self.graph = nx.DiGraph()
        self._agent_map: dict[int, object] = {}

        # --- Resilience tracker ---
        self.resilience = ResilienceTracker()

        # --- Data collectors ---
        self.step_data: list[dict] = []
        self.conceal_events: list[dict] = []

        # --- Build agents and network ---
        self._build_agents()
        self._build_network()
        self._initialize_beliefs()

    # -----------------------------------------------------------------------
    # Agent construction
    # -----------------------------------------------------------------------

    def _build_agents(self):
        uid = 0
        self.oem_ids = []
        self.tier1_ids = []
        self.tier2_ids = []
        self.tier3_ids = []

        for _ in range(self.n_oems):
            a = OEMAgent(uid, self)
            
            self._agent_map[uid] = a
            self.oem_ids.append(uid)
            uid += 1

        for _ in range(self.n_tier1):
            a = Tier1Agent(uid, self)
            
            self._agent_map[uid] = a
            self.tier1_ids.append(uid)
            uid += 1

        for _ in range(self.n_tier2):
            a = Tier2Agent(uid, self)
            
            self._agent_map[uid] = a
            self.tier2_ids.append(uid)
            uid += 1

        for _ in range(self.n_tier3):
            a = Tier3Agent(uid, self)
            
            self._agent_map[uid] = a
            self.tier3_ids.append(uid)
            uid += 1

    # -----------------------------------------------------------------------
    # Network construction — SCDN G=(V, E, W)
    # -----------------------------------------------------------------------

    def _build_network(self):
        """
        Build directed supply chain network.
        Edges flow: OEM ← T1 ← T2 ← T3  (supply direction)
        Edge weight = BOM criticality w_ij = q_ij × (1 - σ_ij)
        """
        # Add all nodes
        for uid, agent in self._agent_map.items():
            self.graph.add_node(uid,
                                tier=agent.tier,
                                label=agent.label,
                                capacity=agent.state.capacity,
                                disrupted=agent.state.disrupted,
                                esg=agent.state.esg_score,
                                geo_risk=agent.state.geo_risk,
                                fin_distress=agent.state.financial_distress)

        # OEM ← Tier1: each OEM connects to 2–3 T1 suppliers
        for oem_id in self.oem_ids:
            n_connections = min(len(self.tier1_ids),
                                random.randint(2, max(2, len(self.tier1_ids) // self.n_oems + 1)))
            t1_partners = random.sample(self.tier1_ids, n_connections)
            for t1 in t1_partners:
                w = round(random.uniform(0.4, 1.0), 3)
                self.graph.add_edge(t1, oem_id, weight=w,
                                    bom_criticality=w, relationship_strength=w * 0.8,
                                    contract_value=round(random.uniform(5e5, 50e6), 0))

        # T1 ← Tier2: each T1 connects to 2–3 T2 suppliers
        for t1_id in self.tier1_ids:
            n_connections = min(len(self.tier2_ids),
                                random.randint(2, max(2, len(self.tier2_ids) // self.n_tier1 + 1)))
            t2_partners = random.sample(self.tier2_ids, n_connections)
            for t2 in t2_partners:
                w = round(random.uniform(0.3, 0.9), 3)
                self.graph.add_edge(t2, t1_id, weight=w,
                                    bom_criticality=w, relationship_strength=w * 0.6,
                                    contract_value=round(random.uniform(1e5, 10e6), 0))

        # T2 ← Tier3: each T2 connects to 2–4 T3 suppliers (hidden tier)
        for t2_id in self.tier2_ids:
            n_connections = min(len(self.tier3_ids),
                                random.randint(2, max(2, len(self.tier3_ids) // self.n_tier2 + 2)))
            t3_partners = random.sample(self.tier3_ids, n_connections)
            for t3 in t3_partners:
                w = round(random.uniform(0.2, 0.8), 3)
                self.graph.add_edge(t3, t2_id, weight=w,
                                    bom_criticality=w, relationship_strength=w * 0.4,
                                    contract_value=round(random.uniform(5e4, 2e6), 0))

    def _initialize_beliefs(self):
        """
        OEM knows T1 nodes. T1 knows T2. T2 partially knows T3.
        T3 nodes are hidden from OEM initially — Ψ³(0) ≈ 0.
        """
        from agents import BeliefState

        for oem_id in self.oem_ids:
            oem = self._agent_map[oem_id]
            # OEM knows its T1 suppliers
            for t1_id in self.get_upstream(oem_id):
                oem.beliefs[t1_id] = BeliefState(
                    existence_prob=1.0, disruption_prob=0.05,
                    capacity_estimate=0.95, entropy=0.15)
                oem.node_visibility[t1_id] = oem.compute_node_visibility(t1_id)
            # OEM has very weak T3 priors
            for t3_id in self.tier3_ids:
                oem.beliefs[t3_id] = BeliefState(
                    existence_prob=0.1, disruption_prob=0.2,
                    capacity_estimate=0.5, entropy=0.95)
                oem.node_visibility[t3_id] = oem.compute_node_visibility(t3_id)

        for t1_id in self.tier1_ids:
            t1 = self._agent_map[t1_id]
            for t2_id in self.get_upstream(t1_id):
                t1.beliefs[t2_id] = BeliefState(
                    existence_prob=1.0, disruption_prob=0.08,
                    capacity_estimate=0.9, entropy=0.25)
                t1.node_visibility[t2_id] = t1.compute_node_visibility(t2_id)

        for t2_id in self.tier2_ids:
            t2 = self._agent_map[t2_id]
            for t3_id in self.get_upstream(t2_id):
                t2.beliefs[t3_id] = BeliefState(
                    existence_prob=0.8, disruption_prob=0.15,
                    capacity_estimate=0.75, entropy=0.55)
                t2.node_visibility[t3_id] = t2.compute_node_visibility(t3_id)

    # -----------------------------------------------------------------------
    # Network helper methods (called by agents)
    # -----------------------------------------------------------------------

    def get_agent(self, uid: int):
        return self._agent_map.get(uid)

    def get_neighbours(self, uid: int) -> list[int]:
        """All connected nodes (both directions)."""
        if uid not in self.graph:
            return []
        return list(set(list(self.graph.predecessors(uid)) +
                        list(self.graph.successors(uid))))

    def get_upstream(self, uid: int) -> list[int]:
        """Nodes that supply to uid (predecessors in supply direction)."""
        if uid not in self.graph:
            return []
        return list(self.graph.predecessors(uid))

    def get_downstream(self, uid: int) -> list[int]:
        """Nodes that uid supplies to (successors in supply direction)."""
        if uid not in self.graph:
            return []
        return list(self.graph.successors(uid))

    def get_relationship_strength(self, uid1: int, uid2: int) -> float:
        if self.graph.has_edge(uid1, uid2):
            return self.graph[uid1][uid2].get("relationship_strength", 0.5)
        if self.graph.has_edge(uid2, uid1):
            return self.graph[uid2][uid1].get("relationship_strength", 0.5)
        return 0.2  # weak / no direct relationship

    def get_contract_value(self, uid1: int, uid2: int) -> float:
        if self.graph.has_edge(uid1, uid2):
            return self.graph[uid1][uid2].get("contract_value", 500_000)
        if self.graph.has_edge(uid2, uid1):
            return self.graph[uid2][uid1].get("contract_value", 500_000)
        return 100_000

    def get_trust(self, uid1: int, uid2: int) -> float:
        return min(1.0, self.get_relationship_strength(uid1, uid2) + 0.1)

    def get_lseg_coverage(self, uid: int) -> float:
        """LSEG/Bloomberg data coverage density for a node."""
        agent = self._agent_map.get(uid)
        if agent is None:
            return 0.3
        # Higher for lower tiers (more publicly traded firms)
        coverage = {0: 0.95, 1: 0.85, 2: 0.55, 3: 0.20}
        noise = random.gauss(0, 0.05)
        return np.clip(coverage.get(agent.tier, 0.3) + noise, 0.05, 1.0)

    def get_bom_weight(self, uid: int) -> float:
        """BOM criticality weight w^BOM_{v_i}."""
        if uid not in self.graph:
            return 0.3
        edges = list(self.graph.edges(uid, data=True))
        if not edges:
            return 0.3
        return float(np.mean([e[2].get("bom_criticality", 0.3) for e in edges]))

    def get_supply_concentration(self, uid: int) -> float:
        """Supply concentration — 1 = monopoly, 0 = many alternatives."""
        n_alternatives = len(self.get_upstream(uid))
        return max(0.0, 1.0 - (n_alternatives / max(1, self.n_tier3 * 0.3)))

    def get_disruption_prob(self, uid: int) -> float:
        """Current disruption probability λ_i(t) for a node."""
        agent = self._agent_map.get(uid)
        if agent is None:
            return 0.1
        return (0.4 * agent.state.financial_distress +
                0.3 * agent.state.geo_risk +
                0.2 * agent.state.commodity_exposure +
                0.1 * (1 - agent.state.esg_score))

    def reveal_neighbours(self, uid: int, prob: float = 0.5) -> list[int]:
        """Reveal upstream neighbours of uid with given probability."""
        upstream = self.get_upstream(uid)
        return [n for n in upstream if random.random() < prob]

    def get_alternate_sources(self, uid: int) -> list[int]:
        """Return potential alternative supplier IDs not currently connected."""
        agent = self._agent_map.get(uid)
        if agent is None:
            return []
        tier = agent.tier
        all_same_tier = {0: self.oem_ids, 1: self.tier1_ids,
                         2: self.tier2_ids, 3: self.tier3_ids}.get(tier, [])
        connected = set(self.get_neighbours(uid))
        candidates = [n for n in all_same_tier if n not in connected and n != uid]
        return candidates[:3]

    def register_conceal_detected(self, agent_id: int, recipient_id: int):
        self.conceal_events.append({
            "step": self._steps,
            "concealer": agent_id,
            "recipient": recipient_id,
        })

    # -----------------------------------------------------------------------
    # Performance function Q(t) — three-phase resilience model
    # -----------------------------------------------------------------------

    def compute_Q(self) -> float:
        """
        Q(t) = Σ_{i ∈ V} κ_i(t) · w^BOM_i / Σ_{i ∈ V} w^BOM_i

        Normalised weighted sum of node capacities.
        """
        total_weight = 0.0
        weighted_capacity = 0.0
        for uid, agent in self._agent_map.items():
            w = self.get_bom_weight(uid)
            capacity = agent.state.capacity * (0.0 if agent.state.disrupted else 1.0)
            weighted_capacity += capacity * w
            total_weight += w
        return weighted_capacity / max(total_weight, 1e-6)

    def collective_visibility_t3(self) -> float:
        """
        Ψ³_collective(t) = mean over all agents' mean visibility of T3 nodes.
        """
        vis_scores = []
        for oem_id in self.oem_ids:
            oem = self._agent_map[oem_id]
            t3_vis = [oem.node_visibility.get(t3, 0.0) for t3 in self.tier3_ids]
            if t3_vis:
                vis_scores.append(np.mean(t3_vis))
        return round(np.mean(vis_scores) if vis_scores else 0.0, 4)

    # -----------------------------------------------------------------------
    # Disruption injection
    # -----------------------------------------------------------------------

    def _inject_disruption(self):
        """Inject disruption at specified step."""
        targets = self.disruption_targets_init or random.sample(
            self.tier3_ids, min(2, len(self.tier3_ids)))

        for uid in targets:
            agent = self._agent_map.get(uid)
            if agent:
                agent.state.disrupted = True
                agent.state.disruption_severity = random.uniform(0.4, 1.0)
                agent.state.capacity = max(0.0,
                    agent.state.capacity * (1 - agent.state.disruption_severity))
                self.graph.nodes[uid]["disrupted"] = True
                self.graph.nodes[uid]["capacity"] = agent.state.capacity

        self.disruption_active = True
        self.resilience.on_disruption(self._steps)
        print(f"  [Disruption] Step {self._steps}: "
              f"Nodes {targets} disrupted.")

    # -----------------------------------------------------------------------
    # Partial recovery — natural recovery over time
    # -----------------------------------------------------------------------

    def _update_recoveries(self):
        for uid in self.tier3_ids:
            agent = self._agent_map.get(uid)
            if agent and agent.state.disrupted:
                # Probabilistic recovery
                if random.random() < 0.08:  # 8% recovery chance per step
                    agent.state.disrupted = False
                    agent.state.capacity = min(1.0, agent.state.capacity + 0.3)
                    self.graph.nodes[uid]["disrupted"] = False
                    self.graph.nodes[uid]["capacity"] = agent.state.capacity

    # -----------------------------------------------------------------------
    # Step — main simulation loop
    # -----------------------------------------------------------------------

    def step(self):
        step = self._steps

        # Inject disruption
        if step == self.disruption_step:
            self._inject_disruption()

        # Natural recovery
        if self.disruption_active:
            self._update_recoveries()

        # Agents act
        self.agents.shuffle_do("step")
        self._steps += 1

        # Compute and record performance
        Q_t = self.compute_Q()
        psi3 = self.collective_visibility_t3()

        self.resilience.record(Q_t, step)
        if self.disruption_active:
            self.resilience.update_phase(Q_t, step)

        # Collect step data
        total_cost = sum(a.total_cost_incurred for a in self._agent_map.values())
        n_disrupted = sum(1 for a in self._agent_map.values() if a.state.disrupted)
        n_detected = sum(
            1 for t3 in self.tier3_ids
            if self._agent_map[t3].state.disrupted and
            any(t3 in oem.detected_disruptions
                for oem in [self._agent_map[o] for o in self.oem_ids])
        )

        self.step_data.append({
            "step": step,
            "Q_t": round(Q_t, 4),
            "Psi3": psi3,
            "phase": self.resilience.phase,
            "total_cost_usd": round(total_cost, 2),
            "n_disrupted": n_disrupted,
            "n_detected": n_detected,
            "conceal_events": len(self.conceal_events),
            "disruption_active": self.disruption_active,
        })

    def run(self, n_steps: int = 30, verbose: bool = True):
        """Run the simulation for n_steps."""
        if verbose:
            print(f"\n{'='*60}")
            print(f"RAVEN Supply Chain Visibility Simulation")
            print(f"  OEMs: {self.n_oems} | T1: {self.n_tier1} | "
                  f"T2: {self.n_tier2} | T3: {self.n_tier3}")
            print(f"  Total agents: {len(self._agent_map)}")
            print(f"  Disruption at step: {self.disruption_step}")
            print(f"{'='*60}")

        for i in range(n_steps):
            self.step()
            if verbose and i % 5 == 0:
                d = self.step_data[-1]
                print(f"  Step {i:3d} | Q={d['Q_t']:.3f} | "
                      f"Ψ³={d['Psi3']:.3f} | "
                      f"Phase={d['phase']:15s} | "
                      f"Cost=${d['total_cost_usd']:,.0f}")

        resilience_metrics = self.resilience.compute_resilience()
        if verbose:
            print(f"\n{'='*60}")
            print(f"RESILIENCE METRICS (Three-Phase Model)")
            print(f"  R_total      = {resilience_metrics['R_total']:.4f}")
            print(f"  R_absorption = {resilience_metrics['R_absorption']:.4f}")
            print(f"  R_degradation= {resilience_metrics['R_degradation']:.4f}")
            print(f"  R_recovery   = {resilience_metrics['R_recovery']:.4f}")
            print(f"  Q_min        = {resilience_metrics['Q_min']:.4f}")
            print(f"  Phase t0/t1/t2: "
                  f"{resilience_metrics['t0']} / "
                  f"{resilience_metrics['t1']} / "
                  f"{resilience_metrics['t2']}")
            print(f"{'='*60}\n")

        return pd.DataFrame(self.step_data), resilience_metrics

    def get_step_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.step_data)

    def get_agent_summary(self) -> pd.DataFrame:
        rows = []
        for uid, agent in self._agent_map.items():
            rows.append({
                "agent_id": uid,
                "label": agent.label,
                "tier": agent.tier,
                "capacity": round(agent.state.capacity, 3),
                "disrupted": agent.state.disrupted,
                "esg_score": round(agent.state.esg_score, 3),
                "geo_risk": round(agent.state.geo_risk, 3),
                "fin_distress": round(agent.state.financial_distress, 3),
                "visibility_score": round(agent.collective_visibility(), 3),
                "total_cost_usd": round(agent.total_cost_incurred, 2),
                "n_actions": len(agent.action_history),
            })
        return pd.DataFrame(rows)