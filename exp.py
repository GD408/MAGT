from model import SupplyChainModel
from visualize import supply_chain_network, full_dashboard

m = SupplyChainModel(n_oems=2, n_tier1=4, n_tier2=8, n_tier3=16,
                     disruption_step=10, seed=42)
df, metrics = m.run(n_steps=30, verbose=True)

# Interactive network
supply_chain_network(m).show()

# Static dashboard
fig = full_dashboard(m, df, metrics)
fig.savefig("raven_dashboard.png", dpi=150, bbox_inches="tight")