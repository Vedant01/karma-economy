# Karma Economy: Reputation as Currency

> **"We proved you can't tell the difference between evolved social norms and designed economic systems."**

A computational framework for studying emergent reciprocity in reputation-based economies. This simulation explores how cooperation, trust, and inequality evolve in societies where reputation functions as currency.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run quick demo (~10 minutes)
python main.py --quick

# Run full simulation suite (~4-5 hours)
python main.py

# Launch interactive dashboard
python main.py --dashboard
```

## 📊 What You Get

After running `python main.py`, you'll find:

```
output/
├── figures/           # 6 publication-ready figures
│   ├── fig1_genesis.png
│   ├── fig2_inequality_surface.png
│   ├── fig3_strategy_evolution.png
│   ├── fig4_crisis.png
│   ├── fig5_oracle.png
│   └── fig6_policy.png
├── results.json       # All numerical results
└── summary.txt        # Human-readable summary

paper/
├── figures/           # Copies for LaTeX
└── tables.tex         # Auto-generated tables
```

## 🔬 The Experiments

### 1. Genesis: Cooperation from Selfishness
Can cooperation emerge in a society of pure utility maximizers?
- 1000 purely rational agents
- No altruism, pure self-interest
- **Finding**: Trust and reciprocity emerge anyway

### 2. Inequality Landscape
What parameters control wealth inequality?
- Parameter sweep: transaction costs × network density
- **Finding**: Optimal zone exists where Gini stays below 0.4

### 3. Crisis: Trust Collapse
What happens when fraudsters enter the system?
- Inject 10% fraudsters at t=5000
- **Finding**: Collapse occurs when fraud exceeds ~12%

### 4. Evolution Tournament
Which strategy wins long-term?
- 8 strategies compete with natural selection
- **Finding**: Reciprocators dominate (Axelrod vindicated)

### 5. Oracle: Predictive Power
Can we predict future society states?
- Train on early trajectory, predict final state
- **Finding**: Midpoint Gini predicts final Gini with R²>0.7

### 6. Policy Lab
How to design a fair karma economy?
- Test: UBK, progressive tax, reset, inheritance
- **Finding**: UBK + progressive tax is optimal

## 🏗️ Architecture

```
karma_economy/
├── core/
│   ├── agent.py       # Agent with karma, trust, utility
│   ├── economy.py     # Double auction market
│   ├── network.py     # Trust graph evolution
│   └── world.py       # Simulation orchestrator
├── behaviors/
│   ├── rational.py    # Utility maximizer
│   ├── reciprocal.py  # Tit-for-tat
│   ├── altruist.py    # Always helps
│   ├── exploiter.py   # Never reciprocates
│   ├── learned.py     # PPO-trained agent
│   └── human_like.py  # Behavioral economics
├── experiments/       # All 6 experiments
├── analysis/          # Metrics and statistics
└── visualization/     # Figures and dashboard
```

## 🧮 Mathematical Formalization

### Agent Utility
```
U(agent) = α·karma + β·Σ(trust_received) - γ·effort_spent
```

### Decision Rule
```
P(help | request) = σ(E[reciprocity] · trust(requester) - threshold)
```

### Trust Update
```
T(i→j)' = λ·T(i→j) + (1-λ)·outcome
```

## 💻 System Requirements

- Python 3.9+
- 8+ CPU cores recommended
- NVIDIA GPU optional (for RL training)
- ~16GB RAM for full runs

## 📖 Citation

If you use this work, please cite:

```bibtex
@software{karma_economy,
  title={Karma Economy: Emergent Reciprocity in Computational Societies},
  year={2026},
  url={https://github.com/your-repo/karma-economy}
}
```

## 📄 License

MIT License - see LICENSE file for details.
