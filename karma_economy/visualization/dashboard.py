"""
Streamlit dashboard for interactive Karma Economy exploration.
"""

from __future__ import annotations

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Optional


def create_dashboard():
    """Launch the Streamlit dashboard."""
    st.set_page_config(
        page_title="Karma Economy Simulator",
        page_icon="💰",
        layout="wide",
    )
    
    st.title("💰 Karma Economy Simulator")
    st.markdown("*Explore reputation-based economies and emergent cooperation*")
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Simulation Parameters")
    
    n_agents = st.sidebar.slider("Number of Agents", 100, 2000, 500, 100)
    timesteps = st.sidebar.slider("Timesteps", 1000, 20000, 5000, 1000)
    
    st.sidebar.subheader("Strategy Mix")
    rational_pct = st.sidebar.slider("Rational %", 0, 100, 30)
    reciprocal_pct = st.sidebar.slider("Reciprocal %", 0, 100, 30)
    altruist_pct = st.sidebar.slider("Altruist %", 0, 100, 20)
    exploiter_pct = st.sidebar.slider("Exploiter %", 0, 100, 20)
    
    st.sidebar.subheader("Economic Parameters")
    transaction_cost = st.sidebar.slider("Transaction Cost", 0.01, 0.30, 0.05, 0.01)
    network_density = st.sidebar.slider("Network Density", 0.05, 0.30, 0.10, 0.01)
    
    # Normalize percentages
    total = rational_pct + reciprocal_pct + altruist_pct + exploiter_pct
    if total > 0:
        strategy_mix = {
            'rational': rational_pct / total,
            'reciprocal': reciprocal_pct / total,
            'altruist': altruist_pct / total,
            'exploiter': exploiter_pct / total,
        }
    else:
        strategy_mix = {'rational': 1.0}
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Current Configuration")
        st.json({
            'agents': n_agents,
            'timesteps': timesteps,
            'strategies': strategy_mix,
            'transaction_cost': transaction_cost,
            'network_density': network_density,
        })
    
    with col2:
        st.subheader("📊 Expected Outcomes")
        
        # Simple prediction based on parameters
        expected_gini = 0.3 + 0.5 * transaction_cost + 0.3 * (strategy_mix.get('exploiter', 0))
        expected_trust = 0.5 + 0.3 * (strategy_mix.get('reciprocal', 0) + strategy_mix.get('altruist', 0))
        
        st.metric("Expected Gini", f"{expected_gini:.2f}", delta=None)
        st.metric("Expected Trust", f"{expected_trust:.2f}", delta=None)
    
    st.divider()
    
    # Run simulation button
    if st.button("🚀 Run Simulation", type="primary"):
        with st.spinner("Running simulation..."):
            results = _run_quick_simulation(
                n_agents, timesteps, strategy_mix, transaction_cost, network_density
            )
            
            if results:
                _display_results(results)
    
    # Display pre-computed results if available
    st.subheader("📈 Sample Results")
    st.markdown("*Run a simulation above to see your own results, or explore these examples:*")
    
    # Example plots
    _display_example_plots()


def _run_quick_simulation(
    n_agents: int,
    timesteps: int,
    strategy_mix: dict,
    transaction_cost: float,
    network_density: float,
) -> Optional[dict]:
    """Run a quick simulation and return results."""
    try:
        from karma_economy.core.world import World, SimulationConfig
        from karma_economy.core.network import NetworkConfig, NetworkType
        from karma_economy.behaviors.rational import RationalStrategy
        from karma_economy.behaviors.reciprocal import ReciprocalStrategy
        from karma_economy.behaviors.altruist import AltruistStrategy
        from karma_economy.behaviors.exploiter import ExploiterStrategy
        
        config = SimulationConfig(
            seed=42,
            n_agents=n_agents,
            timesteps=timesteps,
            transaction_cost=transaction_cost,
            strategy_mix={**strategy_mix, 'learned': 0, 'human_like': 0},
            network_config=NetworkConfig(
                network_type=NetworkType.WATTS_STROGATZ,
                initial_density=network_density,
            )
        )
        
        world = World(config)
        world.register_strategy('rational', RationalStrategy)
        world.register_strategy('reciprocal', ReciprocalStrategy)
        world.register_strategy('altruist', AltruistStrategy)
        world.register_strategy('exploiter', ExploiterStrategy)
        
        world.initialize()
        metrics = world.run(timesteps=timesteps, progress_bar=False)
        
        return {
            'gini': [m.gini for m in metrics],
            'trust': [m.avg_trust for m in metrics],
            'transactions': [m.transaction_count for m in metrics],
            'edges': [m.network_edges for m in metrics],
        }
        
    except Exception as e:
        st.error(f"Simulation failed: {e}")
        return None


def _display_results(results: dict):
    """Display simulation results."""
    st.subheader("📊 Simulation Results")
    
    # Create 2x2 grid of plots
    col1, col2 = st.columns(2)
    
    with col1:
        # Gini over time
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=results['gini'], mode='lines', name='Gini'))
        fig.add_hline(y=0.4, line_dash="dash", line_color="red", annotation_text="Warning")
        fig.update_layout(title="Inequality (Gini Coefficient)", xaxis_title="Time", yaxis_title="Gini")
        st.plotly_chart(fig, use_container_width=True)
        
        # Transactions
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=results['transactions'], mode='lines', name='Transactions', line=dict(color='orange')))
        fig.update_layout(title="Economic Activity", xaxis_title="Time", yaxis_title="Transactions")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Trust over time
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=results['trust'], mode='lines', name='Trust', line=dict(color='green')))
        fig.update_layout(title="Average Trust", xaxis_title="Time", yaxis_title="Trust", yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        
        # Network edges
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=results['edges'], mode='lines', name='Edges', line=dict(color='purple')))
        fig.update_layout(title="Social Network Size", xaxis_title="Time", yaxis_title="Edges")
        st.plotly_chart(fig, use_container_width=True)
    
    # Summary statistics
    st.subheader("📋 Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Final Gini", f"{results['gini'][-1]:.3f}")
    col2.metric("Final Trust", f"{results['trust'][-1]:.3f}")
    col3.metric("Total Transactions", f"{sum(results['transactions']):,}")
    col4.metric("Final Edges", f"{results['edges'][-1]:,}")


def _display_example_plots():
    """Display example plots for demonstration."""
    # Generate synthetic example data
    np.random.seed(42)
    t = np.linspace(0, 10, 100)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Example inequality trajectory
        gini = 0.3 + 0.1 * np.sin(t) + 0.05 * np.random.randn(len(t))
        fig = px.line(x=t, y=gini, labels={'x': 'Time', 'y': 'Gini'}, title="Example: Inequality Fluctuation")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Example trust evolution
        trust = 0.5 + 0.3 * (1 - np.exp(-t/3)) + 0.02 * np.random.randn(len(t))
        fig = px.line(x=t, y=trust, labels={'x': 'Time', 'y': 'Trust'}, title="Example: Trust Emergence")
        fig.update_traces(line_color='green')
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    create_dashboard()
