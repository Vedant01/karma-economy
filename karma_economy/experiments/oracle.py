"""
Oracle Experiment: Can we predict society evolution?

Tests the model's predictive power by running simulations
and measuring how well it predicts future states.
"""

from __future__ import annotations

import numpy as np
import time
from typing import Dict, Any, Optional, List
from scipy import stats

from karma_economy.experiments.suite import Experiment, ExperimentResult
from karma_economy.core.world import World, SimulationConfig
from karma_economy.core.network import NetworkConfig, NetworkType
from karma_economy.behaviors.rational import RationalStrategy
from karma_economy.behaviors.reciprocal import ReciprocalStrategy
from karma_economy.behaviors.altruist import AltruistStrategy
from karma_economy.behaviors.exploiter import ExploiterStrategy
from karma_economy.behaviors.human_like import HumanLikeStrategy


class OracleExperiment(Experiment):
    """
    Experiment 5: Oracle
    
    "Can we predict society evolution?"
    
    - Run simulations and create "training" data
    - Use early trajectory to predict final state
    - Measure prediction accuracy (R² for key metrics)
    """
    
    name = "oracle"
    description = "Test predictive power of the model"
    
    def __init__(
        self,
        n_agents: int = 500,
        timesteps: int = 10000,
        n_simulations: int = 50,
        prediction_horizon: int = 2000,
        seed: int = 42,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config)
        self.n_agents = n_agents
        self.timesteps = timesteps
        self.n_simulations = n_simulations
        self.prediction_horizon = prediction_horizon
        self.seed = seed
        
        self.results: Dict[str, Any] = {}
        
        # Store simulation data
        self.simulations: List[Dict[str, Any]] = []
    
    def setup(self):
        """No setup needed - we create worlds per simulation."""
        pass
    
    def run(self) -> ExperimentResult:
        """Run oracle prediction experiment."""
        start_time = time.time()
        
        try:
            from tqdm import tqdm
            
            # Run multiple simulations with varying conditions
            for sim_idx in tqdm(range(self.n_simulations), desc="Oracle simulations"):
                sim_data = self._run_single_simulation(sim_idx)
                self.simulations.append(sim_data)
            
            # Analyze prediction accuracy
            self.results = self._analyze_predictions()
            
            runtime = time.time() - start_time
            
            return ExperimentResult(
                name=self.name,
                success=True,
                runtime_seconds=runtime,
                metrics=self.results,
            )
            
        except Exception as e:
            import traceback
            runtime = time.time() - start_time
            return ExperimentResult(
                name=self.name,
                success=False,
                runtime_seconds=runtime,
                error=f"{str(e)}\n{traceback.format_exc()}",
            )
    
    def _run_single_simulation(self, sim_idx: int) -> Dict[str, Any]:
        """Run a single simulation and collect data."""
        # Vary parameters across simulations
        rng = np.random.default_rng(self.seed + sim_idx)
        
        # Random parameter variations
        altruist_frac = rng.uniform(0.05, 0.3)
        exploiter_frac = rng.uniform(0.05, 0.2)
        rational_frac = rng.uniform(0.2, 0.4)
        reciprocal_frac = 1.0 - altruist_frac - exploiter_frac - rational_frac
        reciprocal_frac = max(0.1, reciprocal_frac)
        
        # Normalize
        total = altruist_frac + exploiter_frac + rational_frac + reciprocal_frac
        
        config = SimulationConfig(
            seed=self.seed + sim_idx,
            n_agents=self.n_agents,
            timesteps=self.timesteps,
            strategy_mix={
                'rational': rational_frac / total,
                'reciprocal': reciprocal_frac / total,
                'altruist': altruist_frac / total,
                'exploiter': exploiter_frac / total,
                'learned': 0.0,
                'human_like': 0.0,
            },
            transaction_cost=rng.uniform(0.02, 0.15),
            network_config=NetworkConfig(
                network_type=NetworkType.WATTS_STROGATZ,
                initial_density=rng.uniform(0.08, 0.2),
            )
        )
        
        world = World(config)
        world.register_strategy('rational', RationalStrategy)
        world.register_strategy('reciprocal', ReciprocalStrategy)
        world.register_strategy('altruist', AltruistStrategy)
        world.register_strategy('exploiter', ExploiterStrategy)
        
        world.initialize()
        metrics = world.run(timesteps=self.timesteps, progress_bar=False)
        
        # Extract key metrics at different times
        early_time = self.timesteps // 4  # 25% through
        mid_time = self.timesteps // 2    # 50% through
        
        return {
            'parameters': {
                'altruist_frac': altruist_frac / total,
                'exploiter_frac': exploiter_frac / total,
                'transaction_cost': config.transaction_cost,
                'network_density': config.network_config.initial_density,
            },
            'early': {
                'gini': metrics[early_time].gini if early_time < len(metrics) else 0,
                'trust': metrics[early_time].avg_trust if early_time < len(metrics) else 0,
                'transactions': metrics[early_time].transaction_count if early_time < len(metrics) else 0,
            },
            'mid': {
                'gini': metrics[mid_time].gini if mid_time < len(metrics) else 0,
                'trust': metrics[mid_time].avg_trust if mid_time < len(metrics) else 0,
                'transactions': metrics[mid_time].transaction_count if mid_time < len(metrics) else 0,
            },
            'final': {
                'gini': metrics[-1].gini,
                'trust': metrics[-1].avg_trust,
                'transactions': metrics[-1].transaction_count,
                'edges': metrics[-1].network_edges,
            },
        }
    
    def _analyze_predictions(self) -> Dict[str, Any]:
        """Analyze how well early metrics predict final state."""
        if not self.simulations:
            return {}
        
        # Extract arrays for correlation analysis
        early_gini = np.array([s['early']['gini'] for s in self.simulations])
        early_trust = np.array([s['early']['trust'] for s in self.simulations])
        mid_gini = np.array([s['mid']['gini'] for s in self.simulations])
        mid_trust = np.array([s['mid']['trust'] for s in self.simulations])
        final_gini = np.array([s['final']['gini'] for s in self.simulations])
        final_trust = np.array([s['final']['trust'] for s in self.simulations])
        
        # Parameters
        altruist_frac = np.array([s['parameters']['altruist_frac'] for s in self.simulations])
        exploiter_frac = np.array([s['parameters']['exploiter_frac'] for s in self.simulations])
        tx_cost = np.array([s['parameters']['transaction_cost'] for s in self.simulations])
        
        # Compute correlations and R² values
        def safe_r2(x, y):
            """Compute R² handling edge cases."""
            if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
                return 0.0
            r, _ = stats.pearsonr(x, y)
            return r ** 2
        
        return {
            'prediction_accuracy': {
                'early_gini_to_final': safe_r2(early_gini, final_gini),
                'mid_gini_to_final': safe_r2(mid_gini, final_gini),
                'early_trust_to_final': safe_r2(early_trust, final_trust),
                'mid_trust_to_final': safe_r2(mid_trust, final_trust),
            },
            
            'parameter_influence': {
                'altruist_frac_on_gini': safe_r2(altruist_frac, final_gini),
                'exploiter_frac_on_gini': safe_r2(exploiter_frac, final_gini),
                'tx_cost_on_gini': safe_r2(tx_cost, final_gini),
                'altruist_frac_on_trust': safe_r2(altruist_frac, final_trust),
                'exploiter_frac_on_trust': safe_r2(exploiter_frac, final_trust),
            },
            
            'statistics': {
                'final_gini_mean': float(np.mean(final_gini)),
                'final_gini_std': float(np.std(final_gini)),
                'final_trust_mean': float(np.mean(final_trust)),
                'final_trust_std': float(np.std(final_trust)),
            },
            
            'scatter_data': {
                'early_gini': early_gini.tolist(),
                'final_gini': final_gini.tolist(),
                'mid_trust': mid_trust.tolist(),
                'final_trust': final_trust.tolist(),
            },
            
            'key_finding': f"Mid-simulation Gini predicts final Gini with R²={safe_r2(mid_gini, final_gini):.2f}",
        }
    
    def generate_figures(self, output_dir: str) -> List[str]:
        """Generate oracle prediction figures."""
        import matplotlib.pyplot as plt
        import os
        
        if not self.results or 'scatter_data' not in self.results:
            return []
        
        figures = []
        data = self.results['scatter_data']
        accuracy = self.results['prediction_accuracy']
        
        # Figure 5: Prediction accuracy scatter plots
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle('Oracle Experiment: Predictive Power', fontsize=14)
        
        # Panel A: Early Gini → Final Gini
        axes[0].scatter(data['early_gini'], data['final_gini'], alpha=0.6, edgecolors='black', linewidth=0.5)
        axes[0].plot([0, 1], [0, 1], 'r--', label='Perfect prediction')
        
        # Add regression line
        z = np.polyfit(data['early_gini'], data['final_gini'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(data['early_gini']), max(data['early_gini']), 100)
        axes[0].plot(x_line, p(x_line), 'b-', alpha=0.8, label=f'R²={accuracy["early_gini_to_final"]:.3f}')
        
        axes[0].set_xlabel('Early Gini (t=2500)')
        axes[0].set_ylabel('Final Gini (t=10000)')
        axes[0].set_title('A. Inequality Prediction')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Panel B: Mid Trust → Final Trust
        axes[1].scatter(data['mid_trust'], data['final_trust'], alpha=0.6, edgecolors='black', linewidth=0.5, color='green')
        axes[1].plot([0, 1], [0, 1], 'r--', label='Perfect prediction')
        
        z = np.polyfit(data['mid_trust'], data['final_trust'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(data['mid_trust']), max(data['mid_trust']), 100)
        axes[1].plot(x_line, p(x_line), 'g-', alpha=0.8, label=f'R²={accuracy["mid_trust_to_final"]:.3f}')
        
        axes[1].set_xlabel('Mid Trust (t=5000)')
        axes[1].set_ylabel('Final Trust (t=10000)')
        axes[1].set_title('B. Trust Prediction')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        fig_path = os.path.join(output_dir, 'fig5_oracle_prediction.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        figures.append(fig_path)
        
        return figures
