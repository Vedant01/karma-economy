"""
Genesis Experiment: Can cooperation evolve from pure sociopaths?

This experiment tests whether reciprocity and cooperation can emerge
spontaneously in a society of purely self-interested agents.
"""

from __future__ import annotations

import numpy as np
import time
from typing import Dict, Any, Optional, List

from karma_economy.experiments.suite import Experiment, ExperimentResult
from karma_economy.core.world import World, SimulationConfig
from karma_economy.core.network import NetworkConfig, NetworkType
from karma_economy.behaviors.rational import RationalStrategy


class GenesisExperiment(Experiment):
    """
    Experiment 1: Genesis
    
    "Can cooperation evolve in a society of pure sociopaths?"
    
    - Initialize 1000 agents with zero altruism (all rational)
    - Watch for 10,000 timesteps
    - Measure emergence of cooperation patterns
    """
    
    name = "genesis"
    description = "Test emergence of cooperation from purely selfish agents"
    
    def __init__(
        self,
        n_agents: int = 1000,
        timesteps: int = 10000,
        seed: int = 42,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config)
        self.n_agents = n_agents
        self.timesteps = timesteps
        self.seed = seed
        self.world: Optional[World] = None
        self.results: Dict[str, Any] = {}
    
    def setup(self):
        """Initialize world with all rational agents."""
        # Create config with 100% rational agents
        sim_config = SimulationConfig(
            seed=self.seed,
            n_agents=self.n_agents,
            timesteps=self.timesteps,
            strategy_mix={
                'rational': 1.0,
                'reciprocal': 0.0,
                'altruist': 0.0,
                'exploiter': 0.0,
                'learned': 0.0,
                'human_like': 0.0,
            },
            network_config=NetworkConfig(
                network_type=NetworkType.WATTS_STROGATZ,
                initial_density=0.1,
            )
        )
        
        self.world = World(sim_config)
        
        # Register the rational strategy
        self.world.register_strategy('rational', RationalStrategy)
        
        self.world.initialize()
    
    def run(self) -> ExperimentResult:
        """Run the genesis experiment."""
        start_time = time.time()
        
        try:
            # Run simulation
            metrics = self.world.run(
                timesteps=self.timesteps,
                progress_bar=True,
            )
            
            # Analyze results
            self.results = self._analyze_results(metrics)
            
            runtime = time.time() - start_time
            
            return ExperimentResult(
                name=self.name,
                success=True,
                runtime_seconds=runtime,
                metrics=self.results,
            )
            
        except Exception as e:
            runtime = time.time() - start_time
            return ExperimentResult(
                name=self.name,
                success=False,
                runtime_seconds=runtime,
                error=str(e),
            )
    
    def _analyze_results(self, metrics) -> Dict[str, Any]:
        """Analyze simulation results for emergence of cooperation."""
        # Extract timeseries
        gini_series = [m.gini for m in metrics]
        trust_series = [m.avg_trust for m in metrics]
        transaction_series = [m.transaction_count for m in metrics]
        edge_series = [m.network_edges for m in metrics]
        clustering_series = [m.network_clustering for m in metrics]
        
        # Compute statistics
        results = {
            'final_state': self.world.get_final_state(),
            
            # Inequality trajectory
            'gini': {
                'initial': gini_series[0] if gini_series else 0,
                'final': gini_series[-1] if gini_series else 0,
                'mean': float(np.mean(gini_series)),
                'std': float(np.std(gini_series)),
                'trend': self._compute_trend(gini_series),
            },
            
            # Trust emergence
            'trust': {
                'initial': trust_series[0] if trust_series else 0.5,
                'final': trust_series[-1] if trust_series else 0.5,
                'mean': float(np.mean(trust_series)),
                'peak': float(np.max(trust_series)),
                'convergence_time': self._find_convergence_time(trust_series),
            },
            
            # Transaction activity
            'transactions': {
                'total': sum(transaction_series),
                'mean_per_step': float(np.mean(transaction_series)),
                'peak': max(transaction_series),
                'trend': self._compute_trend(transaction_series),
            },
            
            # Network evolution
            'network': {
                'initial_edges': edge_series[0] if edge_series else 0,
                'final_edges': edge_series[-1] if edge_series else 0,
                'edge_growth': (edge_series[-1] - edge_series[0]) / max(1, edge_series[0]) if edge_series else 0,
                'final_clustering': clustering_series[-1] if clustering_series else 0,
            },
            
            # Cooperation emergence indicators
            'cooperation_emergence': {
                'trust_increased': trust_series[-1] > trust_series[0] if trust_series else False,
                'stable_transactions': np.std(transaction_series[-100:]) < np.mean(transaction_series[-100:]) if len(transaction_series) >= 100 else True,
                'network_grew': edge_series[-1] > edge_series[0] if edge_series else False,
            },
            
            # Raw timeseries (sampled for storage)
            'timeseries': {
                'gini': gini_series[::100],  # Every 100 steps
                'trust': trust_series[::100],
                'transactions': transaction_series[::100],
                'edges': edge_series[::100],
            }
        }
        
        # Key finding: Did cooperation emerge?
        emergence = results['cooperation_emergence']
        results['cooperation_emerged'] = (
            emergence['trust_increased'] and 
            emergence['stable_transactions'] and
            emergence['network_grew']
        )
        
        return results
    
    def _compute_trend(self, series: List[float]) -> float:
        """Compute linear trend (slope) of a series."""
        if len(series) < 2:
            return 0.0
        x = np.arange(len(series))
        slope = np.polyfit(x, series, 1)[0]
        return float(slope)
    
    def _find_convergence_time(self, series: List[float], window: int = 100, threshold: float = 0.01) -> int:
        """Find when series converges (variance drops below threshold)."""
        for i in range(window, len(series)):
            window_data = series[i-window:i]
            if np.std(window_data) < threshold:
                return i
        return len(series)  # Didn't converge
    
    def generate_figures(self, output_dir: str) -> List[str]:
        """Generate figures for genesis experiment."""
        import matplotlib.pyplot as plt
        import os
        
        if not self.results or 'timeseries' not in self.results:
            return []
        
        figures = []
        ts = self.results['timeseries']
        
        # Figure 1: Multi-panel genesis evolution
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Genesis Experiment: Emergence of Cooperation', fontsize=14)
        
        timesteps = np.arange(len(ts['gini'])) * 100
        
        # Panel A: Gini coefficient
        axes[0, 0].plot(timesteps, ts['gini'], 'b-', linewidth=1.5)
        axes[0, 0].set_xlabel('Timestep')
        axes[0, 0].set_ylabel('Gini Coefficient')
        axes[0, 0].set_title('A. Inequality Over Time')
        axes[0, 0].axhline(y=0.4, color='r', linestyle='--', alpha=0.5, label='Warning threshold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Panel B: Trust
        axes[0, 1].plot(timesteps, ts['trust'], 'g-', linewidth=1.5)
        axes[0, 1].set_xlabel('Timestep')
        axes[0, 1].set_ylabel('Average Trust')
        axes[0, 1].set_title('B. Trust Evolution')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Panel C: Transaction volume
        axes[1, 0].plot(timesteps, ts['transactions'], 'orange', linewidth=1.5)
        axes[1, 0].set_xlabel('Timestep')
        axes[1, 0].set_ylabel('Transactions per Step')
        axes[1, 0].set_title('C. Economic Activity')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Panel D: Network edges
        axes[1, 1].plot(timesteps, ts['edges'], 'purple', linewidth=1.5)
        axes[1, 1].set_xlabel('Timestep')
        axes[1, 1].set_ylabel('Network Edges')
        axes[1, 1].set_title('D. Social Network Growth')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        fig_path = os.path.join(output_dir, 'fig1_genesis.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        figures.append(fig_path)
        
        return figures
