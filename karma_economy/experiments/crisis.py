"""
Crisis Experiment: What happens when trust dies?

Tests system resilience by injecting fraudsters mid-simulation
and measuring collapse dynamics.
"""

from __future__ import annotations

import numpy as np
import time
from typing import Dict, Any, Optional, List

from karma_economy.experiments.suite import Experiment, ExperimentResult
from karma_economy.core.world import World, SimulationConfig
from karma_economy.core.network import NetworkConfig, NetworkType
from karma_economy.behaviors.rational import RationalStrategy
from karma_economy.behaviors.reciprocal import ReciprocalStrategy
from karma_economy.behaviors.altruist import AltruistStrategy
from karma_economy.behaviors.exploiter import ExploiterStrategy, Fraudster


class CrisisExperiment(Experiment):
    """
    Experiment 3: Crisis
    
    "What happens when trust dies?"
    
    - Run stable economy until t=5000
    - Inject 10% fraudsters
    - Measure time-to-collapse
    - Track trust network disintegration
    """
    
    name = "crisis"
    description = "Test system resilience to fraud injection"
    
    def __init__(
        self,
        n_agents: int = 1000,
        timesteps: int = 10000,
        shock_time: int = 5000,
        fraudster_fraction: float = 0.1,
        n_simulations: int = 10,
        seed: int = 42,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config)
        self.n_agents = n_agents
        self.timesteps = timesteps
        self.shock_time = shock_time
        self.fraudster_fraction = fraudster_fraction
        self.n_simulations = n_simulations
        self.seed = seed
        
        self.world: Optional[World] = None
        self.results: Dict[str, Any] = {}
        
        # Track pre/post shock metrics
        self.pre_shock_metrics = []
        self.post_shock_metrics = []
    
    def setup(self):
        """Initialize world with mixed cooperative strategies."""
        config = SimulationConfig(
            seed=self.seed,
            n_agents=self.n_agents,
            timesteps=self.timesteps,
            strategy_mix={
                'rational': 0.3,
                'reciprocal': 0.4,
                'altruist': 0.2,
                'exploiter': 0.1,
                'learned': 0.0,
                'human_like': 0.0,
            },
            network_config=NetworkConfig(
                network_type=NetworkType.WATTS_STROGATZ,
                initial_density=0.15,
            )
        )
        
        self.world = World(config)
        self.world.register_strategy('rational', RationalStrategy)
        self.world.register_strategy('reciprocal', ReciprocalStrategy)
        self.world.register_strategy('altruist', AltruistStrategy)
        self.world.register_strategy('exploiter', ExploiterStrategy)
        self.world.register_strategy('fraudster', Fraudster)
        
        self.world.initialize()
        
        # Add shock at specified time
        def fraud_shock(world, timestep):
            if timestep == self.shock_time:
                # Inject fraudsters
                n_fraudsters = int(self.n_agents * self.fraudster_fraction)
                world.inject_agents(n_fraudsters, 'fraudster', initial_karma=50)
                print(f"[t={timestep}] Injected {n_fraudsters} fraudsters")
        
        self.world.add_shock(fraud_shock)
    
    def run(self) -> ExperimentResult:
        """Run the crisis experiment."""
        start_time = time.time()
        
        try:
            # Run simulation
            metrics = self.world.run(
                timesteps=self.timesteps,
                progress_bar=True,
            )
            
            # Split metrics into pre/post shock
            self.pre_shock_metrics = metrics[:self.shock_time]
            self.post_shock_metrics = metrics[self.shock_time:]
            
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
            import traceback
            runtime = time.time() - start_time
            return ExperimentResult(
                name=self.name,
                success=False,
                runtime_seconds=runtime,
                error=f"{str(e)}\n{traceback.format_exc()}",
            )
    
    def _analyze_results(self, metrics) -> Dict[str, Any]:
        """Analyze crisis dynamics."""
        # Pre-shock baseline
        pre_trust = [m.avg_trust for m in self.pre_shock_metrics]
        pre_gini = [m.gini for m in self.pre_shock_metrics]
        pre_transactions = [m.transaction_count for m in self.pre_shock_metrics]
        pre_edges = [m.network_edges for m in self.pre_shock_metrics]
        
        # Post-shock trajectory
        post_trust = [m.avg_trust for m in self.post_shock_metrics]
        post_gini = [m.gini for m in self.post_shock_metrics]
        post_transactions = [m.transaction_count for m in self.post_shock_metrics]
        post_edges = [m.network_edges for m in self.post_shock_metrics]
        
        # Find collapse indicators
        trust_collapse_time = self._find_collapse_time(post_trust, threshold=0.3)
        transaction_collapse_time = self._find_collapse_time(
            post_transactions, 
            threshold=np.mean(pre_transactions[-100:]) * 0.2
        )
        
        # Recovery analysis (if any)
        recovered = len(post_trust) > 100 and post_trust[-1] > post_trust[min(100, len(post_trust)-1)]
        
        return {
            'pre_shock': {
                'avg_trust': float(np.mean(pre_trust[-100:])),
                'avg_gini': float(np.mean(pre_gini[-100:])),
                'avg_transactions': float(np.mean(pre_transactions[-100:])),
                'avg_edges': float(np.mean(pre_edges[-100:])),
            },
            
            'post_shock': {
                'min_trust': float(np.min(post_trust)) if post_trust else 0,
                'final_trust': float(post_trust[-1]) if post_trust else 0,
                'max_gini': float(np.max(post_gini)) if post_gini else 0,
                'final_gini': float(post_gini[-1]) if post_gini else 0,
                'min_transactions': float(np.min(post_transactions)) if post_transactions else 0,
            },
            
            'collapse_dynamics': {
                'trust_collapse_time': trust_collapse_time,
                'transaction_collapse_time': transaction_collapse_time,
                'trust_drop': float(np.mean(pre_trust[-100:]) - np.min(post_trust)) if post_trust else 0,
                'gini_spike': float(np.max(post_gini) - np.mean(pre_gini[-100:])) if post_gini else 0,
                'edge_loss': float((pre_edges[-1] - min(post_edges)) / pre_edges[-1]) if post_edges and pre_edges else 0,
            },
            
            'recovery': {
                'recovered': recovered,
                'recovery_time': self._find_recovery_time(post_trust, np.mean(pre_trust[-100:])) if recovered else None,
            },
            
            'timeseries': {
                'trust': [m.avg_trust for m in metrics][::50],
                'gini': [m.gini for m in metrics][::50],
                'transactions': [m.transaction_count for m in metrics][::50],
                'edges': [m.network_edges for m in metrics][::50],
            },
            
            'shock_time': self.shock_time,
            'fraudster_fraction': self.fraudster_fraction,
            
            'key_finding': f"Trust collapsed in {trust_collapse_time} steps after {self.fraudster_fraction*100:.0f}% fraudster injection",
        }
    
    def _find_collapse_time(self, series: List[float], threshold: float) -> int:
        """Find when metric drops below threshold."""
        for i, val in enumerate(series):
            if val < threshold:
                return i
        return len(series)  # Didn't collapse
    
    def _find_recovery_time(self, series: List[float], target: float) -> int:
        """Find when metric recovers to target level."""
        min_idx = np.argmin(series)
        for i in range(min_idx, len(series)):
            if series[i] >= target * 0.9:  # 90% of original
                return i - min_idx
        return len(series) - min_idx
    
    def generate_figures(self, output_dir: str) -> List[str]:
        """Generate crisis visualization."""
        import matplotlib.pyplot as plt
        import os
        
        if not self.results or 'timeseries' not in self.results:
            return []
        
        figures = []
        ts = self.results['timeseries']
        shock_idx = self.shock_time // 50  # Adjust for sampling
        
        # Figure 4: Multi-panel crisis dynamics
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Crisis Experiment: Trust Collapse Dynamics', fontsize=14)
        
        timesteps = np.arange(len(ts['trust'])) * 50
        
        # Panel A: Trust
        axes[0, 0].plot(timesteps, ts['trust'], 'g-', linewidth=1.5)
        axes[0, 0].axvline(x=self.shock_time, color='r', linestyle='--', 
                          linewidth=2, label='Fraud injection')
        axes[0, 0].set_xlabel('Timestep')
        axes[0, 0].set_ylabel('Average Trust')
        axes[0, 0].set_title('A. Trust Collapse')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Panel B: Transactions
        axes[0, 1].plot(timesteps, ts['transactions'], 'orange', linewidth=1.5)
        axes[0, 1].axvline(x=self.shock_time, color='r', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Timestep')
        axes[0, 1].set_ylabel('Transactions')
        axes[0, 1].set_title('B. Economic Activity Crash')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Panel C: Gini
        axes[1, 0].plot(timesteps, ts['gini'], 'b-', linewidth=1.5)
        axes[1, 0].axvline(x=self.shock_time, color='r', linestyle='--', linewidth=2)
        axes[1, 0].set_xlabel('Timestep')
        axes[1, 0].set_ylabel('Gini Coefficient')
        axes[1, 0].set_title('C. Inequality Spike')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Panel D: Network fragmentation
        axes[1, 1].plot(timesteps, ts['edges'], 'purple', linewidth=1.5)
        axes[1, 1].axvline(x=self.shock_time, color='r', linestyle='--', linewidth=2)
        axes[1, 1].set_xlabel('Timestep')
        axes[1, 1].set_ylabel('Network Edges')
        axes[1, 1].set_title('D. Network Fragmentation')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        fig_path = os.path.join(output_dir, 'fig4_crisis.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        figures.append(fig_path)
        
        return figures
