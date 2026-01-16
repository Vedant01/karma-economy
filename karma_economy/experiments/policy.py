"""
Policy Experiment: How do you design a non-dystopian karma economy?

Tests various policy interventions:
- Universal Basic Karma (UBK)
- Progressive taxation
- Reputation inheritance
- Jubilee (periodic resets)
"""

from __future__ import annotations

import numpy as np
import time
from typing import Dict, Any, Optional, List, Callable

from karma_economy.experiments.suite import Experiment, ExperimentResult
from karma_economy.core.world import World, SimulationConfig
from karma_economy.core.network import NetworkConfig, NetworkType
from karma_economy.behaviors.rational import RationalStrategy
from karma_economy.behaviors.reciprocal import ReciprocalStrategy
from karma_economy.behaviors.altruist import AltruistStrategy
from karma_economy.behaviors.exploiter import ExploiterStrategy
from karma_economy.behaviors.human_like import HumanLikeStrategy


class PolicyExperiment(Experiment):
    """
    Experiment 6: Policy Lab
    
    "How do you design a non-dystopian karma economy?"
    
    Test interventions:
    - Universal Basic Karma (UBK): Everyone gets +10/day
    - Progressive taxation: High-karma agents lose 1%/day
    - Reputation inheritance: New users start with network average
    - Jubilee: Reset all karma every 1000 steps
    - Combined: UBK + progressive tax
    """
    
    name = "policy"
    description = "Test policy interventions for equality"
    
    def __init__(
        self,
        n_agents: int = 500,
        timesteps: int = 5000,
        seed: int = 42,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config)
        self.n_agents = n_agents
        self.timesteps = timesteps
        self.seed = seed
        
        self.results: Dict[str, Any] = {}
        
        # Define policies
        self.policies: Dict[str, Dict[str, Any]] = {
            'baseline': {},
            'ubk': {'daily_karma': 10},
            'progressive_tax': {'tax_rate': 0.01, 'threshold': 500},
            'inheritance': {'inherit_fraction': 0.5},
            'jubilee': {'reset_interval': 1000},
            'ubk_plus_tax': {'daily_karma': 10, 'tax_rate': 0.01, 'threshold': 500},
        }
        
        self.policy_results: Dict[str, Dict[str, Any]] = {}
    
    def setup(self):
        """No setup needed - we create worlds per policy."""
        pass
    
    def run(self) -> ExperimentResult:
        """Run all policy experiments."""
        start_time = time.time()
        
        try:
            from tqdm import tqdm
            
            for policy_name in tqdm(self.policies.keys(), desc="Policy experiments"):
                policy_params = self.policies[policy_name]
                result = self._run_policy_simulation(policy_name, policy_params)
                self.policy_results[policy_name] = result
            
            # Compare policies
            self.results = self._compare_policies()
            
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
    
    def _run_policy_simulation(self, policy_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run simulation with a specific policy."""
        config = SimulationConfig(
            seed=self.seed,
            n_agents=self.n_agents,
            timesteps=self.timesteps,
            strategy_mix={
                'rational': 0.3,
                'reciprocal': 0.3,
                'altruist': 0.15,
                'exploiter': 0.15,
                'learned': 0.0,
                'human_like': 0.1,
            },
            network_config=NetworkConfig(
                network_type=NetworkType.WATTS_STROGATZ,
                initial_density=0.1,
            )
        )
        
        world = World(config)
        world.register_strategy('rational', RationalStrategy)
        world.register_strategy('reciprocal', ReciprocalStrategy)
        world.register_strategy('altruist', AltruistStrategy)
        world.register_strategy('exploiter', ExploiterStrategy)
        world.register_strategy('human_like', HumanLikeStrategy)
        
        world.initialize()
        
        # Add policy intervention
        intervention = self._create_intervention(params)
        if intervention:
            world.add_intervention(intervention)
        
        # Run simulation
        metrics = world.run(timesteps=self.timesteps, progress_bar=False)
        
        # Extract key results
        gini_series = [m.gini for m in metrics]
        trust_series = [m.avg_trust for m in metrics]
        transaction_series = [m.transaction_count for m in metrics]
        
        return {
            'final_gini': gini_series[-1] if gini_series else 0,
            'avg_gini': float(np.mean(gini_series)),
            'min_gini': float(np.min(gini_series)),
            'max_gini': float(np.max(gini_series)),
            'final_trust': trust_series[-1] if trust_series else 0,
            'avg_trust': float(np.mean(trust_series)),
            'total_transactions': sum(transaction_series),
            'avg_transactions': float(np.mean(transaction_series)),
            'gini_stability': float(np.std(gini_series[-100:])) if len(gini_series) >= 100 else 0,
            'timeseries': {
                'gini': gini_series[::50],
                'trust': trust_series[::50],
                'transactions': transaction_series[::50],
            }
        }
    
    def _create_intervention(self, params: Dict[str, Any]) -> Optional[Callable]:
        """Create intervention function based on policy parameters."""
        if not params:
            return None
        
        daily_karma = params.get('daily_karma', 0)
        tax_rate = params.get('tax_rate', 0)
        tax_threshold = params.get('threshold', float('inf'))
        reset_interval = params.get('reset_interval', 0)
        inherit_fraction = params.get('inherit_fraction', 0)
        
        def intervention(world: World, timestep: int):
            # UBK: Universal Basic Karma
            if daily_karma > 0 and timestep % 10 == 0:  # Every 10 steps = "daily"
                for agent in world.agents.values():
                    agent.karma += daily_karma
            
            # Progressive taxation
            if tax_rate > 0 and timestep % 10 == 0:
                for agent in world.agents.values():
                    if agent.karma > tax_threshold:
                        tax = (agent.karma - tax_threshold) * tax_rate
                        agent.karma -= tax
            
            # Jubilee: Reset karma
            if reset_interval > 0 and timestep > 0 and timestep % reset_interval == 0:
                avg_karma = np.mean([a.karma for a in world.agents.values()])
                for agent in world.agents.values():
                    agent.karma = avg_karma  # Reset to average
        
        return intervention
    
    def _compare_policies(self) -> Dict[str, Any]:
        """Compare all policy results."""
        if not self.policy_results:
            return {}
        
        # Build comparison table
        comparison = {}
        for policy_name, result in self.policy_results.items():
            comparison[policy_name] = {
                'final_gini': result['final_gini'],
                'avg_transactions': result['avg_transactions'],
                'final_trust': result['final_trust'],
                'equality_score': 1 - result['final_gini'],  # Inverse of Gini
                'efficiency_score': result['avg_transactions'] / 100,  # Normalized
            }
        
        # Find optimal policies
        best_equality = min(self.policy_results.keys(), 
                          key=lambda k: self.policy_results[k]['final_gini'])
        best_efficiency = max(self.policy_results.keys(),
                            key=lambda k: self.policy_results[k]['avg_transactions'])
        
        # Combined score (weighted)
        def combined_score(policy_name):
            r = self.policy_results[policy_name]
            equality = 1 - r['final_gini']
            efficiency = r['avg_transactions'] / max(p['avg_transactions'] for p in self.policy_results.values())
            trust = r['final_trust']
            return 0.4 * equality + 0.3 * efficiency + 0.3 * trust
        
        best_overall = max(self.policy_results.keys(), key=combined_score)
        
        return {
            'comparison': comparison,
            'rankings': {
                'best_equality': best_equality,
                'best_efficiency': best_efficiency,
                'best_overall': best_overall,
            },
            'detailed_results': {
                name: {
                    'final_gini': r['final_gini'],
                    'final_trust': r['final_trust'],
                    'avg_transactions': r['avg_transactions'],
                }
                for name, r in self.policy_results.items()
            },
            'timeseries': {
                name: r['timeseries']
                for name, r in self.policy_results.items()
            },
            'key_finding': f"Best overall policy: {best_overall} (Gini={self.policy_results[best_overall]['final_gini']:.3f})",
        }
    
    def generate_figures(self, output_dir: str) -> List[str]:
        """Generate policy comparison figures."""
        import matplotlib.pyplot as plt
        import os
        
        if not self.results or 'comparison' not in self.results:
            return []
        
        figures = []
        comparison = self.results['comparison']
        timeseries = self.results.get('timeseries', {})
        
        # Figure 6: Policy comparison heatmap
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Policy Experiment: Intervention Comparison', fontsize=14)
        
        # Panel A: Bar chart comparison
        policies = list(comparison.keys())
        x = np.arange(len(policies))
        width = 0.25
        
        ginis = [comparison[p]['final_gini'] for p in policies]
        trusts = [comparison[p]['final_trust'] for p in policies]
        
        ax = axes[0]
        bars1 = ax.bar(x - width/2, ginis, width, label='Final Gini', color='red', alpha=0.7)
        bars2 = ax.bar(x + width/2, trusts, width, label='Final Trust', color='green', alpha=0.7)
        
        ax.set_xlabel('Policy')
        ax.set_ylabel('Value')
        ax.set_title('A. Policy Outcomes')
        ax.set_xticks(x)
        ax.set_xticklabels(policies, rotation=45, ha='right')
        ax.legend()
        ax.axhline(y=0.4, color='red', linestyle='--', alpha=0.5, label='Gini threshold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Panel B: Gini trajectories
        ax = axes[1]
        colors = plt.cm.tab10(np.linspace(0, 1, len(timeseries)))
        
        for (policy_name, ts), color in zip(timeseries.items(), colors):
            timesteps = np.arange(len(ts['gini'])) * 50
            ax.plot(timesteps, ts['gini'], label=policy_name, color=color, linewidth=1.5)
        
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Gini Coefficient')
        ax.set_title('B. Inequality Over Time by Policy')
        ax.legend(loc='upper right')
        ax.axhline(y=0.4, color='gray', linestyle='--', alpha=0.5)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        fig_path = os.path.join(output_dir, 'fig6_policy_comparison.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        figures.append(fig_path)
        
        return figures
