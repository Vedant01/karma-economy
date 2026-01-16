"""
Evolution Experiment: Which strategy wins in the long run?

Tournament-style competition between different agent strategies
with evolutionary dynamics (reproduction proportional to fitness).
"""

from __future__ import annotations

import numpy as np
import time
from typing import Dict, Any, Optional, List, Type
from collections import defaultdict

from karma_economy.experiments.suite import Experiment, ExperimentResult
from karma_economy.core.world import World, SimulationConfig
from karma_economy.core.agent import Agent
from karma_economy.core.network import NetworkConfig, NetworkType
from karma_economy.behaviors.base import Strategy
from karma_economy.behaviors.rational import RationalStrategy
from karma_economy.behaviors.reciprocal import ReciprocalStrategy, GenerousTitForTat, GrimTrigger
from karma_economy.behaviors.altruist import AltruistStrategy
from karma_economy.behaviors.exploiter import ExploiterStrategy, CunningExploiter
from karma_economy.behaviors.human_like import HumanLikeStrategy


class EvolutionExperiment(Experiment):
    """
    Experiment 4: Evolution Tournament
    
    "Which strategy wins in the long run?"
    
    - 10 different agent types compete
    - Run for 50,000 steps with evolutionary dynamics
    - Track population % over time
    - Hypothesis: Conditional cooperators dominate (Axelrod vindication)
    """
    
    name = "evolution"
    description = "Strategy tournament with evolutionary dynamics"
    
    def __init__(
        self,
        n_agents: int = 1000,
        timesteps: int = 50000,
        reproduction_interval: int = 500,
        mutation_rate: float = 0.01,
        seed: int = 42,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config)
        self.n_agents = n_agents
        self.timesteps = timesteps
        self.reproduction_interval = reproduction_interval
        self.mutation_rate = mutation_rate
        self.seed = seed
        
        self.world: Optional[World] = None
        self.results: Dict[str, Any] = {}
        
        # Track strategy populations over time
        self.population_history: List[Dict[str, int]] = []
        
        # Strategy registry
        self.strategies: Dict[str, Type[Strategy]] = {
            'Rational': RationalStrategy,
            'Reciprocal': ReciprocalStrategy,
            'GenerousTFT': GenerousTitForTat,
            'GrimTrigger': GrimTrigger,
            'Altruist': AltruistStrategy,
            'Exploiter': ExploiterStrategy,
            'Cunning': CunningExploiter,
            'HumanLike': HumanLikeStrategy,
        }
    
    def setup(self):
        """Initialize world with equal mix of all strategies."""
        n_strategies = len(self.strategies)
        equal_fraction = 1.0 / n_strategies
        
        # Map our strategy names to world strategy names
        strategy_mix = {
            'rational': equal_fraction,
            'reciprocal': equal_fraction,
            'altruist': equal_fraction,
            'exploiter': equal_fraction,
            'learned': 0.0,
            'human_like': equal_fraction * 4,  # Consolidate remaining
        }
        
        config = SimulationConfig(
            seed=self.seed,
            n_agents=self.n_agents,
            timesteps=self.timesteps,
            strategy_mix=strategy_mix,
            network_config=NetworkConfig(
                network_type=NetworkType.WATTS_STROGATZ,
                initial_density=0.1,
            )
        )
        
        self.world = World(config)
        
        # Register all strategies
        for name, cls in self.strategies.items():
            self.world.register_strategy(name.lower(), cls)
        
        # Also register standard names
        self.world.register_strategy('rational', RationalStrategy)
        self.world.register_strategy('reciprocal', ReciprocalStrategy)
        self.world.register_strategy('altruist', AltruistStrategy)
        self.world.register_strategy('exploiter', ExploiterStrategy)
        self.world.register_strategy('human_like', HumanLikeStrategy)
        
        self.world.initialize()
        
        # Add evolutionary dynamics
        self._rng = np.random.default_rng(self.seed)
        
        def evolution_step(world, timestep):
            if timestep > 0 and timestep % self.reproduction_interval == 0:
                self._apply_evolution(world)
        
        self.world.add_intervention(evolution_step)
    
    def _apply_evolution(self, world: World):
        """Apply evolutionary selection based on fitness (karma)."""
        agents = list(world.agents.values())
        if len(agents) < 10:
            return
        
        # Compute fitness (karma, shifted to positive)
        karmas = np.array([a.karma for a in agents])
        min_karma = karmas.min()
        fitness = karmas - min_karma + 1  # Shift to positive
        
        # Selection: remove bottom 10% performers
        n_eliminate = int(len(agents) * 0.1)
        if n_eliminate < 1:
            return
        
        # Find lowest fitness agents
        sorted_indices = np.argsort(fitness)
        to_remove = [agents[i].id for i in sorted_indices[:n_eliminate]]
        
        # Remove them
        world.remove_agents(to_remove)
        
        # Reproduction: top performers reproduce
        remaining_agents = [a for a in agents if a.id not in to_remove]
        if not remaining_agents:
            return
        
        remaining_fitness = np.array([a.karma - min_karma + 1 for a in remaining_agents])
        reproduction_probs = remaining_fitness / remaining_fitness.sum()
        
        # Select parents and create offspring
        for _ in range(n_eliminate):
            parent_idx = self._rng.choice(len(remaining_agents), p=reproduction_probs)
            parent = remaining_agents[parent_idx]
            
            # Offspring inherits strategy (with possible mutation)
            if parent.strategy is not None:
                strategy_name = parent.strategy.__class__.__name__.lower().replace('strategy', '')
                
                # Mutation: small chance to switch strategy
                if self._rng.random() < self.mutation_rate:
                    strategy_name = self._rng.choice(list(self.world._strategy_registry.keys()))
                
                world.inject_agents(1, strategy_name, initial_karma=100)
    
    def run(self) -> ExperimentResult:
        """Run the evolution tournament."""
        start_time = time.time()
        
        try:
            # Custom run loop to track populations
            from tqdm import tqdm
            
            for t in tqdm(range(self.timesteps), desc="Evolution"):
                self.world.step()
                
                # Record population every 100 steps
                if t % 100 == 0:
                    pop_counts = self._count_populations()
                    self.population_history.append(pop_counts)
            
            # Analyze results
            self.results = self._analyze_results()
            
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
    
    def _count_populations(self) -> Dict[str, int]:
        """Count agents by strategy type."""
        counts = defaultdict(int)
        for agent in self.world.agents.values():
            if agent.strategy is not None:
                name = agent.strategy.__class__.__name__
                counts[name] += 1
            else:
                counts['Unknown'] += 1
        return dict(counts)
    
    def _analyze_results(self) -> Dict[str, Any]:
        """Analyze tournament results."""
        if not self.population_history:
            return {}
        
        # Get all strategy names that appeared
        all_strategies = set()
        for pop in self.population_history:
            all_strategies.update(pop.keys())
        
        # Build timeseries for each strategy
        strategy_series = {name: [] for name in all_strategies}
        for pop in self.population_history:
            for name in all_strategies:
                strategy_series[name].append(pop.get(name, 0))
        
        # Find winner (most common in final population)
        final_pop = self.population_history[-1]
        winner = max(final_pop.keys(), key=lambda k: final_pop[k])
        
        # Compute survival rates
        initial_pop = self.population_history[0]
        survival_rates = {}
        for name in all_strategies:
            initial = initial_pop.get(name, 0)
            final = final_pop.get(name, 0)
            if initial > 0:
                survival_rates[name] = final / initial
            else:
                survival_rates[name] = float('inf') if final > 0 else 0
        
        return {
            'final_population': final_pop,
            'winner': winner,
            'winner_fraction': final_pop[winner] / sum(final_pop.values()),
            
            'survival_rates': survival_rates,
            
            'strategies_extinct': [
                name for name in all_strategies 
                if final_pop.get(name, 0) == 0
            ],
            
            'strategies_thriving': [
                name for name in all_strategies 
                if final_pop.get(name, 0) > initial_pop.get(name, 0)
            ],
            
            'population_timeseries': {
                name: series[::10] for name, series in strategy_series.items()  # Sample
            },
            
            'key_finding': f"{winner} dominates with {final_pop[winner]/sum(final_pop.values())*100:.1f}% of population",
        }
    
    def generate_figures(self, output_dir: str) -> List[str]:
        """Generate strategy evolution figure."""
        import matplotlib.pyplot as plt
        import os
        
        if not self.results or 'population_timeseries' not in self.results:
            return []
        
        figures = []
        ts = self.results['population_timeseries']
        
        # Figure 3: Stacked area chart of strategy populations
        fig, ax = plt.subplots(figsize=(14, 8))
        
        timesteps = np.arange(len(list(ts.values())[0])) * 1000  # Adjust for sampling
        
        # Sort strategies by final population for legend order
        final_pop = self.results['final_population']
        sorted_strategies = sorted(ts.keys(), key=lambda k: final_pop.get(k, 0), reverse=True)
        
        # Create stacked area data
        data = np.array([ts[s] for s in sorted_strategies])
        
        # Normalize to percentages
        totals = data.sum(axis=0)
        totals[totals == 0] = 1  # Avoid division by zero
        data_pct = data / totals * 100
        
        # Color palette
        colors = plt.cm.tab10(np.linspace(0, 1, len(sorted_strategies)))
        
        ax.stackplot(timesteps, data_pct, labels=sorted_strategies, colors=colors, alpha=0.8)
        
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Population Share (%)')
        ax.set_title('Strategy Evolution: Survival of the Fittest')
        ax.set_xlim(0, timesteps[-1])
        ax.set_ylim(0, 100)
        
        # Legend outside
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        
        plt.tight_layout()
        
        fig_path = os.path.join(output_dir, 'fig3_strategy_evolution.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        figures.append(fig_path)
        
        return figures
