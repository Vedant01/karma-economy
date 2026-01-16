"""
Inequality Experiment: Is inequality inevitable or a design flaw?

Parameter sweep over transaction costs and network density
to find the conditions under which Gini stabilizes vs explodes.
"""

from __future__ import annotations

import numpy as np
import time
from typing import Dict, Any, Optional, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from itertools import product

from karma_economy.experiments.suite import Experiment, ExperimentResult
from karma_economy.core.world import World, SimulationConfig
from karma_economy.core.network import NetworkConfig, NetworkType
from karma_economy.behaviors.rational import RationalStrategy
from karma_economy.behaviors.reciprocal import ReciprocalStrategy
from karma_economy.behaviors.altruist import AltruistStrategy
from karma_economy.behaviors.exploiter import ExploiterStrategy


def _run_single_simulation(args: Tuple) -> Tuple[float, float, float]:
    """Run a single simulation with given parameters. Returns (tx_cost, density, final_gini)."""
    tx_cost, density, n_agents, timesteps, seed = args
    
    config = SimulationConfig(
        seed=seed,
        n_agents=n_agents,
        timesteps=timesteps,
        transaction_cost=tx_cost,
        strategy_mix={
            'rational': 0.4,
            'reciprocal': 0.3,
            'altruist': 0.15,
            'exploiter': 0.15,
            'learned': 0.0,
            'human_like': 0.0,
        },
        network_config=NetworkConfig(
            network_type=NetworkType.WATTS_STROGATZ,
            initial_density=density,
        )
    )
    
    world = World(config)
    world.register_strategy('rational', RationalStrategy)
    world.register_strategy('reciprocal', ReciprocalStrategy)
    world.register_strategy('altruist', AltruistStrategy)
    world.register_strategy('exploiter', ExploiterStrategy)
    
    world.initialize()
    metrics = world.run(timesteps=timesteps, progress_bar=False)
    
    final_gini = metrics[-1].gini if metrics else 0.5
    
    return tx_cost, density, final_gini


class InequalityExperiment(Experiment):
    """
    Experiment 2: Inequality
    
    "Is inequality inevitable, or a design flaw?"
    
    - Run parameter sweep over transaction costs and network density
    - Find the exact conditions where Gini explodes vs stabilizes
    - Generate 3D surface plot of "stability landscape"
    """
    
    name = "inequality"
    description = "Parameter sweep to find inequality stability conditions"
    
    def __init__(
        self,
        n_agents: int = 500,
        timesteps: int = 5000,
        n_simulations: int = 100,
        seed: int = 42,
        transaction_costs: Optional[List[float]] = None,
        network_densities: Optional[List[float]] = None,
        n_workers: int = 8,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config)
        self.n_agents = n_agents
        self.timesteps = timesteps
        self.n_simulations = n_simulations
        self.seed = seed
        self.n_workers = min(n_workers, mp.cpu_count())
        
        # Parameter grid
        self.transaction_costs = transaction_costs or [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]
        self.network_densities = network_densities or [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
        
        self.results: Dict[str, Any] = {}
        self.gini_surface: Optional[np.ndarray] = None
    
    def setup(self):
        """Prepare parameter combinations."""
        pass
    
    def run(self) -> ExperimentResult:
        """Run the inequality parameter sweep."""
        start_time = time.time()
        
        try:
            # Generate all parameter combinations
            param_combinations = list(product(
                self.transaction_costs,
                self.network_densities,
            ))
            
            # Create tasks with seeds
            tasks = []
            for i, (tx_cost, density) in enumerate(param_combinations):
                task_seed = self.seed + i
                tasks.append((tx_cost, density, self.n_agents, self.timesteps, task_seed))
            
            # Run simulations (sequential for now to avoid pickling issues)
            results_list = []
            
            from tqdm import tqdm
            for task in tqdm(tasks, desc="Inequality sweep"):
                result = _run_single_simulation(task)
                results_list.append(result)
            
            # Organize results into grid
            n_tx = len(self.transaction_costs)
            n_density = len(self.network_densities)
            self.gini_surface = np.zeros((n_tx, n_density))
            
            for tx_cost, density, gini in results_list:
                i = self.transaction_costs.index(tx_cost)
                j = self.network_densities.index(density)
                self.gini_surface[i, j] = gini
            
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
    
    def _analyze_results(self) -> Dict[str, Any]:
        """Analyze the parameter sweep results."""
        if self.gini_surface is None:
            return {}
        
        # Find stability region (Gini < 0.4)
        stable_mask = self.gini_surface < 0.4
        
        # Find critical thresholds
        # Transaction cost threshold: max tx_cost where Gini stays low
        tx_threshold = None
        for i, tx_cost in enumerate(self.transaction_costs):
            if np.all(self.gini_surface[i, :] < 0.5):
                tx_threshold = tx_cost
            else:
                break
        
        # Density threshold: min density for stability
        density_threshold = None
        for j, density in enumerate(self.network_densities):
            if np.mean(self.gini_surface[:, j]) < 0.45:
                density_threshold = density
                break
        
        return {
            'gini_surface': self.gini_surface.tolist(),
            'transaction_costs': self.transaction_costs,
            'network_densities': self.network_densities,
            
            'statistics': {
                'mean_gini': float(np.mean(self.gini_surface)),
                'min_gini': float(np.min(self.gini_surface)),
                'max_gini': float(np.max(self.gini_surface)),
                'std_gini': float(np.std(self.gini_surface)),
            },
            
            'stability_region': {
                'fraction_stable': float(np.mean(stable_mask)),
                'optimal_tx_cost': float(self.transaction_costs[np.unravel_index(np.argmin(self.gini_surface), self.gini_surface.shape)[0]]),
                'optimal_density': float(self.network_densities[np.unravel_index(np.argmin(self.gini_surface), self.gini_surface.shape)[1]]),
            },
            
            'thresholds': {
                'transaction_cost': tx_threshold,
                'network_density': density_threshold,
            },
            
            'key_finding': f"Gini stabilizes when tx_cost < {tx_threshold or 'N/A'} and density > {density_threshold or 'N/A'}",
        }
    
    def generate_figures(self, output_dir: str) -> List[str]:
        """Generate the 3D inequality landscape figure."""
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        import os
        
        if self.gini_surface is None:
            return []
        
        figures = []
        
        # Figure 2: 3D Surface plot
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        X, Y = np.meshgrid(self.network_densities, self.transaction_costs)
        
        # Color map from green (low Gini) to red (high Gini)
        surf = ax.plot_surface(X, Y, self.gini_surface, 
                              cmap='RdYlGn_r', 
                              edgecolor='none',
                              alpha=0.8)
        
        ax.set_xlabel('Network Density')
        ax.set_ylabel('Transaction Cost')
        ax.set_zlabel('Gini Coefficient')
        ax.set_title('Inequality Landscape: Parameter Space Exploration')
        
        # Add colorbar
        fig.colorbar(surf, shrink=0.5, aspect=10, label='Gini (red=dystopian)')
        
        # Mark stability region
        ax.contour(X, Y, self.gini_surface, levels=[0.4], colors='green', 
                  linestyles='dashed', offset=0)
        
        fig_path = os.path.join(output_dir, 'fig2_inequality_surface.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        figures.append(fig_path)
        
        # Figure 2b: Heatmap view
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(self.gini_surface, cmap='RdYlGn_r', aspect='auto',
                      origin='lower')
        
        ax.set_xticks(range(len(self.network_densities)))
        ax.set_xticklabels([f'{d:.2f}' for d in self.network_densities])
        ax.set_yticks(range(len(self.transaction_costs)))
        ax.set_yticklabels([f'{t:.2f}' for t in self.transaction_costs])
        
        ax.set_xlabel('Network Density')
        ax.set_ylabel('Transaction Cost')
        ax.set_title('Inequality Heatmap')
        
        plt.colorbar(im, label='Gini Coefficient')
        
        # Add contour for stability threshold
        cs = ax.contour(self.gini_surface, levels=[0.4], colors='black', 
                       linestyles='dashed', linewidths=2)
        ax.clabel(cs, inline=True, fmt='Gini=0.4')
        
        fig_path = os.path.join(output_dir, 'fig2b_inequality_heatmap.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        figures.append(fig_path)
        
        return figures
