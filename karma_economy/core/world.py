"""
World orchestrator for Karma Economy.

The main simulation loop that coordinates:
- Agent decisions
- Market operations
- Network dynamics
- Metric collection
- Checkpoint saving
"""

from __future__ import annotations

import numpy as np
import yaml
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Type, Any, Callable
from pathlib import Path
from tqdm import tqdm

from karma_economy.core.agent import Agent, AgentConfig
from karma_economy.core.economy import Economy, OrderType
from karma_economy.core.network import SocialNetwork, NetworkConfig, NetworkType


@dataclass
class SimulationConfig:
    """Configuration for the simulation."""
    seed: int = 42
    n_agents: int = 1000
    timesteps: int = 10000
    checkpoint_interval: int = 1000
    
    # Agent config
    agent_config: AgentConfig = field(default_factory=AgentConfig)
    
    # Network config
    network_config: NetworkConfig = field(default_factory=NetworkConfig)
    
    # Economy config
    transaction_cost: float = 0.05
    production_rate: float = 1.0
    
    # Initial conditions
    initial_karma: float = 100.0
    
    # Strategy mix (strategy_name -> fraction)
    strategy_mix: Dict[str, float] = field(default_factory=lambda: {
        'rational': 0.3,
        'reciprocal': 0.25,
        'altruist': 0.1,
        'exploiter': 0.1,
        'learned': 0.15,
        'human_like': 0.1,
    })
    
    @classmethod
    def from_yaml(cls, path: str) -> 'SimulationConfig':
        """Load config from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        config = cls()
        
        # Load simulation settings
        sim = data.get('simulation', {})
        config.seed = sim.get('seed', config.seed)
        config.timesteps = sim.get('default_timesteps', config.timesteps)
        config.checkpoint_interval = sim.get('checkpoint_interval', config.checkpoint_interval)
        
        # Load agent settings
        agent = data.get('agent', {})
        config.initial_karma = agent.get('initial_karma', config.initial_karma)
        
        utility = agent.get('utility', {})
        config.agent_config.karma_weight = utility.get('karma_weight', 1.0)
        config.agent_config.trust_weight = utility.get('trust_weight', 0.5)
        config.agent_config.effort_cost = utility.get('effort_cost', 0.8)
        
        decision = agent.get('decision', {})
        config.agent_config.threshold = decision.get('threshold', 0.3)
        config.agent_config.noise = decision.get('noise', 0.1)
        
        trust = agent.get('trust', {})
        config.agent_config.trust_decay = trust.get('decay', 0.9)
        config.agent_config.initial_trust = trust.get('initial', 0.5)
        
        # Load economy settings
        economy = data.get('economy', {})
        config.transaction_cost = economy.get('transaction_cost', 0.05)
        config.production_rate = economy.get('production_rate', 1.0)
        
        # Load network settings
        network = data.get('network', {})
        network_type_str = network.get('type', 'watts_strogatz')
        config.network_config.network_type = NetworkType(network_type_str)
        config.network_config.initial_density = network.get('initial_density', 0.1)
        config.network_config.rewiring_probability = network.get('rewiring_probability', 0.1)
        config.network_config.edge_decay = network.get('edge_decay', 0.01)
        
        # Load population settings
        population = data.get('population', {})
        config.n_agents = population.get('n_agents', config.n_agents)
        config.strategy_mix = population.get('strategy_mix', config.strategy_mix)
        
        return config


@dataclass
class TimeseriesMetrics:
    """Metrics recorded at each timestep."""
    timestep: int
    avg_karma: float
    karma_std: float
    gini: float
    avg_trust: float
    transaction_count: int
    transaction_volume: float
    avg_price: float
    network_edges: int
    network_clustering: float
    strategy_counts: Dict[str, int] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            'timestep': self.timestep,
            'avg_karma': self.avg_karma,
            'karma_std': self.karma_std,
            'gini': self.gini,
            'avg_trust': self.avg_trust,
            'transaction_count': self.transaction_count,
            'transaction_volume': self.transaction_volume,
            'avg_price': self.avg_price,
            'network_edges': self.network_edges,
            'network_clustering': self.network_clustering,
            'strategy_counts': self.strategy_counts,
        }


class World:
    """
    The simulation world orchestrating all components.
    
    Main loop:
    1. Agents make production decisions
    2. Agents post market orders
    3. Market clears, transactions execute
    4. Trust/reputation update
    5. Network evolves
    6. Metrics recorded
    7. (Optional) External shocks applied
    """
    
    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()
        
        # Random state
        self.rng = np.random.default_rng(self.config.seed)
        
        # Core components
        self.agents: Dict[int, Agent] = {}
        self.economy = Economy(
            transaction_cost=self.config.transaction_cost,
            production_rate=self.config.production_rate,
        )
        self.network = SocialNetwork(self.config.network_config)
        
        # Strategy registry
        self._strategy_registry: Dict[str, Type] = {}
        
        # Metrics history
        self.metrics_history: List[TimeseriesMetrics] = []
        
        # Current timestep
        self.timestep = 0
        
        # Shock callbacks
        self._shocks: List[Callable[['World', int], None]] = []
        
        # Intervention callbacks
        self._interventions: List[Callable[['World', int], None]] = []
    
    def register_strategy(self, name: str, strategy_class: Type):
        """Register a strategy class for use in simulations."""
        self._strategy_registry[name] = strategy_class
    
    def initialize(self):
        """Initialize the world with agents and network."""
        # Reset
        self.agents = {}
        self.economy.reset()
        self.timestep = 0
        self.metrics_history = []
        
        # Create agents with strategies based on mix
        agent_ids = []
        
        for strategy_name, fraction in self.config.strategy_mix.items():
            n_with_strategy = int(self.config.n_agents * fraction)
            strategy_class = self._strategy_registry.get(strategy_name)
            
            for _ in range(n_with_strategy):
                strategy = strategy_class() if strategy_class else None
                agent = Agent(
                    strategy=strategy,
                    config=self.config.agent_config,
                    initial_karma=self.config.initial_karma,
                )
                agent.created_at = self.timestep
                self.agents[agent.id] = agent
                agent_ids.append(agent.id)
        
        # Fill remaining agents (due to rounding) with rational
        while len(self.agents) < self.config.n_agents:
            strategy_class = self._strategy_registry.get('rational')
            strategy = strategy_class() if strategy_class else None
            agent = Agent(
                strategy=strategy,
                config=self.config.agent_config,
                initial_karma=self.config.initial_karma,
            )
            agent.created_at = self.timestep
            self.agents[agent.id] = agent
            agent_ids.append(agent.id)
        
        # Initialize network
        self.network.initialize(agent_ids, seed=self.config.seed)
    
    def step(self) -> TimeseriesMetrics:
        """
        Execute one timestep of the simulation.
        Returns metrics for this timestep.
        """
        # 1. Production phase
        for agent in self.agents.values():
            self.economy.produce(agent)
        
        # 2. Market order phase
        market_state = self.economy.get_market_state()
        
        for agent in self.agents.values():
            # Decide whether to post bid or ask
            neighbors = self.network.get_neighbors(agent.id)
            
            if neighbors and self.rng.random() < 0.5:
                # Post a bid (want help)
                price = agent.set_price(market_state) * 0.9  # Bid slightly lower
                self.economy.submit_order(agent, OrderType.BID, price)
            elif self.rng.random() < 0.3:
                # Post an ask (offer help)
                price = agent.set_price(market_state) * 1.1  # Ask slightly higher
                self.economy.submit_order(agent, OrderType.ASK, price)
        
        # 3. Market clearing
        transactions = self.economy.clear_market(self.agents)
        
        # 4. Update trust based on transactions
        for tx in transactions:
            buyer = self.agents.get(tx.buyer_id)
            seller = self.agents.get(tx.seller_id)
            if buyer and seller:
                # Positive outcome for successful transaction
                self.network.update_trust(
                    tx.buyer_id, tx.seller_id,
                    outcome=1.0,
                    decay=self.config.agent_config.trust_decay
                )
                self.network.record_interaction(tx.buyer_id, tx.seller_id, self.timestep)
        
        # 5. Network evolution
        karma_dict = {aid: agent.karma for aid, agent in self.agents.items()}
        self.network.evolve(karma_dict, self.timestep, self.rng)
        
        # Decay unused edges periodically
        if self.timestep % 100 == 0:
            self.network.decay_edges(self.timestep)
        
        # 6. Apply shocks
        for shock in self._shocks:
            shock(self, self.timestep)
        
        # 7. Apply interventions
        for intervention in self._interventions:
            intervention(self, self.timestep)
        
        # 8. Record metrics
        metrics = self._compute_metrics(transactions)
        self.metrics_history.append(metrics)
        
        # 9. Advance economy timestep
        self.economy.step()
        self.timestep += 1
        
        return metrics
    
    def run(
        self,
        timesteps: Optional[int] = None,
        progress_bar: bool = True,
        checkpoint_dir: Optional[str] = None,
    ) -> List[TimeseriesMetrics]:
        """
        Run the simulation for specified timesteps.
        
        Args:
            timesteps: Number of steps to run (defaults to config)
            progress_bar: Whether to show progress bar
            checkpoint_dir: Directory to save checkpoints
            
        Returns:
            List of metrics for each timestep
        """
        timesteps = timesteps or self.config.timesteps
        
        iterator = range(timesteps)
        if progress_bar:
            iterator = tqdm(iterator, desc="Simulating", unit="step")
        
        for t in iterator:
            metrics = self.step()
            
            # Checkpoint
            if checkpoint_dir and t % self.config.checkpoint_interval == 0:
                self.save_checkpoint(checkpoint_dir, t)
        
        return self.metrics_history
    
    def _compute_metrics(self, transactions: List) -> TimeseriesMetrics:
        """Compute metrics for current timestep."""
        karmas = np.array([a.karma for a in self.agents.values()])
        
        # Compute Gini coefficient
        gini = self._compute_gini(karmas)
        
        # Compute average trust
        trust_values = []
        for agent in self.agents.values():
            for other_id in self.network.get_neighbors(agent.id):
                trust_values.append(self.network.get_trust(agent.id, other_id))
        avg_trust = np.mean(trust_values) if trust_values else 0.5
        
        # Strategy counts
        strategy_counts = {}
        for agent in self.agents.values():
            if agent.strategy is not None:
                name = agent.strategy.__class__.__name__
                strategy_counts[name] = strategy_counts.get(name, 0) + 1
        
        return TimeseriesMetrics(
            timestep=self.timestep,
            avg_karma=float(np.mean(karmas)),
            karma_std=float(np.std(karmas)),
            gini=gini,
            avg_trust=float(avg_trust),
            transaction_count=len(transactions),
            transaction_volume=sum(tx.price * tx.quantity for tx in transactions),
            avg_price=self.economy.get_average_price(),
            network_edges=self.network.graph.number_of_edges(),
            network_clustering=self.network.get_clustering_coefficient(),
            strategy_counts=strategy_counts,
        )
    
    @staticmethod
    def _compute_gini(values: np.ndarray) -> float:
        """Compute Gini coefficient."""
        values = np.array(values)
        values = values - values.min()  # Shift to non-negative
        
        if values.sum() == 0:
            return 0.0
        
        sorted_values = np.sort(values)
        n = len(values)
        cumsum = np.cumsum(sorted_values)
        
        return (2 * np.sum((np.arange(1, n + 1) * sorted_values)) - (n + 1) * cumsum[-1]) / (n * cumsum[-1])
    
    def add_shock(self, shock_fn: Callable[['World', int], None]):
        """Add a shock function to be called each timestep."""
        self._shocks.append(shock_fn)
    
    def remove_shock(self, shock_fn: Callable[['World', int], None]):
        """Remove a shock function."""
        if shock_fn in self._shocks:
            self._shocks.remove(shock_fn)
    
    def add_intervention(self, intervention_fn: Callable[['World', int], None]):
        """Add an intervention function."""
        self._interventions.append(intervention_fn)
    
    def inject_agents(
        self,
        n_agents: int,
        strategy_name: str,
        initial_karma: Optional[float] = None,
    ):
        """Inject new agents into the simulation."""
        strategy_class = self._strategy_registry.get(strategy_name)
        karma = initial_karma if initial_karma is not None else self.config.initial_karma
        
        new_ids = []
        for _ in range(n_agents):
            strategy = strategy_class() if strategy_class else None
            agent = Agent(
                strategy=strategy,
                config=self.config.agent_config,
                initial_karma=karma,
            )
            agent.created_at = self.timestep
            self.agents[agent.id] = agent
            new_ids.append(agent.id)
        
        # Connect new agents to network
        existing_ids = [aid for aid in self.agents.keys() if aid not in new_ids]
        for new_id in new_ids:
            # Connect to random existing agents
            n_connections = min(5, len(existing_ids))
            connections = self.rng.choice(existing_ids, size=n_connections, replace=False)
            self.network.add_agent(new_id, connect_to=list(connections))
    
    def remove_agents(self, agent_ids: List[int]):
        """Remove agents from the simulation."""
        for aid in agent_ids:
            if aid in self.agents:
                del self.agents[aid]
                self.network.remove_agent(aid)
    
    def save_checkpoint(self, directory: str, timestep: int):
        """Save simulation checkpoint."""
        os.makedirs(directory, exist_ok=True)
        
        checkpoint = {
            'timestep': timestep,
            'config': {
                'seed': self.config.seed,
                'n_agents': self.config.n_agents,
                'timesteps': self.config.timesteps,
            },
            'agents': {
                aid: agent.get_state() for aid, agent in self.agents.items()
            },
            'economy': self.economy.get_statistics(),
            'network': self.network.get_statistics(),
        }
        
        path = os.path.join(directory, f'checkpoint_{timestep:06d}.json')
        with open(path, 'w') as f:
            json.dump(checkpoint, f, indent=2)
    
    def get_final_state(self) -> dict:
        """Get final simulation state for analysis."""
        karmas = np.array([a.karma for a in self.agents.values()])
        
        return {
            'timesteps_run': self.timestep,
            'n_agents': len(self.agents),
            'karma_distribution': {
                'mean': float(np.mean(karmas)),
                'std': float(np.std(karmas)),
                'min': float(np.min(karmas)),
                'max': float(np.max(karmas)),
                'gini': self._compute_gini(karmas),
            },
            'economy': self.economy.get_statistics(),
            'network': self.network.get_statistics(),
            'metrics_history_length': len(self.metrics_history),
        }
    
    def get_karma_distribution(self) -> np.ndarray:
        """Get current karma distribution."""
        return np.array([a.karma for a in self.agents.values()])
    
    def get_agent_states(self) -> List[dict]:
        """Get states of all agents."""
        return [agent.get_state() for agent in self.agents.values()]
    
    def __repr__(self):
        return f"World(agents={len(self.agents)}, timestep={self.timestep})"
