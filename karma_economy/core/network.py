"""
Network module for Karma Economy.

Manages the social network of agents including:
- Network topology (small-world, scale-free, etc.)
- Trust-weighted edges
- Network evolution dynamics
- Graph analysis utilities
"""

from __future__ import annotations

import numpy as np
import networkx as nx
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Set
from enum import Enum


class NetworkType(Enum):
    """Types of network topologies."""
    ERDOS_RENYI = "erdos_renyi"
    WATTS_STROGATZ = "watts_strogatz"
    BARABASI_ALBERT = "barabasi_albert"
    COMPLETE = "complete"


@dataclass
class NetworkConfig:
    """Configuration for network initialization and dynamics."""
    network_type: NetworkType = NetworkType.WATTS_STROGATZ
    initial_density: float = 0.1
    rewiring_probability: float = 0.1
    edge_decay: float = 0.01
    preferential_attachment_m: int = 3  # For BA networks
    small_world_k: int = 4  # For WS networks


class SocialNetwork:
    """
    Social network managing agent connections and trust relationships.
    
    Uses NetworkX graph with edge weights representing trust levels.
    Supports dynamic network evolution based on agent interactions.
    """
    
    def __init__(self, config: Optional[NetworkConfig] = None):
        self.config = config or NetworkConfig()
        self.graph = nx.Graph()
        self._trust_cache: Dict[Tuple[int, int], float] = {}
    
    def initialize(self, agent_ids: List[int], seed: Optional[int] = None):
        """
        Initialize network with given agents.
        Creates initial topology based on config.
        """
        n = len(agent_ids)
        if n == 0:
            return
        
        rng = np.random.default_rng(seed)
        
        # Create base topology
        if self.config.network_type == NetworkType.ERDOS_RENYI:
            base_graph = nx.erdos_renyi_graph(
                n, 
                self.config.initial_density,
                seed=seed
            )
        elif self.config.network_type == NetworkType.WATTS_STROGATZ:
            k = min(self.config.small_world_k, n - 1)
            if k < 2:
                k = 2
            base_graph = nx.watts_strogatz_graph(
                n, k,
                self.config.rewiring_probability,
                seed=seed
            )
        elif self.config.network_type == NetworkType.BARABASI_ALBERT:
            m = min(self.config.preferential_attachment_m, n - 1)
            if m < 1:
                m = 1
            base_graph = nx.barabasi_albert_graph(n, m, seed=seed)
        else:  # COMPLETE
            base_graph = nx.complete_graph(n)
        
        # Relabel nodes to agent IDs
        mapping = {i: agent_ids[i] for i in range(n)}
        self.graph = nx.relabel_nodes(base_graph, mapping)
        
        # Initialize edge weights (trust) to 0.5
        for u, v in self.graph.edges():
            self.graph[u][v]['trust'] = 0.5
            self.graph[u][v]['last_interaction'] = 0
            self.graph[u][v]['n_interactions'] = 0
    
    def add_agent(self, agent_id: int, connect_to: Optional[List[int]] = None):
        """Add a new agent to the network."""
        self.graph.add_node(agent_id)
        
        if connect_to:
            for other_id in connect_to:
                if other_id in self.graph:
                    self.add_edge(agent_id, other_id)
    
    def remove_agent(self, agent_id: int):
        """Remove an agent from the network."""
        if agent_id in self.graph:
            self.graph.remove_node(agent_id)
    
    def add_edge(self, agent1_id: int, agent2_id: int, trust: float = 0.5):
        """Add or update an edge between two agents."""
        self.graph.add_edge(
            agent1_id, agent2_id,
            trust=trust,
            last_interaction=0,
            n_interactions=0
        )
        self._invalidate_cache(agent1_id, agent2_id)
    
    def remove_edge(self, agent1_id: int, agent2_id: int):
        """Remove edge between two agents."""
        if self.graph.has_edge(agent1_id, agent2_id):
            self.graph.remove_edge(agent1_id, agent2_id)
            self._invalidate_cache(agent1_id, agent2_id)
    
    def get_trust(self, agent1_id: int, agent2_id: int) -> float:
        """Get trust level between two agents."""
        cache_key = (min(agent1_id, agent2_id), max(agent1_id, agent2_id))
        if cache_key in self._trust_cache:
            return self._trust_cache[cache_key]
        
        if self.graph.has_edge(agent1_id, agent2_id):
            trust = self.graph[agent1_id][agent2_id]['trust']
        else:
            trust = 0.0  # No connection = no trust
        
        self._trust_cache[cache_key] = trust
        return trust
    
    def set_trust(self, agent1_id: int, agent2_id: int, trust: float):
        """Set trust level between two agents."""
        trust = np.clip(trust, 0.0, 1.0)
        
        if not self.graph.has_edge(agent1_id, agent2_id):
            self.add_edge(agent1_id, agent2_id, trust)
        else:
            self.graph[agent1_id][agent2_id]['trust'] = trust
        
        self._invalidate_cache(agent1_id, agent2_id)
    
    def update_trust(self, agent1_id: int, agent2_id: int, outcome: float, decay: float = 0.9):
        """
        Update trust based on interaction outcome.
        Uses exponential moving average.
        """
        current = self.get_trust(agent1_id, agent2_id)
        if current == 0.0 and not self.graph.has_edge(agent1_id, agent2_id):
            # Create new edge on first interaction
            self.add_edge(agent1_id, agent2_id, 0.5)
            current = 0.5
        
        # Normalize outcome to [0, 1]
        normalized = (outcome + 1) / 2
        new_trust = decay * current + (1 - decay) * normalized
        self.set_trust(agent1_id, agent2_id, new_trust)
        
        # Update interaction count
        if self.graph.has_edge(agent1_id, agent2_id):
            self.graph[agent1_id][agent2_id]['n_interactions'] += 1
    
    def record_interaction(self, agent1_id: int, agent2_id: int, timestep: int):
        """Record that an interaction occurred."""
        if self.graph.has_edge(agent1_id, agent2_id):
            self.graph[agent1_id][agent2_id]['last_interaction'] = timestep
            self.graph[agent1_id][agent2_id]['n_interactions'] += 1
    
    def get_neighbors(self, agent_id: int) -> List[int]:
        """Get all connected agents."""
        if agent_id not in self.graph:
            return []
        return list(self.graph.neighbors(agent_id))
    
    def get_trusted_neighbors(self, agent_id: int, min_trust: float = 0.5) -> List[int]:
        """Get neighbors with trust above threshold."""
        neighbors = self.get_neighbors(agent_id)
        return [n for n in neighbors if self.get_trust(agent_id, n) >= min_trust]
    
    def decay_edges(self, timestep: int, decay_threshold: int = 1000):
        """
        Decay edges that haven't been used recently.
        Removes edges with trust below threshold.
        """
        edges_to_remove = []
        
        for u, v, data in self.graph.edges(data=True):
            # Decay trust on inactive edges
            time_since_interaction = timestep - data.get('last_interaction', 0)
            if time_since_interaction > decay_threshold:
                current_trust = data['trust']
                new_trust = current_trust * (1 - self.config.edge_decay)
                
                if new_trust < 0.1:
                    edges_to_remove.append((u, v))
                else:
                    data['trust'] = new_trust
        
        for u, v in edges_to_remove:
            self.remove_edge(u, v)
        
        return len(edges_to_remove)
    
    def evolve(self, agent_karmas: Dict[int, float], timestep: int, rng: np.random.Generator):
        """
        Evolve network topology based on agent properties.
        Implements preferential attachment by karma.
        """
        # Probability of new edge proportional to karma
        agent_ids = list(agent_karmas.keys())
        if len(agent_ids) < 2:
            return
        
        karmas = np.array([agent_karmas[aid] for aid in agent_ids])
        karmas = np.maximum(karmas, 0.1)  # Avoid zero
        probs = karmas / karmas.sum()
        
        # Each step, try to add a few new edges
        n_attempts = max(1, len(agent_ids) // 100)
        
        for _ in range(n_attempts):
            # Select two agents weighted by karma
            selected = rng.choice(agent_ids, size=2, replace=False, p=probs)
            a1, a2 = selected[0], selected[1]
            
            # Add edge if not exists
            if not self.graph.has_edge(a1, a2):
                self.add_edge(a1, a2, trust=0.5)
    
    def _invalidate_cache(self, agent1_id: int, agent2_id: int):
        """Invalidate trust cache for an edge."""
        cache_key = (min(agent1_id, agent2_id), max(agent1_id, agent2_id))
        self._trust_cache.pop(cache_key, None)
    
    # === Analysis Methods ===
    
    def get_clustering_coefficient(self) -> float:
        """Get global clustering coefficient."""
        return nx.average_clustering(self.graph, weight='trust')
    
    def get_average_path_length(self) -> float:
        """Get average shortest path length."""
        if not nx.is_connected(self.graph):
            # Use largest connected component
            largest_cc = max(nx.connected_components(self.graph), key=len)
            subgraph = self.graph.subgraph(largest_cc)
            return nx.average_shortest_path_length(subgraph)
        return nx.average_shortest_path_length(self.graph)
    
    def get_degree_distribution(self) -> np.ndarray:
        """Get degree distribution."""
        degrees = [d for n, d in self.graph.degree()]
        return np.array(degrees)
    
    def get_assortativity(self, karma_dict: Dict[int, float]) -> float:
        """Get assortativity by karma (do high-karma agents connect?)."""
        # Set karma as node attribute
        nx.set_node_attributes(self.graph, karma_dict, 'karma')
        return nx.numeric_assortativity_coefficient(self.graph, 'karma')
    
    def get_modularity(self) -> float:
        """Get community modularity using Louvain."""
        try:
            from networkx.algorithms.community import louvain_communities
            communities = louvain_communities(self.graph, weight='trust')
            return nx.community.modularity(self.graph, communities, weight='trust')
        except Exception:
            return 0.0
    
    def get_reciprocity_index(self) -> float:
        """
        Get bidirectional edge ratio.
        For undirected graph, this is based on trust symmetry.
        """
        total_trust = 0.0
        n_edges = 0
        
        for u, v, data in self.graph.edges(data=True):
            total_trust += data.get('trust', 0.5)
            n_edges += 1
        
        if n_edges == 0:
            return 0.0
        
        return total_trust / n_edges
    
    def get_statistics(self) -> dict:
        """Get comprehensive network statistics."""
        degrees = self.get_degree_distribution()
        
        return {
            'n_nodes': self.graph.number_of_nodes(),
            'n_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'avg_degree': float(np.mean(degrees)) if len(degrees) > 0 else 0,
            'max_degree': int(np.max(degrees)) if len(degrees) > 0 else 0,
            'clustering': self.get_clustering_coefficient(),
            'reciprocity': self.get_reciprocity_index(),
            'n_components': nx.number_connected_components(self.graph),
        }
    
    def get_adjacency_matrix(self, weight: str = 'trust') -> np.ndarray:
        """Get weighted adjacency matrix."""
        return nx.to_numpy_array(self.graph, weight=weight)
    
    def copy(self) -> 'SocialNetwork':
        """Create a deep copy of the network."""
        new_network = SocialNetwork(self.config)
        new_network.graph = self.graph.copy()
        new_network._trust_cache = self._trust_cache.copy()
        return new_network
    
    def __repr__(self):
        return f"SocialNetwork(nodes={self.graph.number_of_nodes()}, edges={self.graph.number_of_edges()})"
