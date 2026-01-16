"""
Agent cognitive architecture for Karma Economy.

Each agent has:
- Karma: accumulated reputation currency
- Reputation: public signal derived from karma and trust
- Trust map: per-agent trust levels
- Strategy: decision-making behavior
- Memory: circular buffer of past interactions
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Dict, List, Tuple
from enum import Enum

# Try to import numba for JIT compilation, but make it optional
try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Create a no-op decorator
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

if TYPE_CHECKING:
    from karma_economy.behaviors.base import Strategy


class InteractionOutcome(Enum):
    """Possible outcomes of an interaction."""
    POSITIVE = 1      # Successful reciprocal exchange
    NEUTRAL = 0       # No interaction
    NEGATIVE = -1     # Betrayal or defection


@dataclass
class Memory:
    """Circular buffer for interaction history."""
    capacity: int = 100
    _buffer: List[Tuple[int, InteractionOutcome, float]] = field(default_factory=list)
    _index: int = 0
    
    def add(self, partner_id: int, outcome: InteractionOutcome, karma_delta: float):
        """Record an interaction."""
        entry = (partner_id, outcome, karma_delta)
        if len(self._buffer) < self.capacity:
            self._buffer.append(entry)
        else:
            self._buffer[self._index] = entry
        self._index = (self._index + 1) % self.capacity
    
    def get_history_with(self, partner_id: int) -> List[Tuple[InteractionOutcome, float]]:
        """Get all interactions with a specific partner."""
        return [(o, k) for pid, o, k in self._buffer if pid == partner_id]
    
    def get_recent(self, n: int = 10) -> List[Tuple[int, InteractionOutcome, float]]:
        """Get the n most recent interactions."""
        if len(self._buffer) <= n:
            return list(self._buffer)
        # Handle circular buffer
        if self._index >= n:
            return self._buffer[self._index - n:self._index]
        else:
            return self._buffer[-(n - self._index):] + self._buffer[:self._index]


@dataclass
class AgentConfig:
    """Configuration for agent behavior."""
    # Utility function weights
    karma_weight: float = 1.0       # α
    trust_weight: float = 0.5       # β  
    effort_cost: float = 0.8        # γ
    
    # Decision parameters
    threshold: float = 0.3
    noise: float = 0.1
    
    # Trust dynamics
    trust_decay: float = 0.9        # λ
    initial_trust: float = 0.5
    min_trust: float = 0.0
    max_trust: float = 1.0
    
    # Learning
    learning_rate: float = 0.1


class Agent:
    """
    An agent in the karma economy.
    
    Agents make decisions about helping others based on their strategy,
    accumulate karma through transactions, and maintain trust relationships.
    """
    
    _id_counter = 0
    
    def __init__(
        self,
        strategy: Optional['Strategy'] = None,
        config: Optional[AgentConfig] = None,
        initial_karma: float = 100.0,
    ):
        # Unique identifier
        Agent._id_counter += 1
        self.id = Agent._id_counter
        
        # Core state
        self.karma = initial_karma
        self.config = config or AgentConfig()
        self.strategy = strategy
        
        # Trust map: other_agent_id -> trust level
        self._trust_map: Dict[int, float] = {}
        
        # Memory of interactions
        self.memory = Memory(capacity=100)
        
        # Tracking
        self.total_given = 0.0
        self.total_received = 0.0
        self.n_interactions = 0
        self.created_at = 0  # Timestep when created
    
    @property
    def reputation(self) -> float:
        """
        Public reputation signal.
        R(agent) = log(1 + karma) * avg_trust_received
        """
        avg_trust = np.mean(list(self._trust_map.values())) if self._trust_map else 0.5
        return np.log1p(max(0, self.karma)) * avg_trust
    
    def get_trust(self, other_id: int) -> float:
        """Get trust level for another agent."""
        return self._trust_map.get(other_id, self.config.initial_trust)
    
    def set_trust(self, other_id: int, trust: float):
        """Set trust level for another agent."""
        self._trust_map[other_id] = np.clip(
            trust, 
            self.config.min_trust, 
            self.config.max_trust
        )
    
    def update_trust(self, other_id: int, outcome: InteractionOutcome):
        """
        Update trust using exponential moving average.
        T(i→j)' = λ * T(i→j) + (1-λ) * outcome
        """
        current_trust = self.get_trust(other_id)
        outcome_value = outcome.value  # -1, 0, or 1
        
        # Normalize outcome to [0, 1] range
        normalized_outcome = (outcome_value + 1) / 2
        
        new_trust = (
            self.config.trust_decay * current_trust + 
            (1 - self.config.trust_decay) * normalized_outcome
        )
        self.set_trust(other_id, new_trust)
    
    def compute_utility(self) -> float:
        """
        Compute current utility.
        U(a) = α*karma + β*Σ(trust_received) - γ*effort_spent
        """
        trust_sum = sum(self._trust_map.values())
        return (
            self.config.karma_weight * self.karma +
            self.config.trust_weight * trust_sum -
            self.config.effort_cost * self.total_given
        )
    
    def decide_to_help(self, requester: 'Agent', context: dict) -> bool:
        """
        Decide whether to help another agent.
        Delegates to strategy if available, otherwise uses default logic.
        """
        if self.strategy is not None:
            return self.strategy.decide_to_help(self, requester, context)
        
        # Default: help if expected reciprocity is positive
        trust = self.get_trust(requester.id)
        expected_return = trust * context.get('reward', 10.0)
        cost = context.get('cost', 5.0)
        
        # Add noise for exploration
        noise = np.random.normal(0, self.config.noise)
        
        return (expected_return - cost + noise) > self.config.threshold
    
    def set_price(self, market_state: dict) -> float:
        """
        Determine asking price for help.
        Delegates to strategy if available.
        """
        if self.strategy is not None:
            return self.strategy.set_price(self, market_state)
        
        # Default: base price adjusted by reputation
        base_price = market_state.get('average_price', 10.0)
        reputation_factor = 1 + 0.1 * np.log1p(self.reputation)
        return base_price * reputation_factor
    
    def receive_karma(self, amount: float, from_agent: Optional['Agent'] = None):
        """Receive karma from a transaction or reward."""
        self.karma += amount
        self.total_received += amount
        self.n_interactions += 1
        
        if from_agent is not None:
            self.memory.add(from_agent.id, InteractionOutcome.POSITIVE, amount)
            self.update_trust(from_agent.id, InteractionOutcome.POSITIVE)
    
    def spend_karma(self, amount: float, to_agent: Optional['Agent'] = None) -> bool:
        """Spend karma on a transaction."""
        if self.karma < amount:
            return False
        
        self.karma -= amount
        self.total_given += amount
        self.n_interactions += 1
        
        if to_agent is not None:
            self.memory.add(to_agent.id, InteractionOutcome.POSITIVE, -amount)
        
        return True
    
    def record_betrayal(self, betrayer: 'Agent'):
        """Record when another agent betrays trust."""
        self.memory.add(betrayer.id, InteractionOutcome.NEGATIVE, 0)
        self.update_trust(betrayer.id, InteractionOutcome.NEGATIVE)
    
    def get_state(self) -> dict:
        """Get agent state as dictionary for observation."""
        return {
            'id': self.id,
            'karma': self.karma,
            'reputation': self.reputation,
            'avg_trust': np.mean(list(self._trust_map.values())) if self._trust_map else 0.5,
            'n_connections': len(self._trust_map),
            'total_given': self.total_given,
            'total_received': self.total_received,
            'n_interactions': self.n_interactions,
        }
    
    def __repr__(self):
        return f"Agent(id={self.id}, karma={self.karma:.1f}, rep={self.reputation:.2f})"


# Numba-optimized utility functions for batch operations
@jit(nopython=True)
def compute_utilities_batch(
    karmas: np.ndarray,
    trust_sums: np.ndarray,
    totals_given: np.ndarray,
    karma_weight: float,
    trust_weight: float,
    effort_cost: float
) -> np.ndarray:
    """Compute utilities for multiple agents at once."""
    return (
        karma_weight * karmas +
        trust_weight * trust_sums -
        effort_cost * totals_given
    )


@jit(nopython=True)
def sigmoid(x: float) -> float:
    """Sigmoid function for decision probabilities."""
    return 1.0 / (1.0 + np.exp(-x))


@jit(nopython=True)
def update_trust_batch(
    current_trusts: np.ndarray,
    outcomes: np.ndarray,
    decay: float
) -> np.ndarray:
    """Update trust values for multiple relationships."""
    # Normalize outcomes from [-1, 1] to [0, 1]
    normalized = (outcomes + 1) / 2
    return decay * current_trusts + (1 - decay) * normalized
