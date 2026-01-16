"""
Altruist strategy: Unconditional givers.

Agents always help regardless of expected return.
Represents pure prosocial behavior.
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Dict, Any

from karma_economy.behaviors.base import Strategy

if TYPE_CHECKING:
    from karma_economy.core.agent import Agent


class AltruistStrategy(Strategy):
    """
    Unconditional cooperation.
    
    Always helps others regardless of cost or expected reciprocity.
    Represents idealized prosocial agents.
    """
    
    def __init__(self, generosity: float = 1.0):
        """
        Args:
            generosity: Probability of helping (1.0 = always helps)
        """
        self.generosity = generosity
        self._rng = np.random.default_rng()
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """Always help (with probability = generosity)."""
        return self._rng.random() < self.generosity
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """
        Set below-market price to maximize helping.
        Altruists are willing to help at a discount.
        """
        base_price = market_state.get('average_price', 10.0)
        # 30% discount
        return base_price * 0.7
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'AltruistStrategy',
            'generosity': self.generosity,
        }


class ConditionalAltruist(Strategy):
    """
    Altruist who only helps those in need.
    
    Helps agents with below-average karma.
    """
    
    def __init__(self, need_threshold: float = 0.5):
        """
        Args:
            need_threshold: Help if requester's karma is below this percentile
        """
        self.need_threshold = need_threshold
        self._avg_karma = 100.0  # Updated based on observations
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """Help those below average karma."""
        return requester.karma < self._avg_karma * self.need_threshold
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """Low price to help those in need."""
        base_price = market_state.get('average_price', 10.0)
        return base_price * 0.5
    
    def update(self, agent: 'Agent', outcome: float, context: Dict[str, Any]):
        """Update average karma estimate."""
        observed_karma = context.get('partner_karma')
        if observed_karma is not None:
            # Exponential moving average
            self._avg_karma = 0.9 * self._avg_karma + 0.1 * observed_karma
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'ConditionalAltruist',
            'need_threshold': self.need_threshold,
            'avg_karma_estimate': self._avg_karma,
        }
