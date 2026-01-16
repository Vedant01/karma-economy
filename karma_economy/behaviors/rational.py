"""
Rational strategy: Pure utility maximizers.

Agents help only when expected return exceeds cost.
No altruism, pure self-interest.
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Dict, Any

from karma_economy.behaviors.base import Strategy

if TYPE_CHECKING:
    from karma_economy.core.agent import Agent


class RationalStrategy(Strategy):
    """
    Pure expected utility maximization.
    
    Decision rule: Help if E[return] > cost
    Where E[return] = trust(requester) * expected_reward
    """
    
    def __init__(self, risk_aversion: float = 1.0):
        """
        Args:
            risk_aversion: Coefficient for risk adjustment (>1 = risk averse)
        """
        self.risk_aversion = risk_aversion
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """Help only if expected utility is positive."""
        # Get trust in requester
        trust = agent.get_trust(requester.id)
        
        # Expected reward (discounted by trust)
        expected_reward = context.get('reward', 10.0) * trust
        
        # Cost of helping
        cost = context.get('cost', 5.0)
        
        # Risk-adjusted expected utility
        expected_utility = expected_reward - cost * self.risk_aversion
        
        return expected_utility > 0
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """
        Set price to maximize expected revenue.
        Price based on reputation and market conditions.
        """
        base_price = market_state.get('average_price', 10.0)
        
        # Adjust for reputation (higher rep = can charge more)
        reputation_factor = 1 + 0.1 * np.log1p(agent.reputation)
        
        # Adjust for market volatility (higher vol = higher price as risk premium)
        volatility = market_state.get('volatility', 0)
        volatility_premium = 1 + 0.05 * volatility
        
        return base_price * reputation_factor * volatility_premium
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'RationalStrategy',
            'risk_aversion': self.risk_aversion,
        }
