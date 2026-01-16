"""
Human-like strategy: Calibrated to behavioral economics findings.

Implements cognitive biases and heuristics from behavioral research:
- Loss aversion
- Hyperbolic discounting
- Inequity aversion (Fehr-Schmidt)
- Status quo bias
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Dict, Any

from karma_economy.behaviors.base import Strategy

if TYPE_CHECKING:
    from karma_economy.core.agent import Agent


class HumanLikeStrategy(Strategy):
    """
    Strategy calibrated to human behavioral biases.
    
    Incorporates:
    - Loss aversion (2.25x weight on losses vs gains)
    - Inequity aversion (dislike both advantageous and disadvantageous inequity)
    - Reciprocity (positive and negative)
    - Noise in decisions (bounded rationality)
    """
    
    def __init__(
        self,
        loss_aversion: float = 2.25,
        alpha: float = 0.5,  # Disadvantageous inequity aversion
        beta: float = 0.25,  # Advantageous inequity aversion
        reciprocity_weight: float = 0.5,
        noise: float = 0.2,
    ):
        """
        Args:
            loss_aversion: Kahneman-Tversky loss aversion coefficient
            alpha: Fehr-Schmidt parameter for disadvantageous inequity
            beta: Fehr-Schmidt parameter for advantageous inequity
            reciprocity_weight: Weight on past reciprocity vs pure utility
            noise: Decision noise (bounded rationality)
        """
        self.loss_aversion = loss_aversion
        self.alpha = alpha
        self.beta = beta
        self.reciprocity_weight = reciprocity_weight
        self.noise = noise
        
        self._rng = np.random.default_rng()
        
        # Track reciprocity history
        self._received_help: Dict[int, float] = {}  # partner_id -> total help received
        self._given_help: Dict[int, float] = {}  # partner_id -> total help given
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """
        Human-like decision incorporating multiple biases.
        """
        # Base expected utility calculation
        reward = context.get('reward', 10.0)
        cost = context.get('cost', 5.0)
        trust = agent.get_trust(requester.id)
        
        expected_gain = reward * trust
        expected_loss = cost
        
        # Loss aversion: losses loom larger than gains
        utility = expected_gain - self.loss_aversion * expected_loss
        
        # Inequity aversion: disutility from being unequal
        karma_diff = requester.karma - agent.karma
        if karma_diff > 0:
            # Other has more: disadvantageous inequity
            inequity_disutility = self.alpha * karma_diff * 0.01
        else:
            # We have more: advantageous inequity
            inequity_disutility = self.beta * abs(karma_diff) * 0.01
        
        # Reciprocity: factor in past exchanges
        help_received = self._received_help.get(requester.id, 0)
        help_given = self._given_help.get(requester.id, 0)
        reciprocity_score = help_received - help_given  # Positive if they helped more
        
        # Combined utility
        total_utility = (
            (1 - self.reciprocity_weight) * (utility - inequity_disutility) +
            self.reciprocity_weight * reciprocity_score
        )
        
        # Add noise (bounded rationality)
        total_utility += self._rng.normal(0, self.noise)
        
        return total_utility > 0
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """
        Human-like pricing with anchoring bias.
        Anchors on recent average price.
        """
        base_price = market_state.get('average_price', 10.0)
        
        # Small random adjustment (anchoring with noise)
        adjustment = self._rng.normal(1.0, 0.1)
        
        return base_price * adjustment
    
    def update(self, agent: 'Agent', outcome: float, context: Dict[str, Any]):
        """Track reciprocity history."""
        partner_id = context.get('partner_id')
        if partner_id is None:
            return
        
        if context.get('received_help', False):
            current = self._received_help.get(partner_id, 0)
            self._received_help[partner_id] = current + abs(outcome)
        
        if context.get('gave_help', False):
            current = self._given_help.get(partner_id, 0)
            self._given_help[partner_id] = current + abs(outcome)
    
    def reset(self):
        """Clear history."""
        self._received_help.clear()
        self._given_help.clear()
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'HumanLikeStrategy',
            'loss_aversion': self.loss_aversion,
            'alpha': self.alpha,
            'beta': self.beta,
            'reciprocity_weight': self.reciprocity_weight,
            'noise': self.noise,
            'n_relationships': len(self._received_help),
        }


class ProspectTheoryAgent(Strategy):
    """
    Agent based on Kahneman-Tversky prospect theory.
    
    Uses value function: v(x) = x^α if x >= 0, -λ(-x)^β if x < 0
    And probability weighting: w(p) = p^γ / (p^γ + (1-p)^γ)^(1/γ)
    """
    
    def __init__(
        self,
        alpha: float = 0.88,  # Diminishing sensitivity for gains
        beta: float = 0.88,   # Diminishing sensitivity for losses
        lambda_: float = 2.25,  # Loss aversion
        gamma: float = 0.65,  # Probability weighting
    ):
        self.alpha = alpha
        self.beta = beta
        self.lambda_ = lambda_
        self.gamma = gamma
        self._rng = np.random.default_rng()
    
    def _value(self, x: float) -> float:
        """Prospect theory value function."""
        if x >= 0:
            return x ** self.alpha
        else:
            return -self.lambda_ * ((-x) ** self.beta)
    
    def _weight(self, p: float) -> float:
        """Probability weighting function."""
        if p == 0 or p == 1:
            return p
        pg = p ** self.gamma
        return pg / ((pg + (1 - p) ** self.gamma) ** (1 / self.gamma))
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """Decision based on prospect theory."""
        reward = context.get('reward', 10.0)
        cost = context.get('cost', 5.0)
        trust = agent.get_trust(requester.id)  # Probability of reciprocation
        
        # Expected value under prospect theory
        gain_value = self._value(reward)
        loss_value = self._value(-cost)
        
        weighted_gain = self._weight(trust) * gain_value
        weighted_loss = self._weight(1 - trust) * loss_value
        
        prospect_value = weighted_gain + weighted_loss
        
        # Add noise
        prospect_value += self._rng.normal(0, 0.1)
        
        return prospect_value > 0
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """Price conservatively due to loss aversion."""
        base_price = market_state.get('average_price', 10.0)
        return base_price * 1.1  # Slight premium
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'ProspectTheoryAgent',
            'alpha': self.alpha,
            'beta': self.beta,
            'lambda': self.lambda_,
            'gamma': self.gamma,
        }
