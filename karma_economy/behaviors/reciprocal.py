"""
Reciprocal strategy: Tit-for-tat with forgiveness.

Agents cooperate with those who have cooperated with them.
Includes forgiveness mechanism to escape defection cycles.
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Dict, Any, Optional
from collections import defaultdict

from karma_economy.behaviors.base import Strategy

if TYPE_CHECKING:
    from karma_economy.core.agent import Agent


class ReciprocalStrategy(Strategy):
    """
    Tit-for-tat with forgiveness.
    
    - Start by cooperating
    - Copy partner's last action
    - Occasionally forgive defection to break cycles
    """
    
    def __init__(
        self,
        forgiveness_prob: float = 0.1,
        initial_cooperation: bool = True,
        memory_weight: float = 0.7,
    ):
        """
        Args:
            forgiveness_prob: Probability of forgiving defection
            initial_cooperation: Whether to cooperate on first interaction
            memory_weight: Weight on recent vs historical interactions
        """
        self.forgiveness_prob = forgiveness_prob
        self.initial_cooperation = initial_cooperation
        self.memory_weight = memory_weight
        
        # Track per-partner history: partner_id -> list of (cooperated, timestep)
        self._history: Dict[int, list] = defaultdict(list)
        self._rng = np.random.default_rng()
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """
        Decide based on requester's past behavior toward us.
        """
        partner_id = requester.id
        
        # First interaction: use initial cooperation
        if partner_id not in self._history or len(self._history[partner_id]) == 0:
            return self.initial_cooperation
        
        # Get partner's recent behavior
        history = self._history[partner_id]
        
        # Weighted average of recent interactions
        if len(history) == 1:
            partner_cooperated = history[-1][0]
        else:
            # More weight on recent interactions
            recent = history[-1][0]
            historical = np.mean([h[0] for h in history[:-1]])
            partner_cooperated = self.memory_weight * recent + (1 - self.memory_weight) * historical
        
        # Tit-for-tat: cooperate if they did
        if partner_cooperated > 0.5:
            return True
        
        # Forgiveness: sometimes cooperate anyway
        if self._rng.random() < self.forgiveness_prob:
            return True
        
        return False
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """Set price based on average market + small premium for reciprocity."""
        base_price = market_state.get('average_price', 10.0)
        
        # Slight discount to encourage reciprocal relationships
        return base_price * 0.95
    
    def update(self, agent: 'Agent', outcome: float, context: Dict[str, Any]):
        """Record interaction outcome."""
        partner_id = context.get('partner_id')
        timestep = context.get('timestep', 0)
        
        if partner_id is not None:
            # Outcome > 0 means they cooperated
            cooperated = outcome > 0
            self._history[partner_id].append((cooperated, timestep))
            
            # Keep only last 50 interactions per partner
            if len(self._history[partner_id]) > 50:
                self._history[partner_id] = self._history[partner_id][-50:]
    
    def reset(self):
        """Clear history."""
        self._history.clear()
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'ReciprocalStrategy',
            'forgiveness_prob': self.forgiveness_prob,
            'initial_cooperation': self.initial_cooperation,
            'n_partners_tracked': len(self._history),
        }


class GenerousTitForTat(ReciprocalStrategy):
    """
    Generous tit-for-tat: more forgiving variant.
    """
    
    def __init__(self):
        super().__init__(
            forgiveness_prob=0.33,
            initial_cooperation=True,
            memory_weight=0.5,
        )


class GrimTrigger(Strategy):
    """
    Grim trigger: cooperate until defected against, then defect forever.
    """
    
    def __init__(self):
        self._defectors: set = set()  # Partners who have defected
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """Never help known defectors."""
        return requester.id not in self._defectors
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        return market_state.get('average_price', 10.0)
    
    def update(self, agent: 'Agent', outcome: float, context: Dict[str, Any]):
        """Mark defectors permanently."""
        if outcome < 0:
            partner_id = context.get('partner_id')
            if partner_id is not None:
                self._defectors.add(partner_id)
    
    def reset(self):
        self._defectors.clear()
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'GrimTrigger',
            'n_defectors': len(self._defectors),
        }
