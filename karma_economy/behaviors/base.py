"""
Base strategy interface for Karma Economy agents.

All behavioral strategies must implement this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Dict, Any

if TYPE_CHECKING:
    from karma_economy.core.agent import Agent


class Strategy(ABC):
    """
    Abstract base class for agent strategies.
    
    Strategies determine how agents decide to help others
    and what prices they set in the market.
    """
    
    @abstractmethod
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """
        Decide whether to help another agent.
        
        Args:
            agent: The agent making the decision (self)
            requester: The agent requesting help
            context: Additional context (reward, cost, market state)
            
        Returns:
            True if willing to help, False otherwise
        """
        pass
    
    @abstractmethod
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """
        Determine asking price for help.
        
        Args:
            agent: The agent setting the price (self)
            market_state: Current market conditions
            
        Returns:
            Price to charge for help
        """
        pass
    
    def update(self, agent: 'Agent', outcome: float, context: Dict[str, Any]):
        """
        Update strategy based on interaction outcome.
        
        Override this for learning strategies.
        
        Args:
            agent: The agent that interacted
            outcome: Result of the interaction (-1 to 1)
            context: Additional context
        """
        pass
    
    def reset(self):
        """Reset strategy state. Override for stateful strategies."""
        pass
    
    def get_state(self) -> Dict[str, Any]:
        """Get strategy state for serialization."""
        return {'name': self.__class__.__name__}
    
    def __repr__(self):
        return f"{self.__class__.__name__}()"
