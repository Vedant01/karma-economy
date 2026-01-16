"""
Economy module for Karma Economy.

Implements market mechanics including:
- Double auction market clearing
- Order book management
- Transaction execution
- Production function
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import Enum
from collections import defaultdict
import heapq

from karma_economy.core.agent import Agent


class OrderType(Enum):
    """Type of market order."""
    BID = "bid"   # Willing to pay karma for help
    ASK = "ask"   # Willing to provide help for karma


@dataclass
class Order:
    """A market order (bid or ask)."""
    agent_id: int
    order_type: OrderType
    price: float
    quantity: float = 1.0
    timestamp: int = 0
    
    def __lt__(self, other):
        """For heap ordering."""
        if self.order_type == OrderType.BID:
            # Higher bids have priority
            return self.price > other.price
        else:
            # Lower asks have priority
            return self.price < other.price


@dataclass
class Transaction:
    """Record of a completed transaction."""
    buyer_id: int
    seller_id: int
    price: float
    quantity: float
    timestamp: int
    success: bool = True
    
    def __repr__(self):
        return f"Tx(buyer={self.buyer_id}, seller={self.seller_id}, price={self.price:.2f})"


class OrderBook:
    """
    Order book for double auction market.
    Maintains sorted bids and asks for efficient matching.
    """
    
    def __init__(self):
        self.bids: List[Order] = []  # Max-heap (by price)
        self.asks: List[Order] = []  # Min-heap (by price)
        self._bid_count = 0
        self._ask_count = 0
    
    def add_bid(self, order: Order):
        """Add a bid order."""
        heapq.heappush(self.bids, order)
        self._bid_count += 1
    
    def add_ask(self, order: Order):
        """Add an ask order."""
        heapq.heappush(self.asks, order)
        self._ask_count += 1
    
    def get_best_bid(self) -> Optional[Order]:
        """Get highest bid."""
        return self.bids[0] if self.bids else None
    
    def get_best_ask(self) -> Optional[Order]:
        """Get lowest ask."""
        return self.asks[0] if self.asks else None
    
    def pop_best_bid(self) -> Optional[Order]:
        """Remove and return highest bid."""
        if self.bids:
            self._bid_count -= 1
            return heapq.heappop(self.bids)
        return None
    
    def pop_best_ask(self) -> Optional[Order]:
        """Remove and return lowest ask."""
        if self.asks:
            self._ask_count -= 1
            return heapq.heappop(self.asks)
        return None
    
    def can_match(self) -> bool:
        """Check if there's a matchable bid-ask pair."""
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid is None or best_ask is None:
            return False
        return best_bid.price >= best_ask.price
    
    def get_spread(self) -> Optional[float]:
        """Get bid-ask spread."""
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid is None or best_ask is None:
            return None
        return best_ask.price - best_bid.price
    
    def get_midpoint(self) -> Optional[float]:
        """Get midpoint price."""
        best_bid = self.get_best_bid()
        best_ask = self.get_best_ask()
        if best_bid is None or best_ask is None:
            return None
        return (best_bid.price + best_ask.price) / 2
    
    def clear(self):
        """Clear all orders."""
        self.bids = []
        self.asks = []
        self._bid_count = 0
        self._ask_count = 0
    
    def __repr__(self):
        return f"OrderBook(bids={self._bid_count}, asks={self._ask_count})"


class Economy:
    """
    The economic system managing markets and transactions.
    
    Implements a continuous double auction where agents post
    bids (willing to pay for help) and asks (offering help for karma).
    """
    
    def __init__(
        self,
        transaction_cost: float = 0.05,
        production_rate: float = 1.0,
        price_min: float = 0.1,
        price_max: float = 100.0,
    ):
        self.transaction_cost = transaction_cost
        self.production_rate = production_rate
        self.price_min = price_min
        self.price_max = price_max
        
        # Order book
        self.order_book = OrderBook()
        
        # Transaction history
        self.transactions: List[Transaction] = []
        
        # Market statistics
        self.total_volume = 0.0
        self.total_transactions = 0
        self.price_history: List[float] = []
        
        # Current timestep
        self.timestep = 0
    
    def submit_order(self, agent: Agent, order_type: OrderType, price: float, quantity: float = 1.0):
        """Submit an order to the market."""
        # Validate price
        price = np.clip(price, self.price_min, self.price_max)
        
        # Validate bid (must have enough karma)
        if order_type == OrderType.BID and agent.karma < price * quantity:
            return False
        
        order = Order(
            agent_id=agent.id,
            order_type=order_type,
            price=price,
            quantity=quantity,
            timestamp=self.timestep
        )
        
        if order_type == OrderType.BID:
            self.order_book.add_bid(order)
        else:
            self.order_book.add_ask(order)
        
        return True
    
    def clear_market(self, agents: Dict[int, Agent]) -> List[Transaction]:
        """
        Clear the market by matching bids and asks.
        Returns list of executed transactions.
        """
        executed = []
        
        while self.order_book.can_match():
            bid = self.order_book.pop_best_bid()
            ask = self.order_book.pop_best_ask()
            
            if bid is None or ask is None:
                break
            
            # Prevent self-trading
            if bid.agent_id == ask.agent_id:
                continue
            
            # Get agents
            buyer = agents.get(bid.agent_id)
            seller = agents.get(ask.agent_id)
            
            if buyer is None or seller is None:
                continue
            
            # Execute at midpoint price
            execution_price = (bid.price + ask.price) / 2
            quantity = min(bid.quantity, ask.quantity)
            
            # Apply transaction cost
            total_cost = execution_price * quantity * (1 + self.transaction_cost)
            
            # Check buyer can afford
            if buyer.karma < total_cost:
                continue
            
            # Execute transaction
            success = self._execute_transaction(buyer, seller, execution_price, quantity)
            
            if success:
                tx = Transaction(
                    buyer_id=buyer.id,
                    seller_id=seller.id,
                    price=execution_price,
                    quantity=quantity,
                    timestamp=self.timestep,
                    success=True
                )
                executed.append(tx)
                self.transactions.append(tx)
                self.total_volume += execution_price * quantity
                self.total_transactions += 1
                self.price_history.append(execution_price)
        
        return executed
    
    def _execute_transaction(
        self, 
        buyer: Agent, 
        seller: Agent, 
        price: float, 
        quantity: float
    ) -> bool:
        """Execute a transaction between buyer and seller."""
        total_cost = price * quantity * (1 + self.transaction_cost)
        
        # Transfer karma
        if not buyer.spend_karma(total_cost, seller):
            return False
        
        seller.receive_karma(price * quantity, buyer)
        
        return True
    
    def produce(self, agent: Agent) -> float:
        """
        Agent produces value (earns base karma).
        Production rate can vary by agent skill/effort.
        """
        produced = self.production_rate
        agent.karma += produced
        return produced
    
    def apply_decay(self, agent: Agent, decay_rate: float = 0.001):
        """Apply karma decay (inflation/depreciation)."""
        agent.karma *= (1 - decay_rate)
    
    def get_average_price(self) -> float:
        """Get recent average transaction price."""
        if not self.price_history:
            return 10.0  # Default
        # Use last 100 transactions
        recent = self.price_history[-100:]
        return np.mean(recent)
    
    def get_price_volatility(self) -> float:
        """Get price volatility (std dev of recent prices)."""
        if len(self.price_history) < 2:
            return 0.0
        recent = self.price_history[-100:]
        return np.std(recent)
    
    def get_market_state(self) -> dict:
        """Get current market state for agent decisions."""
        return {
            'average_price': self.get_average_price(),
            'volatility': self.get_price_volatility(),
            'spread': self.order_book.get_spread(),
            'midpoint': self.order_book.get_midpoint(),
            'total_volume': self.total_volume,
            'n_transactions': self.total_transactions,
            'timestep': self.timestep,
        }
    
    def get_statistics(self) -> dict:
        """Get comprehensive market statistics."""
        prices = np.array(self.price_history) if self.price_history else np.array([0])
        
        return {
            'total_volume': self.total_volume,
            'total_transactions': self.total_transactions,
            'average_price': float(np.mean(prices)),
            'price_std': float(np.std(prices)),
            'price_min': float(np.min(prices)),
            'price_max': float(np.max(prices)),
            'current_spread': self.order_book.get_spread(),
        }
    
    def step(self):
        """Advance to next timestep."""
        self.timestep += 1
        self.order_book.clear()  # Clear unfilled orders
    
    def reset(self):
        """Reset economy to initial state."""
        self.order_book.clear()
        self.transactions = []
        self.total_volume = 0.0
        self.total_transactions = 0
        self.price_history = []
        self.timestep = 0
