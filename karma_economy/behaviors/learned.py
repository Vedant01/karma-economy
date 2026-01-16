"""
Learned strategy: RL-based agents using PPO.

Uses Stable-Baselines3 for training agents that learn
optimal cooperation/defection strategies from experience.
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING, Dict, Any, Optional, Tuple
import os

from karma_economy.behaviors.base import Strategy

if TYPE_CHECKING:
    from karma_economy.core.agent import Agent

# Lazy imports to avoid import errors when torch not available
_SB3_AVAILABLE = None
_PPO = None
_DummyVecEnv = None
_Env = None


def _check_sb3():
    """Check if stable-baselines3 is available and import it."""
    global _SB3_AVAILABLE, _PPO, _DummyVecEnv, _Env
    if _SB3_AVAILABLE is None:
        try:
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv
            import gymnasium as gym
            _PPO = PPO
            _DummyVecEnv = DummyVecEnv
            _Env = gym.Env
            _SB3_AVAILABLE = True
        except ImportError:
            _SB3_AVAILABLE = False
    return _SB3_AVAILABLE


class KarmaEnv:
    """
    Gymnasium environment for training RL agents in the karma economy.
    
    Observation space: [own_karma, avg_trust, market_price, n_connections, recent_outcome]
    Action space: Discrete(2) - help or don't help
    Reward: karma_delta + trust_delta
    """
    
    def __init__(self):
        if not _check_sb3():
            raise ImportError("stable-baselines3 and gymnasium required for RL agents")
        
        import gymnasium as gym
        from gymnasium import spaces
        
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, -1], dtype=np.float32),
            high=np.array([10000, 1, 1000, 1000, 1], dtype=np.float32),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)  # 0=don't help, 1=help
        
        # State tracking
        self._state = np.zeros(5, dtype=np.float32)
        self._step_count = 0
        self._max_steps = 1000
        
        # Simulated partner behavior (for training)
        self._rng = np.random.default_rng()
    
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, dict]:
        """Reset environment."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        
        self._state = np.array([
            100.0,  # Initial karma
            0.5,    # Avg trust
            10.0,   # Market price
            5.0,    # N connections
            0.0,    # Recent outcome
        ], dtype=np.float32)
        self._step_count = 0
        
        return self._state.copy(), {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Take action and return (obs, reward, terminated, truncated, info)."""
        self._step_count += 1
        
        # Simulate interaction outcome based on action
        if action == 1:  # Help
            # Cost of helping
            cost = 5.0
            self._state[0] -= cost  # Karma decreases
            
            # Probability of reciprocation based on trust
            reciprocate_prob = self._state[1] * 0.8 + 0.1
            
            if self._rng.random() < reciprocate_prob:
                # Reciprocation: gain karma and trust
                gain = self._rng.uniform(8, 15)
                self._state[0] += gain
                self._state[1] = min(1.0, self._state[1] + 0.05)  # Trust increases
                self._state[4] = 1.0  # Positive outcome
                reward = gain - cost + 0.1  # Net karma + trust bonus
            else:
                # No reciprocation
                self._state[1] = max(0.0, self._state[1] - 0.02)  # Trust decreases
                self._state[4] = -0.5
                reward = -cost
        else:  # Don't help
            # No cost, no gain
            self._state[4] = 0.0
            reward = 0.0
            
            # Trust slightly decays from inactivity
            self._state[1] = max(0.0, self._state[1] - 0.01)
        
        # Random market fluctuation
        self._state[2] *= self._rng.uniform(0.95, 1.05)
        
        # Connections change slowly
        self._state[3] = max(1, self._state[3] + self._rng.integers(-1, 2))
        
        terminated = self._state[0] <= 0  # Bankrupt
        truncated = self._step_count >= self._max_steps
        
        return self._state.copy(), reward, terminated, truncated, {}
    
    def render(self):
        """Render not implemented."""
        pass


class LearnedStrategy(Strategy):
    """
    RL-based strategy using PPO from Stable-Baselines3.
    
    Can be trained from scratch or loaded from a saved model.
    Uses GPU acceleration when available.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        training_timesteps: int = 100000,
    ):
        """
        Args:
            model_path: Path to saved model (None = create new)
            device: Device for training ("auto", "cuda", "cpu")
            training_timesteps: Steps to train if creating new model
        """
        self.model_path = model_path
        self.device = device
        self.training_timesteps = training_timesteps
        self._model = None
        self._env = None
        self._rng = np.random.default_rng()
        
        # Check availability but don't fail in init
        self._sb3_available = _check_sb3()
    
    def _ensure_model(self):
        """Load or create the PPO model."""
        if self._model is not None:
            return
        
        if not self._sb3_available:
            # Fallback to random decisions if SB3 not available
            return
        
        self._env = KarmaEnv()
        vec_env = _DummyVecEnv([lambda: KarmaEnv()])
        
        if self.model_path and os.path.exists(self.model_path):
            # Load existing model
            self._model = _PPO.load(self.model_path, env=vec_env, device=self.device)
        else:
            # Create new model
            self._model = _PPO(
                "MlpPolicy",
                vec_env,
                verbose=0,
                device=self.device,
                learning_rate=0.0003,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
            )
    
    def train(self, timesteps: Optional[int] = None) -> 'LearnedStrategy':
        """
        Train the RL agent.
        
        Args:
            timesteps: Training steps (defaults to self.training_timesteps)
            
        Returns:
            self for chaining
        """
        if not self._sb3_available:
            print("Warning: stable-baselines3 not available, skipping training")
            return self
        
        self._ensure_model()
        
        steps = timesteps or self.training_timesteps
        print(f"Training RL agent for {steps} timesteps...")
        self._model.learn(total_timesteps=steps, progress_bar=True)
        print("Training complete.")
        
        return self
    
    def save(self, path: str):
        """Save trained model."""
        if self._model is not None:
            self._model.save(path)
            self.model_path = path
    
    def decide_to_help(self, agent: 'Agent', requester: 'Agent', context: Dict[str, Any]) -> bool:
        """Use trained policy to decide."""
        if not self._sb3_available or self._model is None:
            # Fallback: random with bias toward cooperation
            return self._rng.random() < 0.6
        
        # Construct observation
        obs = np.array([
            agent.karma,
            agent.get_trust(requester.id),
            context.get('market_price', 10.0),
            len(agent._trust_map),
            context.get('last_outcome', 0),
        ], dtype=np.float32)
        
        # Get action from policy
        action, _ = self._model.predict(obs, deterministic=True)
        
        return bool(action == 1)
    
    def set_price(self, agent: 'Agent', market_state: Dict[str, Any]) -> float:
        """Set price based on learned value (for now, use market average)."""
        base_price = market_state.get('average_price', 10.0)
        return base_price
    
    def update(self, agent: 'Agent', outcome: float, context: Dict[str, Any]):
        """No online update for now (batch training only)."""
        pass
    
    def get_state(self) -> Dict[str, Any]:
        return {
            'name': 'LearnedStrategy',
            'model_path': self.model_path,
            'device': self.device,
            'sb3_available': self._sb3_available,
        }


class PretrainedLearnedStrategy(LearnedStrategy):
    """
    Learned strategy that loads from a pretrained checkpoint.
    """
    
    def __init__(self, model_path: str, device: str = "auto"):
        super().__init__(model_path=model_path, device=device)
        # Immediately try to load
        self._ensure_model()


def train_rl_agent(
    save_path: str = "models/ppo_karma_agent",
    timesteps: int = 100000,
    device: str = "auto",
) -> LearnedStrategy:
    """
    Train an RL agent and save it.
    
    Args:
        save_path: Where to save the trained model
        timesteps: Number of training timesteps
        device: Device for training
        
    Returns:
        Trained LearnedStrategy
    """
    strategy = LearnedStrategy(device=device, training_timesteps=timesteps)
    strategy.train(timesteps)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    strategy.save(save_path)
    
    return strategy
