"""Optional Gymnasium adapter. Install gymnasium before importing this module."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .market import MarketConfig,PortfolioCore

class PortfolioEnv(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,cfg=None):
        super().__init__()
        self.cfg=MarketConfig() if cfg is None else cfg
        self.core=PortfolioCore(self.cfg)
        self.render_mode=None
        self.action_space=spaces.Discrete(self.cfg.action_count+1)
        self.observation_space=spaces.Box(
            low=np.array([0.,0.,-np.inf],dtype=np.float32),
            high=np.array([1.,1.,np.inf],dtype=np.float32),dtype=np.float32)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.core.reset(options=options,rng=self.np_random)
    def step(self,action):
        return self.core.step(action)
