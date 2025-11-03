import numpy as np

class RandomAgent:
    def __init__(self, action_dim: int):
        self.action_dim = action_dim

    def act(self, obs, deterministic=False):
        return int(np.random.randint(0, self.action_dim))

    def save(self, path: str):
        pass  # no-op for random agent

    def load(self, path: str):
        pass