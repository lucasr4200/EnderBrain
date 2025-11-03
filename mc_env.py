from typing import Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import cv2


class FrameStack(gym.Wrapper):
    def __init__(self, env: gym.Env, k: int):
        super().__init__(env)
        self.k = k
        low = np.repeat(env.observation_space.low, k, axis=0)
        high = np.repeat(env.observation_space.high, k, axis=0)
        self.observation_space = spaces.Box(low=low, high=high, dtype=env.observation_space.dtype)
        self.frames = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames = np.repeat(obs, self.k, axis=0)
        return self.frames, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        self.frames = np.concatenate([self.frames[1:], obs], axis=0)
        return self.frames, r, terminated, truncated, info


class ResizeGray(gym.ObservationWrapper):
    def __init__(self, env, size: Tuple[int, int]):
        super().__init__(env)
        self.size = size
        self.observation_space = spaces.Box(low=0, high=255, shape=(1, size[0], size[1]), dtype=np.uint8)

    def observation(self, obs):
        # Expect obs as HxWxC (RGB). Convert to gray and resize to 1xHxW.
        if obs.ndim == 3 and obs.shape[2] == 3:
            gray = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY)
        else:
            gray = obs
        resized = cv2.resize(gray, (self.size[1], self.size[0]), interpolation=cv2.INTER_AREA)
        return resized[None, ...]


class MockEnv(gym.Env):
    """A tiny mock env to validate the pipeline without before minecraft installation.
    Observation: 84x84 grayscale image with a white dot you can steer left/right.
    Reward: +1 each step the dot stays within center column; episode length fixed.
    Actions: reuse our discrete dict with key 'turn' in {-1,0,1}, 'forward' boosts speed.
    """
    metadata = {"render_modes": []}

    def __init__(self, max_steps=200, frame_size=(84, 84)):
        super().__init__()
        self.h, self.w = frame_size
        self.observation_space = spaces.Box(low=0, high=255, shape=(self.h, self.w, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(5)
        self.step_n = 0
        self.x = self.w // 2
        self.vx = 0
        self.max_steps = max_steps

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_n = 0
        self.x = self.w // 2
        self.vx = 0
        obs = self._render_img()
        return obs, {}

    def step(self, action):
        # map discrete action to velocity change
        if action == 3:
            self.vx -= 1
        elif action == 4:
            self.vx += 1
        elif action in (1, 2):
            self.vx += 0  # forward/jump ignored in mock
        else:
            self.vx += 0
        self.vx = np.clip(self.vx, -3, 3)
        self.x = int(np.clip(self.x + self.vx, 0, self.w - 1))

        center_left, center_right = self.w // 2 - 5, self.w // 2 + 5
        reward = 1.0 if center_left <= self.x <= center_right else 0.0
        self.step_n += 1
        terminated = False
        truncated = self.step_n >= self.max_steps
        obs = self._render_img()
        info = {"x": self.x, "vx": self.vx}
        return obs, reward, terminated, truncated, info

    def _render_img(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:, self.w // 2 - 5:self.w // 2 + 5, :] = 40  # gray center band = target lane
        img[self.h // 2, self.x, :] = 255
        return img


def make_env(env_id: str, frame_size=(84, 84), frame_stack=4, max_steps=200):
    if env_id == "mock":
        env = MockEnv(max_steps=max_steps, frame_size=frame_size)
    else:
        # Placeholder for real Minecraft env creation, e.g., MineRL
        # Example (if MineRL installed):
        # import minerl
        # env = minerl.make(env_id)  # e.g., "MineRLTreechop-v0"
        raise NotImplementedError(
            "Non-mock env not set up. Set env_id: mock for Milestone 1, or integrate MineRL here.")

    env = ResizeGray(env, frame_size)
    env = FrameStack(env, frame_stack)
    return env