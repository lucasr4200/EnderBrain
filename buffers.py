"""Replay buffer implementations."""

from collections import deque
from dataclasses import dataclass
import numpy as np


class _SumTree:
    """Classic binary indexed tree for sampling by priority."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        # Represent tree as flat array; leaves stored from `capacity` onwards
        self.tree = np.zeros(2 * self.capacity, dtype=np.float32)

    def update(self, idx: int, priority: float) -> None:
        tree_idx = idx + self.capacity
        self.tree[tree_idx] = float(priority)
        tree_idx //= 2
        while tree_idx >= 1:
            left = tree_idx * 2
            right = left + 1
            self.tree[tree_idx] = self.tree[left] + self.tree[right]
            tree_idx //= 2

    def total(self) -> float:
        return float(self.tree[1])

    def min(self) -> float:
        leaves = self.tree[self.capacity:self.capacity + self.capacity]
        non_zero = leaves[leaves > 0]
        return float(non_zero.min()) if non_zero.size else 0.0

    def get(self, idx: int) -> float:
        return float(self.tree[idx + self.capacity])

    def find(self, prefix_sum: float) -> int:
        idx = 1
        while idx < self.capacity:
            left = idx * 2
            if prefix_sum <= self.tree[left] or self.tree[left] == 0:
                idx = left
            else:
                prefix_sum -= self.tree[left]
                idx = left + 1
        return idx - self.capacity


@dataclass
class PERConfig:
    alpha: float = 0.6
    beta_start: float = 0.4
    beta_frames: int = 1_000_000
    eps: float = 1e-6


class ReplayBuffer:
    """Prioritized n-step replay buffer with uniform fallback when alpha=0."""

    def __init__(
        self,
        capacity: int,
        obs_shape,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 1_000_000,
        n_step: int = 3,
        gamma: float = 0.99,
        eps: float = 1e-6,
    ):
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0

        self.alpha = float(max(0.0, alpha))
        self.beta_start = float(beta_start)
        self.beta_frames = int(beta_frames)
        self.eps = float(eps)
        self.n_step = max(1, int(n_step))
        self.gamma = float(gamma)

        # storage
        self.obs = np.zeros((self.capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((self.capacity, *obs_shape), dtype=np.uint8)
        self.act = np.zeros((self.capacity,), dtype=np.int64)
        self.rew = np.zeros((self.capacity,), dtype=np.float32)
        self.done = np.zeros((self.capacity,), dtype=np.bool_)
        self.discount = np.zeros((self.capacity,), dtype=np.float32)

        # Priorities
        self.tree = _SumTree(self.capacity)
        self._max_priority = 1.0

        # Temporary buffer for n-step returns
        self._n_buffer = deque(maxlen=self.n_step)

    def __len__(self):
        return self.size

    def beta_by_step(self, step: int) -> float:
        if self.beta_frames <= 0:
            return 1.0
        t = min(self.beta_frames, max(0, int(step)))
        return min(1.0, self.beta_start + (1.0 - self.beta_start) * (t / self.beta_frames))

    # --------------------------
    # N-step helpers
    # --------------------------

    def _compute_n_step(self):
        R = 0.0
        discount = 1.0
        next_obs = self._n_buffer[-1][3]
        done_flag = self._n_buffer[-1][4]

        for idx, (_, _, reward, n_obs, done) in enumerate(self._n_buffer):
            R += (self.gamma ** idx) * float(reward)
            next_obs = n_obs
            if done:
                done_flag = True
                discount = 0.0
                break
        if discount != 0.0:
            discount = self.gamma ** len(self._n_buffer)
        return R, next_obs, done_flag, discount

    def _store_transition(self):
        if not self._n_buffer:
            return
        obs, act = self._n_buffer[0][0], self._n_buffer[0][1]
        R, next_obs, done_flag, discount = self._compute_n_step()
        self._add(obs, act, R, next_obs, done_flag, discount)

    # --------------------------
    # Core API
    # --------------------------

    def add(self, obs, act, rew, next_obs, done):
        transition = (obs, int(act), float(rew), next_obs, bool(done))
        self._n_buffer.append(transition)

        if len(self._n_buffer) < self.n_step and not done:
            return

        self._store_transition()

        if done:
            while len(self._n_buffer) > 1:
                self._n_buffer.popleft()
                self._store_transition()
            self._n_buffer.clear()
        else:
            self._n_buffer.popleft()

    def _add(self, obs, act, rew, next_obs, done, discount):
        idx = self.ptr
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.act[idx] = int(act)
        self.rew[idx] = float(rew)
        self.done[idx] = bool(done)
        self.discount[idx] = float(discount)

        priority = self._max_priority if self.alpha > 0 else 1.0
        self._update_priority(idx, priority)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float | None = None):
        assert self.size > 0, "ReplayBuffer is empty"
        batch_size = int(batch_size)

        if self.alpha == 0:
            idx = np.random.randint(0, self.size, size=batch_size)
            weights = np.ones(batch_size, dtype=np.float32)
        else:
            beta = 1.0 if beta is None else float(beta)
            idx = np.empty(batch_size, dtype=np.int64)
            segment = self.tree.total() / batch_size
            for i in range(batch_size):
                mass = np.random.uniform(segment * i, segment * (i + 1))
                chosen = self.tree.find(mass)
                if chosen >= self.size:
                    chosen = self.size - 1
                idx[i] = chosen

            priorities = np.array([self.tree.get(i) for i in idx], dtype=np.float32)
            total = self.tree.total()
            if total <= 0:
                probs = np.ones_like(priorities) / self.size
            else:
                probs = priorities / total
            probs = np.clip(probs, 1e-12, None)
            weights = (self.size * probs) ** (-beta)
            weights /= weights.max()

        batch = {
            "obs": self.obs[idx],
            "act": self.act[idx],
            "rew": self.rew[idx],
            "next_obs": self.next_obs[idx],
            "done": self.done[idx].astype(np.float32),
            "discount": self.discount[idx],
        }
        return batch, weights.astype(np.float32), idx

    def update_priorities(self, idx: np.ndarray, td_errors: np.ndarray) -> None:
        if self.alpha == 0:
            return
        priorities = (np.abs(td_errors) + self.eps) ** self.alpha
        self._max_priority = max(self._max_priority, float(priorities.max(initial=1.0)))
        for i, p in zip(idx, priorities):
            self._update_priority(int(i), float(p))

    def _update_priority(self, idx: int, priority: float) -> None:
        priority = max(priority, self.eps)
        self.tree.update(idx, priority)

    # --------------------------
    # Persistence helpers
    # --------------------------

    def save_npz(self, path: str):
        n = int(self.size)
        leaves = self.tree.tree[self.capacity:self.capacity + self.capacity]
        np.savez_compressed(
            path,
            obs=self.obs[:n],
            next_obs=self.next_obs[:n],
            act=self.act[:n],
            rew=self.rew[:n],
            done=self.done[:n],
            discount=self.discount[:n],
            priorities=leaves[:n],
            ptr=np.array(self.ptr, dtype=np.int64),
            size=np.array(self.size, dtype=np.int64),
            capacity=np.array(self.capacity, dtype=np.int64),
            alpha=np.array(self.alpha, dtype=np.float32),
        )

    def load_npz(self, path: str):
        data = np.load(path, allow_pickle=False)
        n = int(data["size"]) if "size" in data.files else len(data["act"])
        n = min(n, self.capacity)

        self.obs[:n] = data["obs"][:n]
        self.next_obs[:n] = data["next_obs"][:n]
        self.act[:n] = data["act"][:n]
        self.rew[:n] = data["rew"][:n]
        self.done[:n] = data["done"][:n]
        if "discount" in data.files:
            self.discount[:n] = data["discount"][:n]
        else:
            fill_val = self.gamma ** self.n_step
            self.discount[:n].fill(fill_val)

        if "priorities" in data.files:
            priorities = data["priorities"]
            if priorities.shape[0] < n:
                pad = np.ones(n, dtype=np.float32)
                pad[:priorities.shape[0]] = priorities
                priorities = pad
        else:
            priorities = np.ones(n, dtype=np.float32)

        self.ptr = int(data["ptr"]) % self.capacity if "ptr" in data.files else (n % self.capacity)
        self.size = n
        self._max_priority = float(priorities.max(initial=1.0)) if priorities.size else 1.0

        # rebuild tree
        self.tree = _SumTree(self.capacity)
        for idx in range(n):
            self.tree.update(idx, max(float(priorities[idx]), self.eps))

    # Compatibility hook for old buffers
    def clear(self):
        self.ptr = 0
        self.size = 0
        self._max_priority = 1.0
        self.tree = _SumTree(self.capacity)
        self._n_buffer.clear()
