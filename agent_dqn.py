from dataclasses import dataclass
from typing import Dict
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


from models import DQNHead

@dataclass
class DQNConfig:
    lr: float
    gamma: float
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_steps: int
    target_update: int

class DQNAgent:
    def __init__(self, obs_shape, action_dim: int, cfg: DQNConfig, device: torch.device):
        self.q = DQNHead(obs_shape, action_dim).to(device)
        self.target = DQNHead(obs_shape, action_dim).to(device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.target.load_state_dict(self.q.state_dict())
        self.optim = optim.Adam(self.q.parameters(), lr=cfg.lr)

        # Backwards-compat alias used in older training loops
        self.q_target = self.target

        self.cfg = cfg
        self.device = device
        self.action_dim = action_dim

        self.epsilon = cfg.epsilon_start
        self.decay = (cfg.epsilon_start - cfg.epsilon_end) / max(1, cfg.epsilon_decay_steps)
        self.step_count = 0

    @torch.no_grad()
    def act(self, obs_chw: np.ndarray) -> int:
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        x = torch.from_numpy(obs_chw).unsqueeze(0).float().to(self.device)  # (1,C,H,W)
        x = x / 255.0
        qvals = self.q(x)
        return int(torch.argmax(qvals, dim=1).item())

    def update_epsilon(self):
        self.epsilon = max(self.cfg.epsilon_end, self.epsilon - self.decay)

    def td_update(self, batch: Dict[str, torch.Tensor]):
        s = batch["s"].to(self.device).float() / 255.0
        s2 = batch["s2"].to(self.device).float() / 255.0
        a = batch["a"].to(self.device).long().view(-1, 1)
        r = batch["r"].to(self.device).float().view(-1)
        d = batch["d"].to(self.device).float().view(-1)
        discounts = batch["discount"].to(self.device).float().view(-1)
        weights = batch.get("weights")
        if weights is not None:
            weights = weights.to(self.device).float().view(-1)

        q_all = self.q(s)  # [B,A]
        q_pred = q_all.gather(1, a).squeeze(1)

        # --- Double DQN target ---
        with torch.no_grad():
            a_star = self.q(s2).argmax(dim=1, keepdim=True)  # [B,1]  (online picks action)
            q_tgt = self.q_target(s2).gather(1, a_star).squeeze(1)  # [B]    (target evaluates it)
            y = r + (1.0 - d) * discounts * q_tgt  # [B]

        td_error = q_pred - y

        loss_unreduced = F.smooth_l1_loss(q_pred, y, reduction="none")
        if weights is not None:
            loss = (loss_unreduced * weights).mean()
        else:
            loss = loss_unreduced.mean()

        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), max_norm=10.0)
        self.optim.step()

        q_mean = q_all.detach().mean().item()
        return float(loss.item()), q_mean, td_error.detach().abs().cpu().numpy()

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())

    def soft_sync_target(self, tau=0.005):
        for p, tp in zip(self.q.parameters(), self.q_target.parameters()):
            tp.data.mul_(1 - tau).add_(tau * p.data)

    def save(self, path: str):
        torch.save(
            {
                "q": self.q.state_dict(),
                "target": self.target.state_dict(),
                "optim": self.optim.state_dict(),
                "epsilon": self.epsilon,
                "cfg": self.cfg.__dict__,
            },
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        def _safe_load(model: nn.Module, payload: Dict[str, torch.Tensor], label: str) -> None:
            model_state = model.state_dict()
            filtered = {}
            mismatched = []
            for key, tensor in payload.items():
                if key not in model_state:
                    continue
                if model_state[key].shape != tensor.shape:
                    mismatched.append((key, tuple(model_state[key].shape), tuple(tensor.shape)))
                    continue
                filtered[key] = tensor

            if mismatched:
                pretty = ", ".join(f"{k}: new{new} vs ckpt{old}" for k, new, old in mismatched)
                warnings.warn(
                    f"[DQNAgent] Skipping mismatched parameters for {label}: {pretty}. "
                    "They will keep current initialization."
                )

            load_res = model.load_state_dict(filtered, strict=False)
            if load_res.unexpected_keys:
                warnings.warn(
                    f"[DQNAgent] Unexpected keys in checkpoint for {label}: {load_res.unexpected_keys}"
                )

        _safe_load(self.q, ckpt.get("q", {}), "online network")
        _safe_load(self.target, ckpt.get("target", {}), "target network")
        self.epsilon = ckpt.get("epsilon", self.epsilon)
