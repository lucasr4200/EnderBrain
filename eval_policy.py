import os
import yaml
import numpy as np
import torch

from mc_env import make_env
from agent_dqn import DQNAgent, DQNConfig


def eval_once(config_path: str = "config.yaml", episodes: int = 5, ckpt_path: str | None = None):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    env = make_env(
        cfg["env_id"],
        frame_size=tuple(cfg["frame_size"]),
        frame_stack=cfg["num_stack"],
        max_steps=cfg["max_episode_steps"],
    )

    action_dim = env.action_space.n
    obs_shape = env.observation_space.shape

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dqn_cfg = DQNConfig(
        lr=cfg["lr"], gamma=cfg["gamma"],
        epsilon_start=cfg["epsilon_start"], epsilon_end=cfg["epsilon_end"],
        epsilon_decay_steps=cfg["epsilon_decay_steps"], target_update=cfg["target_update"],
    )
    agent = DQNAgent(obs_shape, action_dim, dqn_cfg, device)

    if ckpt_path is None:
        # try latest checkpoint by name
        files = [f for f in os.listdir(cfg["save_dir"]) if f.startswith(cfg["model_name"]) and f.endswith('.pt')]
        ckpt_path = os.path.join(cfg["save_dir"], sorted(files)[-1]) if files else None
    if ckpt_path:
        agent.load(ckpt_path)
        agent.epsilon = 0.0  # deterministic eval
        print(f"[Eval] Loaded {ckpt_path}")

    rets = []
    for ep in range(episodes):
        obs, info = env.reset()
        ep_ret = 0.0
        while True:
            a = agent.act(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            ep_ret += r
            if term or trunc:
                break
        rets.append(ep_ret)
        print(f"[Eval] ep={ep+1} return={ep_ret:.1f}")
    print(f"[Eval] mean={np.mean(rets):.2f} std={np.std(rets):.2f}")


if __name__ == "__main__":
    eval_once()