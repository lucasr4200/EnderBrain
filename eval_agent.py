import argparse
import os
import yaml
import numpy as np
import torch

from env_factory import make_env, EnvConfig
from agent_dqn import DQNAgent, DQNConfig


def hwc_to_chw(x: np.ndarray) -> np.ndarray:
    if x.ndim == 3 and x.shape[-1] in (1, 3, 4):
        return np.transpose(x, (2, 0, 1)).copy()
    return x


def coerce_cfg(cfg: dict) -> dict:
    def _f(x, d=None):
        try: return float(x)
        except: return d if d is not None else x
    def _i(x, d=None):
        try: return int(x)
        except: return d if d is not None else x

    # minimal fields we need
    cfg["frame_size"]          = tuple(int(v) for v in cfg.get("frame_size", [64, 64]))
    cfg["num_stack"]           = _i(cfg.get("num_stack", 4))
    cfg["cam_pitch"]           = _i(cfg.get("cam_pitch", 5))
    cfg["cam_yaw"]             = _i(cfg.get("cam_yaw", 5))
    cfg["max_episode_steps"]   = _i(cfg.get("max_episode_steps", 4000))
    cfg["prefer_backends"]     = tuple(cfg.get("prefer_backends", ["minerl", "gym_minecraft"]))

    # agent params (don’t matter much for eval but needed to construct)
    cfg["lr"]                  = _f(cfg.get("lr", 1e-4))
    cfg["gamma"]               = _f(cfg.get("gamma", 0.99))
    cfg["epsilon_start"]       = _f(cfg.get("epsilon_start", 1.0))
    cfg["epsilon_end"]         = _f(cfg.get("epsilon_end", 0.1))
    cfg["epsilon_decay_steps"] = _i(cfg.get("epsilon_decay_steps", 3_000_000))
    cfg["target_update"]       = _i(cfg.get("target_update", 10_000))
    cfg["batch_size"]          = _i(cfg.get("batch_size", 32))
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to checkpoint .pt")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=0.05, help="Eval epsilon (0.0 = greedy)")
    args = p.parse_args()

    # device
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] device: {device}")

    # cfg
    with open(args.config, "r") as f:
        cfg = coerce_cfg(yaml.safe_load(f))

    # env
    econf = EnvConfig(
        env_id     = cfg.get("env_id", "MineRLTreechop-v0"),
        size       = tuple(cfg.get("frame_size", (64, 64))),
        gray       = cfg.get("gray", True),
        frame_stack= cfg.get("num_stack", 4),
        cam_pitch  = cfg.get("cam_pitch", 5),
        cam_yaw    = cfg.get("cam_yaw", 5),
        prefer     = tuple(cfg.get("prefer_backends", ["minerl", "gym_minecraft"])),
        verbose    = True,
        max_steps  = cfg.get("max_episode_steps", 4000),
    )
    env = make_env(econf)

    # shapes
    raw = env.observation_space.shape  # HWC
    obs_shape = (raw[2], raw[0], raw[1]) if len(raw) == 3 else raw
    action_dim = env.action_space.n

    # agent + load
    dqn_cfg = DQNConfig(
        lr=cfg["lr"], gamma=cfg["gamma"],
        epsilon_start=cfg["epsilon_start"], epsilon_end=cfg["epsilon_end"],
        epsilon_decay_steps=cfg["epsilon_decay_steps"], target_update=cfg["target_update"],
    )
    agent = DQNAgent(obs_shape, action_dim, dqn_cfg, device)

    #be compatible with both load() signatures
    try:
        agent.load(args.model, strict=False)
    except TypeError:
        agent.load(args.model)

    agent.epsilon = float(args.epsilon)
    print(f"[eval] loaded: {os.path.basename(args.model)} | epsilon={agent.epsilon}")

    # run episodes
    returns = []
    lengths = []
    for ep in range(1, args.episodes + 1):
        _res = env.reset()
        obs = _res[0] if (isinstance(_res, tuple) and len(_res) == 2) else _res
        obs = hwc_to_chw(obs)

        ep_ret, ep_len, done = 0.0, 0, False
        while True:
            a = agent.act(obs)
            out = env.step(a)
            if isinstance(out, tuple) and len(out) == 5:
                nxt, r, term, trunc, info = out
                done = bool(term or trunc)
            else:
                nxt, r, done, info = out

            obs = hwc_to_chw(nxt)
            ep_ret += float(r); ep_len += 1
            if done: break

        returns.append(ep_ret); lengths.append(ep_len)
        print(f"[eval] ep {ep}: return={ep_ret:.3f} length={ep_len}")

    print(f"[eval] avg_return={np.mean(returns):.3f} | avg_length={np.mean(lengths):.1f}")
    env.close()


if __name__ == "__main__":
    main()