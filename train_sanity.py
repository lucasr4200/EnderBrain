import os
import time
import math
import numpy as np

# Optional: read config.yaml if present
CFG_PATH = "config.yaml"
cfg = {}
if os.path.exists(CFG_PATH):
    try:
        import yaml  # pip install pyyaml (inside minerl-venv)
        with open(CFG_PATH, "r") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[warn] Couldn't read {CFG_PATH}: {e}. Using defaults.")

from env_factory import make_env, EnvConfig

def main():
    # Build EnvConfig from YAML (with safe defaults)
    econf = EnvConfig(
        env_id=cfg.get("env_id", "MineRLTreechop-v0"),
        size=tuple(cfg.get("frame_size", (84, 84))),
        gray=cfg.get("gray", True),
        frame_stack=cfg.get("num_stack", 4),
        cam_pitch=cfg.get("cam_pitch", 10),
        cam_yaw=cfg.get("cam_yaw", 10),
        prefer=tuple(cfg.get("prefer_backends", ["minerl", "gym_minecraft"])),
        verbose=cfg.get("verbose_env", True),
    )

    env = make_env(econf)

    # Print basic spaces info
    obs_space = getattr(env, "observation_space", None)
    act_space = getattr(env, "action_space", None)
    print("[sanity] observation_space:", getattr(obs_space, "shape", None), obs_space)
    print("[sanity] action_space:", getattr(act_space, "n", None), act_space)

    # Rollout a few random steps to make sure everything functions
    steps = 300
    ep_return = 0.0
    episodes = 0
    t0 = time.time()

    obs = env.reset()  # Gym 0.21 → single return
    for t in range(steps):
        a = act_space.sample()
        obs, r, done, info = env.step(a)  # Gym 0.21 tuple
        ep_return += float(r)
        if done:
            episodes += 1
            print(f"[sanity] episode {episodes} done at step {t+1}, return={ep_return:.2f}")
            obs = env.reset()
            ep_return = 0.0

    env.close()
    dt = time.time() - t0
    fps = steps / dt if dt > 0 else math.nan
    print(f"[sanity] rollout OK — steps={steps}, time={dt:.2f}s, ~{fps:.1f} FPS")

if __name__ == "__main__":
    main()