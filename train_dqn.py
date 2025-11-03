import os
import yaml
import numpy as np
import torch

from utils import set_seed, get_device, TBLogger
from buffers import ReplayBuffer
from agent_dqn import DQNAgent, DQNConfig
from env_factory import make_env, EnvConfig


def hwc_to_chw(x: np.ndarray) -> np.ndarray:
    """Convert HWC (H,W,C) to CHW (C,H,W) for Conv2d."""
    if x.ndim == 3 and x.shape[-1] in (1, 3, 4):
        return np.transpose(x, (2, 0, 1)).copy()
    return x


def to_torch_batch(batch_np: dict, weights: np.ndarray | None):
    # Normalize shapes into torch tensors
    s = torch.from_numpy(batch_np["obs"]).float()
    a = torch.from_numpy(batch_np["act"]).long()
    r = torch.from_numpy(batch_np["rew"]).float()
    s2 = torch.from_numpy(batch_np["next_obs"]).float()
    d = torch.from_numpy(batch_np["done"].astype(np.float32))
    discount = torch.from_numpy(batch_np["discount"].astype(np.float32))

    out = {"s": s, "a": a, "r": r, "s2": s2, "d": d, "discount": discount}
    if weights is not None:
        out["weights"] = torch.from_numpy(weights.astype(np.float32))
    return out


def run(config_path: str = "config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    from datetime import datetime
    import os

    global_step = 0
    episode = 0

    # BEFORE creating run_tag:
    resume_path = cfg.get("resume_from", None)

    if not resume_path:  # fresh run -> new timestamped folders
        run_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
        cfg["log_dir"] = os.path.join(cfg["log_dir"], run_tag)
        cfg["save_dir"] = os.path.join(cfg["save_dir"], run_tag)
    else:
        # Resume: keep existing folders. If you want to auto-derive the previous run dir:
        # checkpoints/20251029-231850/dqn_treechop_ep750.pt -> runs/20251029-231850
        run_tag = os.path.basename(os.path.dirname(resume_path))  # "20251029-231850"
        if "runs" in cfg["log_dir"]:
            cfg["log_dir"] = os.path.join(os.path.dirname(cfg["log_dir"]), run_tag)
        else:
            cfg["log_dir"] = os.path.join("runs", run_tag)
        cfg["save_dir"] = os.path.join("checkpoints", run_tag)

    os.makedirs(cfg["log_dir"], exist_ok=True)
    os.makedirs(cfg["save_dir"], exist_ok=True)

    def _f(x, default=None):
        try:
            return float(x)
        except Exception:
            return default if default is not None else x

    def _i(x, default=None):
        try:
            return int(x)
        except Exception:
            return default if default is not None else x

    # Coerce numeric fields (add any others you use)
    cfg["lr"] = _f(cfg.get("lr", 1e-4))
    cfg["gamma"] = _f(cfg.get("gamma", 0.99))
    cfg["epsilon_start"] = _f(cfg.get("epsilon_start", 1.0))
    cfg["epsilon_end"] = _f(cfg.get("epsilon_end", 0.1))
    cfg["epsilon_decay_steps"] = _i(cfg.get("epsilon_decay_steps", 5_000_000))
    cfg["target_update"] = _i(cfg.get("target_update", 10_000))
    cfg["batch_size"] = _i(cfg.get("batch_size", 32))
    cfg["train_freq"] = _i(cfg.get("train_freq", 4))
    cfg["learning_starts"] = _i(cfg.get("learning_starts", 50_000))
    cfg["max_steps_total"] = _i(cfg.get("max_steps_total", 10_000_000))
    cfg["replay_capacity"] = _i(cfg.get("replay_capacity", 1_000_000))
    cfg["n_step"] = _i(cfg.get("n_step", 5))
    cfg["per_alpha"] = _f(cfg.get("per_alpha", 0.6))
    cfg["per_beta_start"] = _f(cfg.get("per_beta_start", 0.4))
    cfg["per_beta_steps"] = _i(cfg.get("per_beta_steps", 3_000_000))
    cfg["per_eps"] = _f(cfg.get("per_eps", 1e-6))

    # Env-related
    cfg["max_episode_steps"] = _i(cfg.get("max_episode_steps", 4000))
    cfg["num_stack"] = _i(cfg.get("num_stack", 4))
    cfg["frame_size"] = tuple(int(v) for v in cfg.get("frame_size", [64, 64]))
    cfg["cam_pitch"] = _i(cfg.get("cam_pitch", 5))
    cfg["cam_yaw"] = _i(cfg.get("cam_yaw", 5))
    cfg["frame_skip"] = _i(cfg.get("frame_skip", 8))

    set_seed(cfg["seed"])
    device = get_device()
    print(f"[Milestone2-DQN] Device: {device}")

    os.makedirs(cfg["save_dir"], exist_ok=True)

    cfg_env = EnvConfig(
        env_id=cfg.get("env_id", "MineRLTreechop-v0"),
        size=tuple(cfg.get("frame_size", (84, 84))),
        gray=cfg.get("gray", True),
        frame_stack=cfg.get("num_stack", 4),
        cam_pitch=cfg.get("cam_pitch", 10),
        cam_yaw=cfg.get("cam_yaw", 10),
        prefer=tuple(cfg.get("prefer_backends", ["minerl", "gym_minecraft"])),
        verbose=cfg.get("verbose_env", True),
    )
    env = make_env(cfg_env)

    action_dim = env.action_space.n

    # env gives HWC; model needs CHW
    raw_obs_shape = env.observation_space.shape  # e.g., (84, 84, 4)
    if len(raw_obs_shape) == 3:
        obs_shape = (raw_obs_shape[2], raw_obs_shape[0], raw_obs_shape[1])  # (C,H,W)
    else:
        obs_shape = raw_obs_shape

    dqn_cfg = DQNConfig(
        lr=cfg["lr"], gamma=cfg["gamma"],
        epsilon_start=cfg["epsilon_start"], epsilon_end=cfg["epsilon_end"],
        epsilon_decay_steps=cfg["epsilon_decay_steps"], target_update=cfg["target_update"],
    )
    agent = DQNAgent(obs_shape, action_dim, dqn_cfg, device)

    # --- Resume logic ---
    def _expand(p):
        return os.path.abspath(os.path.expanduser(str(p)))

    buffer_warm = 0 # sentinel; will set to 0 if no buffer is found
    resume_path = cfg.get("resume_from")


    if resume_path:
        resume_path = _expand(resume_path)
        if os.path.isfile(resume_path):
            print(f"[Milestone2-DQN] Resuming training from {resume_path}")
            agent.load(resume_path)
            # Try to load counters (may or may not exist)
            st_path = os.path.join(os.path.dirname(resume_path), "last_state.pt")
            if os.path.isfile(st_path):
                st = torch.load(st_path, map_location="cpu")
                # Only overwrite if present; otherwise keep defaults (0)
                global_step = int(st.get("global_step", global_step))
                episode = int(st.get("episode", episode))
                if "epsilon" in st:
                    agent.epsilon = float(st["epsilon"])
                print(f"[resume] counters -> global_step={global_step}, episode={episode}, epsilon={agent.epsilon:.3f}")
            else:
                print("[resume] no last_state.pt found; counters start at current defaults")
        else:
            print("[resume] WARNING: resume file not found, starting fresh.")
            resume_path = None
    else:
        print("[Milestone2-DQN] Starting fresh training.")

    # Build replay buffer (must exist before we can load it)
    rb = ReplayBuffer(
        capacity=cfg["replay_capacity"],
        obs_shape=obs_shape,
        alpha=cfg["per_alpha"],
        beta_start=cfg["per_beta_start"],
        beta_frames=cfg["per_beta_steps"],
        n_step=cfg["n_step"],
        gamma=cfg["gamma"],
        eps=cfg["per_eps"],
    )

    # If resuming, try to load replay buffer
    if resume_path:
        rb_path = os.path.join(os.path.dirname(resume_path), "replay_buffer.npz")
        if os.path.isfile(rb_path):
            rb.load_npz(rb_path)
            buffer_warm = rb.size
            print(f"[resume] loaded replay buffer -> size={rb.size}, ptr={rb.ptr}")
        else:
            buffer_warm = 0
            print("[resume] no replay_buffer.npz found; starting with empty buffer")

    # If buffer is empty or not found, reduce learning_starts just for this run
    if buffer_warm <= 0:
        old_ls = cfg["learning_starts"]
        cfg["learning_starts"] = min(10_000, old_ls)
        print(f"[resume] buffer empty -> temporarily set learning_starts from {old_ls} to {cfg['learning_starts']}")

    # (Optional) briefly freeze epsilon after resume to stabilize
    episode_base = episode
    frozen_eps = agent.epsilon
    freeze_eps_for = 10  # episodes; set to 0 to disable

    logger = TBLogger(cfg["log_dir"])

    #global_step = 0
    #episode = 0

    while global_step < cfg["max_steps_total"]:
        _res = env.reset()
        if isinstance(_res, tuple) and len(_res) == 2:
            obs, info = _res
        else:
            obs, info = _res, {}

        obs_chw = hwc_to_chw(obs)

        # ✅ Initialize episode stats BEFORE any use
        ep_ret, ep_len = 0.0, 0
        done = False

        while True:
            a = agent.act(obs_chw)  # act on CHW
            out = env.step(a)
            if isinstance(out, tuple) and len(out) == 5:
                nxt, r, term, trunc, info = out
                done = bool(term or trunc)
            else:
                nxt, r, done, info = out
                term, trunc = bool(done), False

            nxt_chw = hwc_to_chw(nxt)
            rb.add(obs_chw, a, r, nxt_chw, done)

            # advance state
            obs = nxt
            obs_chw = nxt_chw
            ep_ret += r
            ep_len += 1
            global_step += 1

            # Train
            if (global_step > cfg["learning_starts"]) and (global_step % cfg["train_freq"] == 0):
                beta = rb.beta_by_step(global_step)
                batch_np, weights, indices = rb.sample(cfg["batch_size"], beta=beta)
                batch = to_torch_batch(batch_np, weights)
                loss, q_mean, td_err = agent.td_update(batch)
                rb.update_priorities(indices, td_err)
                logger.log_scalar("train/loss_q", loss, global_step)
                logger.log_scalar("train/q_mean", q_mean, global_step)

            # Epsilon schedule
            if episode <= episode_base + freeze_eps_for:
                agent.epsilon = frozen_eps
            else:
                agent.update_epsilon()
            logger.log_scalar("train/epsilon", agent.epsilon, global_step)

            # Target sync
            if global_step % cfg["target_update"] == 0:
                agent.soft_sync_target(tau=0.005)

            if done or global_step >= cfg["max_steps_total"]:
                break

        # episode end
        episode += 1
        logger.log_scalar("episode/return", ep_ret, episode)
        logger.log_scalar("episode/length", ep_len, episode)
        logger.log_scalar("buffer/size", len(rb), episode)
        print(f"Ep {episode}: return={ep_ret:.1f} len={ep_len} steps={global_step} eps={agent.epsilon:.3f}")

        #llightweight eval every 10 episodes
        if episode % 10 == 0:
            eval_ret, eval_len = 0.0, 0
            _res = env.reset()
            eval_obs = _res[0] if (isinstance(_res, tuple) and len(_res) == 2) else _res
            eval_obs_chw = hwc_to_chw(eval_obs)
            old_eps = agent.epsilon
            agent.epsilon = 0.05
            for _ in range(2000):  # cap eval steps
                out = env.step(agent.act(eval_obs_chw))
                if isinstance(out, tuple) and len(out) == 5:
                    eval_obs, rr, term, trunc, info = out
                    dd = bool(term or trunc)
                else:
                    eval_obs, rr, dd, info = out
                eval_obs_chw = hwc_to_chw(eval_obs)
                eval_ret += float(rr)
                eval_len += 1
                if dd:
                    break
            agent.epsilon = old_eps
            logger.log_scalar("eval/return", eval_ret, episode)
            logger.log_scalar("eval/length", eval_len, episode)


        # save
        if episode % cfg["checkpoint_every_episodes"] == 0:
            path = os.path.join(cfg["save_dir"], f"{cfg['model_name']}_ep{episode}.pt")
            agent.save(path)
            # save training counters too
            torch.save(
                {"global_step": global_step, "episode": episode, "epsilon": float(agent.epsilon)},
                os.path.join(cfg["save_dir"], "last_state.pt")
            )
            rb.save_npz(os.path.join(cfg["save_dir"], "replay_buffer.npz"))
            print(f"[Milestone2-DQN] Saved checkpoint -> {path}")

    logger.close()
    print("[Milestone2-DQN] Training finished.")


if __name__ == "__main__":
    run()
