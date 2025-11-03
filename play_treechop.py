# play_treechop.py
import argparse, time
import numpy as np
import torch

from env_factory import make_env, EnvConfig

def load_model(path, device):
    # Prefer TorchScript (your *_ts.pt), else fall back to full PyTorch (weights_only=False for PyTorch 2.6+)
    try:
        m = torch.jit.load(path, map_location=device)
        m.eval()
        return m
    except Exception:
        m = torch.load(path, map_location=device, weights_only=False)
        if hasattr(m, "eval"):
            m.eval()
        return m

def hwc_uint8_to_chw_float(x_hwc):
    # (H, W, Ck) uint8 -> (Ck, H, W) float in [0,1]
    x = torch.from_numpy(x_hwc).to(torch.float32) / 255.0
    return x.permute(2, 0, 1).contiguous()

def maybe_get_mapper(env):
    # Walk wrappers to find DiscretizeWrapper.mapper (holds .actions list)
    cur = env
    for _ in range(5):
        if hasattr(cur, "mapper"):
            return cur.mapper
        cur = getattr(cur, "env", None)
        if cur is None:
            break
    return None

def overlay_frame(frame_rgb, action_idx, qvals, mapper, topk=5):
    """Draw action + top-K Q-values on RGB frame. Requires OpenCV (cv2)."""
    import cv2
    h, w, _ = frame_rgb.shape
    out = frame_rgb.copy()



    # Action label
    lines = []
    if mapper is not None and hasattr(mapper, "actions") and 0 <= action_idx < len(mapper.actions):
        act = mapper.actions[action_idx]
        lines.append(f"Action #{action_idx}: {act}")
    else:
        lines.append(f"Action #{action_idx}")

    # Top-K Qs
    q = qvals.flatten()
    k = min(topk, q.shape[0])
    top_idx = np.argsort(-q)[:k]
    for i, idx in enumerate(top_idx):
        lines.append(f"Q[{idx:02d}] = {q[idx]: .3f}")

    # Draw HUD box
    pad, lh = 8, 18
    box_w = min(560, w)
    box_h = pad*2 + lh*len(lines)
    cv2.rectangle(out, (0, 0), (box_w, box_h), (0, 0, 0), thickness=-1)
    y = pad + 14
    for i, txt in enumerate(lines):
        color = (0, 255, 0) if i == 0 else (255, 255, 255)
        cv2.putText(out, txt, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        y += lh
    return out

def last_gray_from_stacked(obs_hwc):
    # obs_hwc is (H, W, Ck) uint8 from FrameStackWrapper (gray=True)
    # take the most recent frame (last channel), expand to RGB for viewing
    import numpy as np
    g = obs_hwc[..., -1]                   # (H, W)
    rgb = np.stack([g, g, g], axis=-1)     # (H, W, 3)
    return rgb

def valid_rgb(frame):
    return frame is not None and frame.size > 0 and frame.mean() > 1.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Exported model (.pt / TorchScript .pt)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--env-id", default="MineRLTreechop-v0")
    ap.add_argument("--size", type=int, nargs=2, default=[64, 64], help="width height")
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--gray", action="store_true", default=True)
    ap.add_argument("--no-gray", dest="gray", action="store_false")
    ap.add_argument("--overlay", action="store_true", help="Show a big window (uses raw Minecraft frames)")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--scale", type=int, default=6, help="Viewer scale factor (display only)")
    ap.add_argument("--record-mp4", default=None, help="Save RAW Minecraft frames (no HUD unless --hud)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--hud", action="store_true", help="Draw action/Q text on top of the video")

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build env via your factory (15 discrete actions + stacked grayscale frames)
    cfg = EnvConfig(
        env_id=args.env_id,
        size=tuple(args.size),
        gray=args.gray,
        frame_stack=args.stack,
        max_steps=4000,
    )
    env = make_env(cfg)
    n_actions = env.action_space.n
    H, W, Ck = env.observation_space.shape
    print(f"[play] Discrete actions: {n_actions} | obs (HWC*k): {(H, W, Ck)}")

    # Load model
    model = load_model(args.ckpt, device)

    # Validate head size
    with torch.no_grad():
        dummy = torch.zeros(1, Ck, H, W, device=device)
        out = model(dummy)
        if out.ndim != 2:
            raise RuntimeError(f"Model output must be (B, A); got {tuple(out.shape)}")
        if out.shape[1] != n_actions:
            raise RuntimeError(f"Model outputs {out.shape[1]} actions but env has {n_actions}.")

    writer = None
    if args.record_mp4:
        import imageio
        writer = imageio.get_writer(args.record_mp4, fps=args.fps)
        print(f"[play] Recording overlay frames to {args.record_mp4}")

    # Overlay window
    if args.overlay:
        import cv2
        cv2.namedWindow("EnderBrain Bot", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("EnderBrain Bot", W*args.scale, H*args.scale)

    mapper = maybe_get_mapper(env)

    for ep in range(args.episodes):
        obs = env.reset()                       # (H, W, Ck) uint8
        x = hwc_uint8_to_chw_float(obs)         # (Ck, H, W)
        done, total_r, steps = False, 0.0, 0
        t0 = time.time()

        while not done:
            with torch.no_grad():
                q = model(x.unsqueeze(0).to(device))  # (1, A)
                q_np = q.squeeze(0).detach().cpu().numpy()
                a_idx = int(np.argmax(q_np))

            obs, r, done, info = env.step(a_idx)
            total_r += r
            steps += 1
            x = hwc_uint8_to_chw_float(obs)

            raw = env.render(mode="rgb_array")

            # If the client didn't give us a frame (some MineRL builds), fall back to the bot POV (last gray frame)
            if not valid_rgb(raw):
                raw = last_gray_from_stacked(obs)  # HxWx3 (uint8), our fallback

            # Optionally draw HUD on *top* of the frame (only if --hud was passed)
            frame_to_show = overlay_frame(raw, a_idx, q_np, mapper, topk=args.topk) if args.hud else raw

            # Record exactly what you see in the window
            if writer is not None:
                writer.append_data(frame_to_show)

            # Big viewer window (OpenCV) if --overlay was passed
            if args.overlay:
                import cv2
                H, W = frame_to_show.shape[:2]
                disp = cv2.resize(frame_to_show, (W * args.scale, H * args.scale), interpolation=cv2.INTER_NEAREST)
                cv2.imshow("EnderBrain Bot", disp[:, :, ::-1])  # OpenCV expects BGR
                cv2.waitKey(1)
            else:
                # No custom window — still poke the native Java window so it stays visible
                env.render()

        dt = time.time() - t0
        print(f"[play] Episode {ep+1}: return={total_r:.2f}, steps={steps}, {dt:.1f}s")

    if writer is not None:
        writer.close()
        print(f"[play] Saved video -> {args.record_mp4}")

    if args.overlay:
        import cv2
        cv2.destroyAllWindows()

    env.close()

if __name__ == "__main__":
    main()