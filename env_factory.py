# env_factory.py
# Python 3.11+ | macOS Apple Silicon friendly
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict, Any
import copy
from gym.wrappers import TimeLimit
from gym import spaces

# Lazy imports inside functions to avoid import-time failures
import importlib

# --------------------------
# Diagnostics / capability checks
# --------------------------

def _run(cmd: list[str]) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return 1, "", str(e)

def is_macos() -> bool:
    return sys.platform == "darwin"

def is_rosetta_installed() -> bool:
    """
    Heuristic: Rosetta runs the 'oahd' service when installed.
    This does NOT mean the current process is translated—just that Rosetta exists and can run x86 binaries.
    """
    if not is_macos():
        return False
    code, _, _ = _run(["/usr/bin/pgrep", "oahd"])
    return code == 0

def find_java8_home() -> Optional[str]:
    """
    Prefer macOS java_home selection by version; falls back to JAVA_HOME if that points to 1.8.
    Returns a path or None.
    """
    if not is_macos():
        return os.environ.get("JAVA_HOME")  # best we can do on non-mac
    code, out, _ = _run(["/usr/libexec/java_home", "-v", "1.8"])
    if code == 0 and out:
        return out
    # Fallback to env
    jh = os.environ.get("JAVA_HOME")
    if jh:
        # Try to check version
        code, out, _ = _run([os.path.join(jh, "bin", "java"), "-version"])
        if "1.8.0" in out or "java version \"1.8" in out:
            return jh
    # Common Homebrew casks
    common = [
        "/Library/Java/JavaVirtualMachines/temurin-8.jdk/Contents/Home",
        "/Library/Java/JavaVirtualMachines/zulu-8.jdk/Contents/Home",
    ]
    for path in common:
        if os.path.exists(path):
            return path
    return None

def has_package(name: str) -> bool:
    try:
        # Fast path: Python 3.x with importlib.metadata
        try:
            import importlib.metadata as md  # Py3.8+
            for dist in md.distributions():
                if dist.metadata["Name"] and dist.metadata["Name"].lower() == name.lower():
                    return True
        except Exception:
            pass

        # Fallback: pkgutil
        import pkgutil
        if pkgutil.find_loader(name) is not None:
            return True

        # Last resort: try importing (without crashing the caller)
        try:
            __import__(name)
            return True
        except Exception:
            return False
    except Exception:
        return False

# --------------------------
# Config dataclass
# --------------------------

@dataclass
class EnvConfig:
    env_id: str = "MineRLTreechop-v0"     # desired task
    size: Tuple[int, int] = (64, 64)      # (width, height)
    gray: bool = True
    frame_stack: int = 4
    frame_skip: int = 4                   # applied in your loop (optional here)
    # discrete action palette params
    cam_pitch: int = 5
    cam_yaw: int = 5
    # reward shaping
    reward_shaping: bool = True
    shaping_view_bonus: float = 0.25
    shaping_focus_delta_bonus: float = 0.15
    shaping_attack_bonus: float = 0.35
    shaping_log_bonus: float = 0.5
    # Backend preference order
    prefer: Tuple[str, ...] = ("minerl", "gym_minecraft")
    # Logging
    verbose: bool = True
    max_steps: int = 4000


# --------------------------
# Common wrappers (Gym <=0.21 style)
# --------------------------

def _require_gym():
    try:
        import gym  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "gym is required (MineRL needs gym==0.21). "
            "Activate minerl-venv and run: pip install 'gym==0.21'"
        ) from e

import numpy as np

def _preprocess_frame(rgb: np.ndarray, gray: bool, size: Tuple[int, int]) -> np.ndarray:
    # rgb: HxWx3 uint8
    import cv2
    frame = rgb
    if gray:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    if gray:
        frame = np.expand_dims(frame, -1)  # HWC1
    return frame

class FrameStackWrapper:
    """Works with MineRL-like obs dicts that include 'pov'."""
    def __init__(self, env, k=4, gray=True, size=(84, 84)):
        _require_gym(); import gym  # noqa
        from collections import deque
        self.env = env
        self.k, self.gray, self.size = k, gray, size
        self.frames = deque(maxlen=k)
        c = 1 if gray else 3
        self.observation_space = importlib.import_module("gym").spaces.Box(
            low=0, high=255, shape=(size[1], size[0], c * k), dtype=np.uint8
        )
        self.action_space = env.action_space

    def render(self, *args, **kwargs):
        # forward to underlying env, preserving mode="rgb_array" if requested
        render_fn = getattr(self.env, "render", None)
        return render_fn(*args, **kwargs) if callable(render_fn) else None

    def __getattr__(self, name):
        # forward any other attributes to underlying env
        return getattr(self.env, name)

    def reset(self):
        obs = self.env.reset()
        pov = obs["pov"] if isinstance(obs, dict) and "pov" in obs else obs
        f = _preprocess_frame(pov, self.gray, self.size)
        for _ in range(self.k):
            self.frames.append(f)
        return np.concatenate(list(self.frames), axis=-1)

    def step(self, action):
        obs, r, d, info = self.env.step(action)
        pov = obs["pov"] if isinstance(obs, dict) and "pov" in obs else obs
        f = _preprocess_frame(pov, self.gray, self.size)
        self.frames.append(f)
        return np.concatenate(list(self.frames), axis=-1), r, d, info

    def close(self):
        return self.env.close()

# --------------------------
# Discrete action adapter for MineRL-like Dict action spaces
# --------------------------

@dataclass
class ActionSpec:
    name: str
    steps: List[Dict[str, Any]]
    comment: Optional[str] = None

    def __repr__(self) -> str:
        detail = self.comment if self.comment else ""
        return f"{self.name} ({detail})".strip()


class DiscreteActions:
    def __init__(self, camera_pitch=10, camera_yaw=10):
        self.camera_pitch = int(camera_pitch)
        self.camera_yaw = int(camera_yaw)
        self._base = {
            "attack": 0,
            "forward": 0,
            "back": 0,
            "left": 0,
            "right": 0,
            "jump": 0,
            "sprint": 0,
            "sneak": 0,
            "camera": [0, 0],
        }
        self.action_specs: List[ActionSpec] = []
        self._build_palette()
        # Backwards compatibility for callers that expect `.actions`
        self.actions = self.action_specs

    def _normalize(self, step: Dict[str, Any]) -> Dict[str, Any]:
        action = copy.deepcopy(self._base)
        action.update(step or {})
        if "camera" in action:
            cam = action["camera"]
            if not isinstance(cam, (list, tuple)) or len(cam) != 2:
                raise ValueError(f"camera action must be length-2 list/tuple, got {cam}")
            # MineRL expects pitch (up/down) as first element and yaw (left/right) second
            action["camera"] = [int(cam[0]), int(cam[1])]
        else:
            action["camera"] = [0, 0]
        return action

    def _add_action(self, name: str, steps: Any, comment: Optional[str] = None) -> None:
        if isinstance(steps, dict):
            steps = [steps]
        normalized = [self._normalize(step) for step in steps]
        self.action_specs.append(ActionSpec(name=name, steps=normalized, comment=comment))

    def _build_palette(self) -> None:
        # Primitive controls
        self._add_action("noop", {"camera": [0, 0]}, comment="idle")
        self._add_action("attack", {"attack": 1}, comment="swing in place")
        self._add_action("attack_forward", {"attack": 1, "forward": 1}, comment="advance while swinging")
        self._add_action("forward", {"forward": 1}, comment="step forward")
        self._add_action("back", {"back": 1}, comment="step back")
        self._add_action("jump", {"jump": 1}, comment="hop to clear obstacles")

        # Strafing and combinations
        self._add_action("strafe_left", {"left": 1}, comment="sidestep left")
        self._add_action("strafe_right", {"right": 1}, comment="sidestep right")
        self._add_action("attack_strafe_left", {"attack": 1, "left": 1}, comment="strafe left while swinging")
        self._add_action("attack_strafe_right", {"attack": 1, "right": 1}, comment="strafe right while swinging")
        self._add_action("forward_turn_right", {"forward": 1, "camera": [0, self.camera_yaw]}, comment="walk + look right")
        self._add_action("forward_turn_left", {"forward": 1, "camera": [0, -self.camera_yaw]}, comment="walk + look left")
        self._add_action("attack_turn_right", {"attack": 1, "camera": [0, self.camera_yaw]}, comment="swing + pan right")
        self._add_action("attack_turn_left", {"attack": 1, "camera": [0, -self.camera_yaw]}, comment="swing + pan left")

        # Camera nudges for aiming
        self._add_action("look_right", {"camera": [0, self.camera_yaw]}, comment="small yaw right")
        self._add_action("look_left", {"camera": [0, -self.camera_yaw]}, comment="small yaw left")
        self._add_action("look_up", {"camera": [-self.camera_pitch, 0]}, comment="tilt up")
        self._add_action("look_down", {"camera": [self.camera_pitch, 0]}, comment="tilt down")

        # Macro camera sweeps to quickly acquire targets
        sweep_right = [{"camera": [0, self.camera_yaw]} for _ in range(4)]
        sweep_left = [{"camera": [0, -self.camera_yaw]} for _ in range(4)]
        self._add_action("sweep_right", sweep_right, comment="scan right quadrant")
        self._add_action("sweep_left", sweep_left, comment="scan left quadrant")

        # Macro: advance toward perceived tree while braking swing
        advance_attack = [
            {"camera": [self.camera_pitch // 2, 0]},  # slight downward tilt
            {"forward": 1, "sprint": 1},
            {"forward": 1, "sprint": 1},
            {"forward": 1, "attack": 1},
        ]
        self._add_action("advance_swing", advance_attack, comment="close distance then swing")

        # Macro: step back and re-center camera to avoid overshooting
        retreat_reset = [
            {"back": 1},
            {"camera": [-self.camera_pitch, 0]},
            {"camera": [self.camera_pitch, 0]},
        ]
        self._add_action("retreat_reset", retreat_reset, comment="create space and re-align view")

    def to_minerl(self, idx: int) -> Any:
        return self[idx]

    def __len__(self) -> int:
        return len(self.action_specs)

    def __getitem__(self, idx: int) -> Any:
        spec = self.action_specs[idx]
        if len(spec.steps) == 1:
            return copy.deepcopy(spec.steps[0])
        return [copy.deepcopy(step) for step in spec.steps]

    @property
    def n(self) -> int:
        return len(self.action_specs)

    def map(self, idx: int) -> Any:
        return self[idx]

class DiscretizeWrapper:
    def __init__(self, env, action_mapper):
        self.env = env
        self.mapper = action_mapper

        # Spaces
        self.action_space = spaces.Discrete(self.mapper.n)
        self.observation_space = getattr(env, "observation_space", None)

        # ✅ forward common attrs expected by gym wrappers
        self.reward_range = getattr(env, "reward_range", (-float("inf"), float("inf")))
        self.metadata = getattr(env, "metadata", {})
        self.spec = getattr(env, "spec", None)

    def reset(self):
        return self.env.reset()

    def step(self, a):
        mapped = self.mapper[a] if hasattr(self.mapper, "__getitem__") else self.mapper.map(a)

        def _step_once(act):
            result = self.env.step(act)
            if isinstance(result, tuple) and len(result) == 5:
                obs, reward, terminated, truncated, info = result
                return {
                    "obs": obs,
                    "reward": reward,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "info": info,
                    "new_api": True,
                }
            elif isinstance(result, tuple) and len(result) == 4:
                obs, reward, done, info = result
                return {
                    "obs": obs,
                    "reward": reward,
                    "done": bool(done),
                    "info": info,
                    "new_api": False,
                }
            else:
                raise RuntimeError(f"Unexpected env.step return signature: {type(result)} -> {result}")

        if isinstance(mapped, list):
            total_reward = 0.0
            last_obs = None
            last_info = {}
            any_term = False
            any_trunc = False
            any_done = False
            uses_new_api = None

            for sub_action in mapped:
                outcome = _step_once(sub_action)
                total_reward += float(outcome["reward"])
                last_obs = outcome["obs"]
                last_info = outcome.get("info", {})
                uses_new_api = outcome["new_api"] if uses_new_api is None else uses_new_api

                if outcome["new_api"]:
                    any_term = any_term or outcome.get("terminated", False)
                    any_trunc = any_trunc or outcome.get("truncated", False)
                    if any_term or any_trunc:
                        break
                else:
                    any_done = any_done or outcome.get("done", False)
                    if any_done:
                        break

            if uses_new_api:
                return last_obs, total_reward, any_term, any_trunc, last_info
            return last_obs, total_reward, any_done, last_info

        outcome = _step_once(mapped)
        if outcome["new_api"]:
            return outcome["obs"], float(outcome["reward"]), outcome["terminated"], outcome["truncated"], outcome["info"]
        return outcome["obs"], float(outcome["reward"]), outcome["done"], outcome["info"]

    def close(self):
        return self.env.close()

    def render(self, *args, **kwargs):
        render_fn = getattr(self.env, "render", None)
        return render_fn(*args, **kwargs) if callable(render_fn) else None

    # Optional: forward any other attributes transparently
    def __getattr__(self, name):
        return getattr(self.env, name)


class RewardShapingWrapper:
    def __init__(self, env,
                 view_bonus: float = 0.2,
                 focus_delta_bonus: float = 0.1,
                 attack_align_bonus: float = 0.3,
                 log_bonus: float = 0.5,
                 attack_focus_threshold: float = 0.05):
        self.env = env
        self.view_bonus = float(view_bonus)
        self.focus_delta_bonus = float(focus_delta_bonus)
        self.attack_align_bonus = float(attack_align_bonus)
        self.log_bonus = float(log_bonus)
        self.attack_focus_threshold = float(attack_focus_threshold)

        self.prev_focus: float | None = None
        self.prev_logs: int | None = None
        self.prev_obs = None

        # Mirror expected spaces/metadata
        self.action_space = getattr(env, "action_space", None)
        self.observation_space = getattr(env, "observation_space", None)
        self.reward_range = getattr(env, "reward_range", (-float("inf"), float("inf")))
        self.metadata = getattr(env, "metadata", {})
        self.spec = getattr(env, "spec", None)

    def _extract_pov(self, obs):
        if isinstance(obs, dict):
            pov = obs.get("pov")
            if pov is not None:
                return np.asarray(pov)
        return None

    def _tree_focus_from_obs(self, obs) -> float:
        pov = self._extract_pov(obs)
        if pov is None or pov.ndim != 3 or pov.shape[-1] != 3:
            return 0.0
        h, w, _ = pov.shape
        if h == 0 or w == 0:
            return 0.0
        cy0, cy1 = int(h * 0.35), int(h * 0.65)
        cx0, cx1 = int(w * 0.35), int(w * 0.65)
        crop = pov[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            crop = pov
        crop = crop.astype(np.float32)
        r = crop[..., 0]
        g = crop[..., 1]
        b = crop[..., 2]
        wood_mask = (r > 90) & (g > 60) & (b < 80) & ((r - g) > 20)
        return float(wood_mask.mean()) if wood_mask.size else 0.0

    def _log_count(self, obs) -> int:
        if isinstance(obs, dict):
            inv = obs.get("inventory")
            if isinstance(inv, dict):
                try:
                    return int(inv.get("log", 0))
                except Exception:
                    return 0
        return 0

    def _has_attack(self, mapped_action: Any) -> bool:
        if mapped_action is None:
            return False
        seq = mapped_action if isinstance(mapped_action, list) else [mapped_action]
        for step in seq:
            if isinstance(step, dict) and step.get("attack", 0):
                return True
        return False

    def reset(self, *args, **kwargs):
        base = self.env.reset(*args, **kwargs)
        obs = base[0] if isinstance(base, tuple) else base
        self.prev_focus = self._tree_focus_from_obs(obs)
        self.prev_logs = self._log_count(obs)
        self.prev_obs = obs
        return base

    def step(self, action):
        mapper = getattr(self.env, "mapper", None)
        mapped_action = None
        if mapper is not None:
            try:
                mapped_action = mapper[action]
            except Exception:
                mapped_action = None

        outcome = self.env.step(action)

        if isinstance(outcome, tuple) and len(outcome) == 5:
            obs, reward, terminated, truncated, info = outcome
            old_api = False
        elif isinstance(outcome, tuple) and len(outcome) == 4:
            obs, reward, done, info = outcome
            terminated, truncated = bool(done), False
            old_api = True
        else:
            raise RuntimeError(f"Unexpected env.step return signature inside RewardShapingWrapper: {outcome}")

        focus = self._tree_focus_from_obs(obs)
        prev_focus = self.prev_focus if self.prev_focus is not None else 0.0
        focus_reward = self.view_bonus * focus
        focus_delta_reward = self.focus_delta_bonus * max(0.0, focus - prev_focus)
        attack_reward = 0.0
        if self._has_attack(mapped_action) and focus > self.attack_focus_threshold:
            attack_reward = self.attack_align_bonus * focus

        logs_now = self._log_count(obs)
        prev_logs = self.prev_logs if self.prev_logs is not None else 0
        log_gain = max(0, logs_now - prev_logs)
        log_reward = self.log_bonus * log_gain

        shaped_reward = float(reward) + focus_reward + focus_delta_reward + attack_reward + log_reward

        # update trackers
        self.prev_focus = focus
        self.prev_logs = logs_now
        self.prev_obs = obs

        info_out = dict(info) if isinstance(info, dict) else {}
        shaping_info = info_out.setdefault("shaping", {})
        shaping_info.update({
            "focus": focus,
            "bonus_view": focus_reward,
            "bonus_focus_delta": focus_delta_reward,
            "bonus_attack": attack_reward,
            "bonus_log": log_reward,
            "total_bonus": focus_reward + focus_delta_reward + attack_reward + log_reward,
        })

        if old_api:
            return obs, shaped_reward, bool(terminated), info_out
        return obs, shaped_reward, bool(terminated), bool(truncated), info_out

    def render(self, *args, **kwargs):
        render_fn = getattr(self.env, "render", None)
        return render_fn(*args, **kwargs) if callable(render_fn) else None

    def close(self):
        return self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)

# --------------------------
# Backend makers
# --------------------------

def _make_minerl(cfg: EnvConfig):
    if not has_package("minerl"):
        raise ImportError("minerl not installed")

    # Java 8 requirement check
    java_home = find_java8_home()
    if java_home is None:
        raise RuntimeError(
            "Java 8 (JDK 1.8) not found. Install Rosetta + Temurin 8 (recommended) or Zulu 8 ARM.\n"
            "• Rosetta: softwareupdate --install-rosetta --agree-to-license\n"
            "• Temurin 8: brew install --cask temurin@8   (Intel, needs Rosetta)\n"
            "• OR Zulu 8:  brew install --cask zulu8       (ARM, may be flaky with LWJGL)"
        )
    os.environ.setdefault("JAVA_HOME", java_home)

    if cfg.verbose and is_macos():
        if is_rosetta_installed():
            print("[env] Rosetta 2 detected on this system.")
        else:
            print("[env] Rosetta 2 not detected; if using Temurin (x86_64), install Rosetta 2.")

    import gym  # noqa
    import minerl  # noqa

    # env = importlib.import_module("gym").make(cfg.env_id)
    # env = DiscretizeWrapper(env, DiscreteActions(cfg.cam_pitch, cfg.cam_yaw))
    # env = FrameStackWrapper(env, k=cfg.frame_stack, gray=cfg.gray, size=cfg.size)

    env = gym.make(cfg.env_id)

    env = TimeLimit(env, max_episode_steps=cfg.max_steps)
    # 2) map actions first (if you have a Discretize wrapper)
    env = DiscretizeWrapper(env, DiscreteActions(cfg.cam_pitch, cfg.cam_yaw))

    # 3) optional dense rewards before observation preprocessing
    if cfg.reward_shaping:
        env = RewardShapingWrapper(
            env,
            view_bonus=cfg.shaping_view_bonus,
            focus_delta_bonus=cfg.shaping_focus_delta_bonus,
            attack_align_bonus=cfg.shaping_attack_bonus,
            log_bonus=cfg.shaping_log_bonus,
        )

    # 4) (optional) speed up via action repeat BEFORE framestack
    # only if you added this wrapper earlier
    # env = ActionRepeatWrapper(env, k=cfg.frame_skip)

    # 5) now observation preprocessing / stacking
    env = FrameStackWrapper(env, k=cfg.frame_stack, gray=cfg.gray, size=cfg.size)
    return env, "minerl"

def _make_gym_minecraft(cfg: EnvConfig):
    """
    Example of an ARM-native fallback. You need to `pip install gym-minecraft` and
    pick a roughly comparable task. This is a placeholder to keep your agent code stable.
    """
    if not has_package("gym_minecraft"):
        raise ImportError("gym_minecraft not installed")

    import gym_minecraft  # noqa
    import gym  # noqa

    # Choose a closest-analogue env if available
    # env_id = "MinecraftBasic-v0"  # replace with the task you prefer
    # env = importlib.import_module("gym").make(env_id)
    #
    # # Expect image obs already; if dict-like, try to find an RGB key
    # env = FrameStackWrapper(env, k=cfg.frame_stack, gray=cfg.gray, size=cfg.size)

    env = gym.make(cfg.env_id)

    env = TimeLimit(env, max_episode_steps=cfg.max_steps)
    # (if you have an action mapper here, apply it first)
    env = DiscretizeWrapper(env, DiscreteActions(cfg.cam_pitch, cfg.cam_yaw))

    if cfg.reward_shaping:
        env = RewardShapingWrapper(
            env,
            view_bonus=cfg.shaping_view_bonus,
            focus_delta_bonus=cfg.shaping_focus_delta_bonus,
            attack_align_bonus=cfg.shaping_attack_bonus,
            log_bonus=cfg.shaping_log_bonus,
        )

    # (optional) action repeat for speed
    # env = ActionRepeatWrapper(env, k=cfg.frame_skip)

    env = FrameStackWrapper(env, k=cfg.frame_stack, gray=cfg.gray, size=cfg.size)

    # Some ARM-native envs already have discrete actions; if not, you can build an adapter similar to DiscretizeWrapper
    if not hasattr(env, "action_space") or not hasattr(env.action_space, "n"):
        warnings.warn("[env] gym_minecraft action space is not discrete; you may need an adapter.")
    return env, "gym_minecraft"

# --------------------------
# Public factory
# --------------------------

def make_env(cfg: EnvConfig | None = None):
    """
    Returns (env), always a Gym-like env with:
      - processed observation: (H, W, C*k) uint8
      - Discrete action space if MineRL backend
    Selection order follows cfg.prefer; logs backend chosen.
    """
    cfg = cfg or EnvConfig()

    errors: list[str] = []

    for backend in cfg.prefer:
        try:
            if backend == "minerl":
                env, name = _make_minerl(cfg)
            elif backend == "gym_minecraft":
                env, name = _make_gym_minecraft(cfg)
            else:
                raise ValueError(f"Unknown backend '{backend}'")
            if cfg.verbose:
                print(f"[env] Using backend: {name}")
            return env
        except Exception as e:
            errors.append(f"{backend}: {e}")

    msg = "[env] Failed to create an environment with all preferred backends:\n" + \
          "\n".join(f"  - {er}" for er in errors) + \
          "\nTips:\n" \
          "  • For MineRL: install Rosetta + Temurin 8 (or Zulu 8 ARM) and `pip install minerl==0.4.4 gym==0.21`.\n" \
          "  • For gym_minecraft: `pip install gym-minecraft` and choose a comparable env id."
    raise RuntimeError(msg)
