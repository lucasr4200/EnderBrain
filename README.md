# EnderBrain

EnderBrain is a Deep Q-Network (DQN) agent tailored for the **MineRLTreechop-v0** task. The project contains a modular training stack (replay buffers, agents, model heads, env factory) plus tooling for evaluation, exporting checkpoints, and manual play-throughs.

The repository is designed for both local experimentation and longer remote runs (e.g. Lambda Labs). See [LAMBDA_SETUP.md](LAMBDA_SETUP.md) for a complete GPU bootstrap walkthrough.

---

## Features

- **Flexible env factory** – chooses between MineRL or fallback environments, applies wrappers, stacking, custom reward shaping.
- **Dueling DQN** with prioritized replay, n-step returns, epsilon decay, target network sync, and gradient clipping.
- **Training scripts** for full runs (`train_dqn.py`) and a quick sanity rollout (`train_sanity.py`).
- **Evaluation & export tools** for checkpoint inspection, TorchScript conversion, sweep scoring, and human play (`eval_agent.py`, `play_treechop.py`, `export_from_ckpt.py`).
- **Patched MineRL build** with up-to-date Gradle dependencies (see installation section).

---

## Requirements

- Python **3.10** (MineRL 0.4.4 depends on gym<0.20, which only supports up to 3.10).
- Java **8 (JDK 1.8)**.
- System packages for Pillow (libjpeg, zlib, etc.) and OpenGL (Mesa) for headless rendering.
- MineRL 0.4.4 installed from source with the patched `build.gradle`.
- Optional GPU (training is mostly env-bound but a GPU accelerates PyTorch updates).
- Headless display (TigerVNC or Xvfb) when running on a server.

> **Tip:** All exact commands for Ubuntu 22.04 on Lambda Labs are documented in [LAMBDA_SETUP.md](LAMBDA_SETUP.md). Reuse that playbook for future instances.

---

## Local Setup (macOS / Linux)

1. **Create and activate a Python 3.10 environment**
   ```bash
   python3.10 -m venv minerl-venv
   source minerl-venv/bin/activate
   python -m pip install --upgrade 'pip<24.1' 'setuptools==65.5.1' 'wheel<0.40' 'Cython<0.29.37'
   ```

2. **Install system dependencies**
   - macOS (Homebrew): `brew install openjdk@8 cmake libjpeg libpng freetype`
   - Ubuntu: `sudo apt install -y openjdk-8-jdk libjpeg-dev zlib1g-dev libfreetype6-dev libopenjp2-7 libtiff5`

3. **Install MineRL 0.4.4 from source with patched Gradle**
   ```bash
   python -m pip download minerl==0.4.4
   tar xf minerl-0.4.4.tar.gz
   sed -i '' 's/com.github.xcfrg:MixinGradle:0.6-SNAPSHOT/org.spongepowered:mixingradle:0.7-SNAPSHOT/' \
       minerl-0.4.4/minerl/Malmo/Minecraft/build.gradle    # replace sed command with GNU sed on Linux
   chmod +x minerl-0.4.4/minerl/Malmo/Minecraft/gradlew
   python -m pip install ./minerl-0.4.4
   ```

4. **Install project requirements**
   ```bash
   python -m pip install -r requirements.txt
   ```

5. **Verify MineRL imports**
   ```bash
   python - <<'PY'
   import minerl, pkgutil
   print("minerl:", minerl.__file__)
   print("submodules:", sorted(m.name for m in pkgutil.iter_modules(minerl.__path__)))
   PY
   ```

6. **Configure a virtual display if headless**
   ```bash
   vncserver :1 -geometry 1280x720 -depth 24   # or Xvfb :1 …
   export DISPLAY=:1
   ```

---

## Quick Sanity Check

Use the light script to ensure the environment boots correctly:

```bash
source minerl-venv/bin/activate
export DISPLAY=:1          # omit if you have a physical monitor
python train_sanity.py
```

The script should print observation/action space info and roll random steps without crashing.

---

## Training

Primary entry point:

```bash
source minerl-venv/bin/activate
export DISPLAY=:1          # required for headless
python train_dqn.py --config config.yaml
```

Key config knobs in `config.yaml`:
- `max_steps_total`, `replay_capacity`, `learning_starts`
- `frame_size`, `num_stack`, `frame_skip`
- `prefer_backends` (MineRL vs fallback)
- `log_dir`, `save_dir`, and checkpoint cadence

Outputs:
- TensorBoard logs → `runs/<timestamp>/`
- Checkpoints/state → `checkpoints/<timestamp>/`

Run TensorBoard locally or via SSH port forwarding:

```bash
tensorboard --logdir runs --port 6006 --host localhost
```

---

## Evaluation & Export

- `python eval_agent.py --model <checkpoint> --config config.yaml`
- `python export_from_ckpt.py --ckpt <checkpoint> --outdir artifacts`
- `python play_treechop.py --ckpt artifacts/treechop_epXXXX_ts.pt` (manual play + overlay)
- `python eval_sweep.py` (batch score sweep of checkpoints)

---

## Repository Layout

```
├─ agent_dqn.py          # DQNAgent and config dataclass
├─ buffers.py            # Prioritized replay buffer implementation
├─ env_factory.py        # Backend selection, wrappers, reward shaping
├─ models/               # Nature CNN + Dueling head
├─ train_dqn.py          # Main training loop
├─ train_sanity.py       # Quick environment smoke test
├─ eval_*.py             # Evaluation utilities
├─ play_treechop.py      # Interactive viewer
├─ export_from_ckpt.py   # TorchScript/state export tool
├─ config.yaml           # Default hyperparameters
├─ requirements.txt      # Python dependencies
└─ LAMBDA_SETUP.md       # Detailed Lambda GPU bootstrap guide
```

---

## Troubleshooting Highlights

- **`Java 8 not found`** – ensure `JAVA_HOME` points to JDK 1.8 and Java alternatives select OpenJDK 8.
- **`No module named 'minerl.utils'`** – remove shadow copies of `minerl/`, reinstall the patched 0.4.4 tarball.
- **Headless display errors** – start `vncserver :1 -depth 24` (or Xvfb) and export `DISPLAY=:1`.
- **Pillow build failures** – install `libjpeg-dev`, `zlib1g-dev`, `libfreetype6-dev`, then reinstall Pillow 8.2.0.

---

## Contributing

PRs and issues are welcome. For new environments or backends, ensure both local (macOS) and headless (Ubuntu) workflows continue to function. Please run `train_sanity.py` before submitting changes touching the env stack.

---

## License

TBD – add your license of choice here if applicable.
