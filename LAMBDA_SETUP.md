# Lambda GPU Training Setup

Use this checklist to reproduce the working MineRL environment on a fresh **Lambda Labs** GPU instance (Ubuntu 22.04 + Lambda Stack). Replace placeholders like `<PUBLIC_IP>` or `<user>` with your values. It can be run on other remote GPU instances with the same techniques, though connecting into other services may work differently. Consult the website of your remote service of choice for more information.

## 1. SSH In

```bash
ssh -i ~/.ssh/lambda.pem ubuntu@<PUBLIC_IP>
```

## 2. Install System Packages

```bash
sudo apt update
sudo apt install -y \
  openjdk-8-jdk python3.10 python3.10-venv python3.10-dev \
  build-essential git cmake ffmpeg libsm6 libxext6 \
  libjpeg-dev zlib1g-dev libfreetype6-dev libopenjp2-7 libtiff5 \
  xvfb x11-utils mesa-utils libgl1-mesa-dev libglu1-mesa libglu1-mesa-dev \
  freeglut3-dev mesa-common-dev libgl1-mesa-glx \
  tigervnc-standalone-server xfce4
```

## 3. Configure Java 8

```bash
sudo update-alternatives --config java      # select java-8-openjdk-amd64
sudo update-alternatives --config javac
echo 'export JAVA_HOME=/usr/lib/jvm/java-8-openjdk-amd64' >> ~/.bashrc
echo 'export PATH=$JAVA_HOME/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
java -version   # should report 1.8.0_xxx
```

## 4. Clone Repo & Create Virtualenv

```bash
git clone https://github.com/<user>/EnderBrain.git   # or use PAT-auth
cd EnderBrain
python3.10 -m venv minerl-venv
source minerl-venv/bin/activate
python -m pip install --upgrade 'pip<24.1' 'setuptools==65.5.1' 'wheel<0.40' 'Cython<0.29.37'
```

## 5. Install Patched MineRL 0.4.4

```bash
python -m pip download minerl==0.4.4
tar xf minerl-0.4.4.tar.gz
sed -i 's/com.github.xcfrg:MixinGradle:0.6-SNAPSHOT/org.spongepowered:mixingradle:0.7-SNAPSHOT/' \
    minerl-0.4.4/minerl/Malmo/Minecraft/build.gradle
chmod +x minerl-0.4.4/minerl/Malmo/Minecraft/gradlew
python -m pip install ./minerl-0.4.4
```

## 6. Python Requirements

Ensure `requirements.txt` does **not** contain `./minerl` or `gym-minecraft`, then:

```bash
python -m pip install -r requirements.txt
```

## 7. Verify MineRL Import

```bash
python - <<'PY'
import minerl, pkgutil
print("minerl:", minerl.__file__)
print("submodules:", sorted(m.name for m in pkgutil.iter_modules(minerl.__path__)))
PY
```

## 8. Start Virtual Display (TigerVNC)

```bash
vncserver :1 -geometry 1280x720 -depth 24   # set password on first run
export DISPLAY=:1
DISPLAY=:1 glxinfo | grep "OpenGL"          # expect Mesa llvmpipe output
```

Re-run `vncserver :1 ...` and `export DISPLAY=:1` after reboots. Stop with `vncserver -kill :1`.

## 9. Sanity Test

```bash
source ~/EnderBrain/minerl-venv/bin/activate
export DISPLAY=:1
python train_sanity.py
```

## 10. Start Training (tmux recommended)

```bash
tmux new -s enderbrain
source ~/EnderBrain/minerl-venv/bin/activate
export DISPLAY=:1
python train_dqn.py --config config.yaml
```

- Detach: `Ctrl-b` then `d`
- Reattach: `tmux attach -t enderbrain`
- Logs → `runs/<timestamp>/`
- Checkpoints → `checkpoints/<timestamp>/`

## 11. Shutdown Cleanup

```bash
tmux kill-session -t enderbrain    # after stopping training
vncserver -kill :1
deactivate
exit
```

Terminate the Lambda instance in the console to stop billing. Copy checkpoints/logs off the machine before shutting down if you need them locally.