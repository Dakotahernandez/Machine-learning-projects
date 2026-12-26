# Reinforcement Learning

Train game-playing agents with **Gymnasium + Stable-Baselines3 + PyTorch CUDA**.

## Projects

| Agent | Environment | Algorithm | Observations |
|-------|-------------|-----------|-------------|
| LunarLander | `LunarLander-v3` | PPO | Vectorised envs, optional VecNormalize |
| Pong | `ALE/Pong-v5` | DQN | Atari frame-stacking, CNN policy |

## Quick Start

```bash
pip install -r requirements.txt

# Quick check: a few hundred steps, saved under models/smoke
python scripts/train_lunarlander_ppo.py --smoke

# Train LunarLander
python scripts/train_lunarlander_ppo.py --timesteps 500000 --n-envs 16

# Evaluate (opens a window and prints each episode's reward)
python scripts/eval_lunarlander_ppo.py --episodes 5
python scripts/eval_lunarlander_ppo.py --episodes 5 --no-render
```

On Windows, `.\scripts\install_windows.ps1` makes a `.venv` here with a CUDA build of PyTorch. Then activate it with `.\.venv\Scripts\Activate.ps1` and use the same commands.

With `--vec-normalize`, training also saves `<run name>_vecnormalize.pkl` next to the model, and evaluation picks it up by itself.

LunarLander moved from v2 to v3 when Gymnasium 1.0 dropped v2. Observations and actions have the same layout, and the evaluation script accepts models trained on v2.

## Pong (Atari)

```bash
pip install -r requirements-atari.txt   # the game ROMs come with it
python scripts/train_pong_dqn.py --timesteps 1000000
python scripts/eval_pong_dqn.py --episodes 3
```

The replay buffer holds 100,000 stacked frames, which takes about 6 GB of memory.

Each chosen action is repeated for 4 frames. Older versions of these scripts repeated it for 16 by accident, so retrain a Pong model made before that change.

## Web UI

```bash
python scripts/ui_server.py             # then open http://127.0.0.1:8000
python scripts/ui_server.py --port 8080
```

The page starts training processes, so the server only listens on this computer, ignores requests that other websites send to it, and only loads models from the `models` folder. A `.zip` model can run code when it is loaded, so only put files there that you trust.

## TensorBoard

```bash
tensorboard --logdir runs
```

## Key Files

```
scripts/
├── train_lunarlander_ppo.py   # PPO training with checkpoints & eval callbacks
├── train_pong_dqn.py          # DQN training for Atari Pong
├── eval_lunarlander_ppo.py    # Evaluate & render LunarLander agent
├── eval_pong_dqn.py           # Evaluate & render Pong agent
├── ui_server.py               # Local web UI server
└── install_windows.ps1        # One-click Windows setup

rl_utils/
├── callbacks.py               # Checkpoint & evaluation callbacks
├── device.py                  # CPU / CUDA choice
├── envs.py                    # Environment names and the Pong wrappers
├── evaluation.py              # Episode loop shared by the eval scripts
├── paths.py                   # Project path helpers
└── seeding.py                 # Reproducibility utilities
```