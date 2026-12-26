from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stable_baselines3 import DQN

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from rl_utils.device import pick_device
from rl_utils.envs import build_pong_env
from rl_utils.evaluation import run_episodes
from rl_utils.paths import find_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DQN on Atari Pong")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--model-path", type=str, default="models/pong_dqn.zip")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-render", action="store_true", help="Print rewards only, without opening a window")
    args = parser.parse_args()

    device = pick_device(args.device)

    env = build_pong_env(render_mode=None if args.no_render else "human")
    model_path = find_model(args.model_path)
    model = DQN.load(str(model_path), env=env, device=device)

    run_episodes(model, env, args.episodes)
    env.close()


if __name__ == "__main__":
    main()
