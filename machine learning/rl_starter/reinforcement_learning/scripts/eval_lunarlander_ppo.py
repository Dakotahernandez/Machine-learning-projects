from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from rl_utils.device import pick_device
from rl_utils.envs import LUNAR_LANDER_ID
from rl_utils.evaluation import default_vecnorm_path, run_episodes
from rl_utils.paths import ensure_dirs, find_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PPO on LunarLander")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--model-path", type=str, default="models/lunarlander_ppo.zip")
    parser.add_argument("--vecnorm-path", type=str, default=None,
                        help="VecNormalize statistics (default: the file saved next to the model, if any)")
    parser.add_argument("--no-render", action="store_true", help="Print rewards only, without opening a window")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    ensure_dirs()
    device = pick_device(args.device)

    def make_env():
        return gym.make(LUNAR_LANDER_ID, render_mode=None if args.no_render else "human")

    env = DummyVecEnv([make_env])

    model_path = find_model(args.model_path)
    vecnorm_path = Path(args.vecnorm_path) if args.vecnorm_path else default_vecnorm_path(model_path)
    if args.vecnorm_path and not vecnorm_path.exists():
        parser.error(f"--vecnorm-path not found: {vecnorm_path}")
    if vecnorm_path.exists():
        print(f"Using observation statistics from {vecnorm_path}")
        env = VecNormalize.load(str(vecnorm_path), env)
        env.training = False
        env.norm_reward = False

    # v2 declared narrower observation bounds, and loading insists that they match exactly
    spaces = {"observation_space": env.observation_space}
    model = PPO.load(str(model_path), env=env, device=device, custom_objects=spaces)

    run_episodes(model, env, args.episodes)
    env.close()


if __name__ == "__main__":
    main()
