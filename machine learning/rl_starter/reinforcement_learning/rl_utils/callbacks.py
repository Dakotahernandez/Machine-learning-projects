from __future__ import annotations

from pathlib import Path

from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback


def calls_between(timesteps: int, n_envs: int) -> int:
    """Callbacks count vector-env steps, and each of those is n_envs timesteps."""
    return max(timesteps // n_envs, 1)


def make_checkpoint_callback(save_freq: int, save_path: Path, name_prefix: str, n_envs: int = 1):
    return CheckpointCallback(
        save_freq=calls_between(save_freq, n_envs),
        save_path=str(save_path),
        name_prefix=name_prefix,
        save_replay_buffer=False,
        save_vecnormalize=False,
    )


def make_eval_callback(eval_env, best_model_dir: Path, log_path: Path, eval_freq: int, n_envs: int = 1):
    return EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(log_path),
        eval_freq=calls_between(eval_freq, n_envs),
        deterministic=True,
        render=False,
        n_eval_episodes=5,
    )
