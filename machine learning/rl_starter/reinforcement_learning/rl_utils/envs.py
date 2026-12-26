from __future__ import annotations

# Gymnasium 1.0 removed LunarLander-v2. v3 has the same observation and action layout.
LUNAR_LANDER_ID = "LunarLander-v3"

ATARI_INSTALL_HELP = (
    "Atari dependencies not found. Install with: "
    "python -m pip install -r requirements-atari.txt"
)


def build_pong_env(n_envs: int = 1, seed: int = 0, render_mode: str | None = None):
    """Pong with the usual Atari wrappers and four stacked frames, shared by training and evaluation."""
    try:
        import ale_py
        import cv2  # noqa: F401  (used by the frame resizing wrapper)
        import gymnasium as gym
        from stable_baselines3.common.env_util import make_atari_env
        from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage
    except ImportError as exc:
        raise SystemExit(f"{ATARI_INSTALL_HELP}\n({exc})") from exc

    gym.register_envs(ale_py)
    # AtariWrapper already repeats each action for 4 frames. ALE/Pong-v5 would repeat 4 more on top of that.
    env = make_atari_env(
        "ALE/Pong-v5",
        n_envs=n_envs,
        seed=seed,
        env_kwargs={"render_mode": render_mode, "frameskip": 1},
    )
    return VecTransposeImage(VecFrameStack(env, n_stack=4))
