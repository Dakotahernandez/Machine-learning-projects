from __future__ import annotations

import gymnasium as gym

# Gymnasium 1.0 replaced v2 with v3, which has the same observation and action layout.
# Installs that still have Gymnasium 0.29 only know v2.
LUNAR_LANDER_ID = "LunarLander-v3" if "LunarLander-v3" in gym.registry else "LunarLander-v2"

ATARI_INSTALL_HELP = (
    "Atari dependencies not found. Install with: "
    "python -m pip install -r requirements-atari.txt"
)


def build_pong_env(n_envs: int = 1, seed: int = 0, render_mode: str | None = None):
    """Pong with the usual Atari wrappers and four stacked frames, shared by training and evaluation."""
    try:
        import ale_py
        import cv2  # noqa: F401  (used by the frame resizing wrapper)
        from stable_baselines3.common.env_util import make_atari_env
        from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage
    except ImportError as exc:
        raise SystemExit(f"{ATARI_INSTALL_HELP}\n({exc})") from exc

    if hasattr(gym, "register_envs"):  # Gymnasium 1.0 and later
        gym.register_envs(ale_py)
    # AtariWrapper already repeats each action for 4 frames. ALE/Pong-v5 would repeat 4 more on top of that.
    env = make_atari_env(
        "ALE/Pong-v5",
        n_envs=n_envs,
        seed=seed,
        env_kwargs={"render_mode": render_mode, "frameskip": 1},
    )
    return VecTransposeImage(VecFrameStack(env, n_stack=4))
