import re
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from rl_utils.callbacks import calls_between
from rl_utils.evaluation import default_vecnorm_path
from rl_utils.paths import find_model, project_root

SMOKE = project_root() / "models" / "smoke"
TRAIN = "reinforcement_learning/scripts/train_lunarlander_ppo.py"
EVAL = "reinforcement_learning/scripts/eval_lunarlander_ppo.py"


@pytest.mark.parametrize("args, normalised", [
    (["--vec-normalize"], True),
    ([], False),  # runs second, so it also proves old statistics are not reused
    (["--vec-env", "dummy"], False),
])
def test_train_then_evaluate(run_script, args, normalised):
    run_script(TRAIN, "--smoke", *args)
    model = SMOKE / "lunarlander_ppo.zip"
    assert model.exists()
    assert (SMOKE / "lunarlander_ppo_best" / "best_model.zip").exists()
    assert list((SMOKE / "lunarlander_ppo_checkpoints").glob("*_256_steps.zip"))
    # a path relative to the project works from any folder
    out = run_script(EVAL, "--no-render", "--episodes", 2, "--model-path", "models/smoke/lunarlander_ppo.zip").stdout
    assert ("Using observation statistics" in out) == normalised
    assert re.search(r"Mean reward over 2 episodes: -?\d", out)


def test_models_with_the_old_observation_bounds_still_evaluate(run_script, tmp_path):
    import gymnasium as gym
    from rl_utils.envs import LUNAR_LANDER_ID
    from stable_baselines3 import PPO

    env = gym.make(LUNAR_LANDER_ID)
    space = env.observation_space
    env.observation_space = gym.spaces.Box(space.low * 0.6, space.high * 0.6, dtype=space.dtype)
    PPO("MlpPolicy", env, device="cpu").save(tmp_path / "old.zip")
    assert "Episode 1" in run_script(EVAL, "--no-render", "--episodes", 1, "--model-path", "old.zip").stdout


def test_pong_smoke(run_script):
    pytest.importorskip("ale_py")
    run_script("reinforcement_learning/scripts/train_pong_dqn.py", "--smoke")
    out = run_script("reinforcement_learning/scripts/eval_pong_dqn.py", "--no-render", "--episodes", 1,
                     "--model-path", "models/smoke/pong_dqn.zip").stdout
    reward = float(re.search(r"Episode 1: reward (\S+)", out)[1])
    assert -21 <= reward <= 21


def test_callback_frequency_counts_all_envs():
    assert calls_between(50_000, 16) == 3125
    assert calls_between(5, 16) == 1


def test_find_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("mine.zip").write_bytes(b"x")
    assert find_model("mine") == find_model("mine.zip") == (tmp_path / "mine.zip").resolve()
    with pytest.raises(SystemExit, match="Model not found"):
        find_model("other.zip")
    assert default_vecnorm_path(Path("models/v1.5.zip")).name == "v1.5_vecnormalize.pkl"
