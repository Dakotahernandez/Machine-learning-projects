from __future__ import annotations

from pathlib import Path


def default_vecnorm_path(model_path: Path) -> Path:
    """Where the training script stores the normalisation statistics that belong to this model."""
    return model_path.with_name(f"{model_path.stem}_vecnormalize.pkl")


def run_episodes(model, env, episodes: int) -> list[float]:
    """Play full episodes in a single-env vector env and return each episode's total reward."""
    totals = []
    for episode in range(1, episodes + 1):
        obs = env.reset()
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, _ = env.step(action)
            total += float(rewards[0])
            done = bool(dones[0])
        totals.append(total)
        print(f"Episode {episode}: reward {total:.1f}", flush=True)
    if totals:
        print(f"Mean reward over {len(totals)} episodes: {sum(totals) / len(totals):.1f}", flush=True)
    return totals
