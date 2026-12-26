from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_dirs() -> dict[str, Path]:
    root = project_root()
    models = root / "models"
    runs = root / "runs"
    models.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    return {"root": root, "models": models, "runs": runs}


def find_model(path: str) -> Path:
    """Accept a path from the current folder or, like the default one, from the project folder."""
    for folder in (Path.cwd(), project_root()):
        for candidate in (folder / path, folder / f"{path}.zip"):
            if candidate.is_file():
                return candidate.resolve()
    raise SystemExit(f"Model not found: {path}. Train one first, or pass --model-path.")
