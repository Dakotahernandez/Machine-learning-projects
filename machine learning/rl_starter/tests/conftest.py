"""Shared helpers. Each test file covers one project and needs only that project's requirements plus pytest."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

for project in ("deep_learning", "nlp", "computer_vision", "generative", "time_series",
                "supervised_learning", "gemma", "reinforcement_learning", "reinforcement_learning/scripts"):
    sys.path.insert(0, str(ROOT / project))


@pytest.fixture
def run_script(tmp_path):
    """Run a script the way a user would, from an unrelated folder, and return the finished process."""

    def run(script, *args, ok=True):
        done = subprocess.run(
            [sys.executable, str(ROOT / script), *map(str, args)],
            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=280,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        print(done.stdout, done.stderr, sep="\n")
        if ok:
            assert done.returncode == 0, done.stderr[-3000:]
        return done

    return run


@pytest.fixture
def smoke_outputs(tmp_path):
    """Names of the files a --smoke run left behind. Nothing may land outside outputs/smoke."""

    def names():
        files = [p for p in tmp_path.rglob("*") if p.is_file()]
        smoke = tmp_path / "outputs" / "smoke"
        assert files and all(smoke in p.parents for p in files), files
        assert all(p.stat().st_size > 0 for p in files)
        return {p.name for p in files}

    return names
