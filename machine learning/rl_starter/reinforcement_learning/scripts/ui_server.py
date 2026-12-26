"""
ui_server.py: local control panel for the RL scripts.

It starts processes, so it only ever listens on 127.0.0.1, only answers
requests addressed to that name, and refuses requests sent by other websites.

Usage:
    python scripts/ui_server.py
    python scripts/ui_server.py --port 8080
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import PIPE, Popen
from typing import Any
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "ui"
MODELS_DIR = ROOT / "models"

MAX_BODY_BYTES = 64 * 1024
# one plain file name: no folders, no leading dot or dash, no trailing dot or space
SAFE_NAME = re.compile(r"[A-Za-z0-9_]([A-Za-z0-9_. -]{0,98}[A-Za-z0-9_-])?")


class ProcessManager:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: Popen[str] | None = None
        self.command: list[str] | None = None
        self.lines: list[str] = []

    def start(self, command: list[str]) -> bool:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return False
            self.command = command
            self.lines = [f"CMD: {' '.join(command)}"]
            # unbuffered, so log lines reach the page while the script is still running
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            self.proc = Popen(
                command, stdout=PIPE, stderr=PIPE, cwd=str(ROOT), env=env,
                text=True, encoding="utf-8", errors="replace",
            )
            threading.Thread(target=self._drain, args=(self.proc.stdout, "stdout"), daemon=True).start()
            threading.Thread(target=self._drain, args=(self.proc.stderr, "stderr"), daemon=True).start()
            return True

    def _drain(self, stream, label: str):
        if stream is None:
            return
        for line in stream:
            with self.lock:
                prefix = "[stderr] " if label == "stderr" else ""
                self.lines.append(prefix + line.rstrip())
                if len(self.lines) > 2000:
                    self.lines = self.lines[-2000:]

    def stop(self) -> None:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()

    def status(self) -> dict[str, Any]:
        with self.lock:
            if not self.proc:
                return {"state": "idle", "command": None}
            code = self.proc.poll()
            if code is None:
                return {"state": "running", "command": " ".join(self.command or [])}
            return {"state": f"exit({code})", "command": " ".join(self.command or [])}

    def get_logs(self) -> list[str]:
        with self.lock:
            return list(self.lines)


MANAGER = ProcessManager()


def find_python() -> str:
    for candidate in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def read_int(payload: dict[str, Any], key: str, default: int, low: int, high: int) -> str:
    value = int(payload.get(key, default))
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    return str(value)


def read_choice(payload: dict[str, Any], key: str, choices: tuple[str, ...]) -> str:
    value = payload.get(key, choices[0])
    if value not in choices:
        raise ValueError(f"{key} must be one of: {', '.join(choices)}")
    return value


def read_name(value: Any, what: str) -> str:
    if not isinstance(value, str) or not SAFE_NAME.fullmatch(value):
        raise ValueError(f"{what} may only use letters, digits, spaces, '_', '-' and '.', and must start with a letter or digit")
    return value


def read_model_path(payload: dict[str, Any], default_name: str) -> str:
    """Loading a model file can run code stored in it, so only files in our own models folder are accepted."""
    value = payload.get("model_path") or f"models/{default_name}.zip"
    if not isinstance(value, str):
        raise ValueError("model_path must be text")
    name = read_name(value.replace("\\", "/").removeprefix("models/"), "model name")
    path = MODELS_DIR / name
    if path.suffix != ".zip" or not path.is_file():
        raise ValueError(f"no such model: models/{name}")
    return str(path)


def build_command(payload: dict[str, Any]) -> list[str]:
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    python = find_python()

    task = payload.get("task")
    game = payload.get("game")
    device = read_choice(payload, "device", ("auto", "cpu", "cuda"))
    default_name = {"lunarlander": "lunarlander_ppo", "pong": "pong_dqn"}.get(game, "run")
    run_name = read_name(payload.get("run_name") or default_name, "run_name")
    save_path = str(MODELS_DIR / f"{run_name}.zip")
    log_dir = str(ROOT / "runs" / run_name)

    if task == "train" and game == "lunarlander":
        cmd = [
            python,
            str(ROOT / "scripts" / "train_lunarlander_ppo.py"),
            "--timesteps",
            read_int(payload, "timesteps", 500_000, 1, 10**10),
            "--n-envs",
            read_int(payload, "n_envs", 16, 1, 256),
            "--device",
            device,
            "--vec-env",
            read_choice(payload, "vec_env", ("subproc", "dummy")),
            "--run-name",
            run_name,
            "--save-path",
            save_path,
            "--log-dir",
            log_dir,
            "--verbose",
            read_int(payload, "verbose", 0, 0, 2),
        ]
        if payload.get("vec_normalize"):
            cmd.append("--vec-normalize")
        return cmd

    if task == "eval" and game == "lunarlander":
        return [
            python,
            str(ROOT / "scripts" / "eval_lunarlander_ppo.py"),
            "--episodes",
            read_int(payload, "episodes", 3, 1, 10_000),
            "--device",
            device,
            "--model-path",
            read_model_path(payload, default_name),
        ]

    if task == "train" and game == "pong":
        return [
            python,
            str(ROOT / "scripts" / "train_pong_dqn.py"),
            "--timesteps",
            read_int(payload, "timesteps", 1_000_000, 1, 10**10),
            "--n-envs",
            read_int(payload, "n_envs", 1, 1, 256),
            "--device",
            device,
            "--run-name",
            run_name,
            "--save-path",
            save_path,
            "--log-dir",
            log_dir,
            "--verbose",
            read_int(payload, "verbose", 0, 0, 2),
        ]

    if task == "eval" and game == "pong":
        return [
            python,
            str(ROOT / "scripts" / "eval_pong_dqn.py"),
            "--episodes",
            read_int(payload, "episodes", 3, 1, 10_000),
            "--device",
            device,
            "--model-path",
            read_model_path(payload, default_name),
        ]

    raise ValueError("Invalid task/game")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _send(self, status: int, data: Any, content_type: str = "application/json") -> None:
        body = data if isinstance(data, (bytes, bytearray)) else json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _is_local(self) -> bool:
        """True if the request is addressed to this server by its local name and does not come from another website.

        Checking Host stops DNS rebinding (a site whose name resolves to 127.0.0.1).
        Checking Origin stops a page on another site from posting here in the background.
        """
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def do_GET(self):
        if not self._is_local():
            return self._send(HTTPStatus.FORBIDDEN, {"error": "local requests only"})
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            content = (UI_DIR / "index.html").read_bytes()
            return self._send(HTTPStatus.OK, content, "text/html")
        if parsed.path == "/app.js":
            return self._send(HTTPStatus.OK, (UI_DIR / "app.js").read_bytes(), "text/javascript")
        if parsed.path == "/style.css":
            return self._send(HTTPStatus.OK, (UI_DIR / "style.css").read_bytes(), "text/css")
        if parsed.path == "/status":
            return self._send(HTTPStatus.OK, MANAGER.status())
        if parsed.path == "/logs":
            return self._send(HTTPStatus.OK, {"lines": MANAGER.get_logs()})
        if parsed.path == "/models":
            params = parse_qs(parsed.query)
            game = params.get("game", [None])[0]
            files = sorted(p.name for p in MODELS_DIR.glob("*.zip"))
            if game == "lunarlander":
                files = [f for f in files if "lunar" in f.lower()]
            if game == "pong":
                files = [f for f in files if "pong" in f.lower()]
            return self._send(HTTPStatus.OK, {"files": files})
        return self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        if not self._is_local():
            return self._send(HTTPStatus.FORBIDDEN, {"error": "local requests only"})
        if self.headers.get_content_type() != "application/json":
            return self._send(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "send application/json"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= MAX_BODY_BYTES:
                return self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request too large"})
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except ValueError:
            return self._send(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON"})

        if self.path == "/run":
            try:
                cmd = build_command(payload)
                started = MANAGER.start(cmd)
                if not started:
                    return self._send(HTTPStatus.CONFLICT, {"error": "process already running"})
                return self._send(HTTPStatus.OK, {"ok": True, "command": cmd})
            except Exception as exc:
                return self._send(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        if self.path == "/stop":
            MANAGER.stop()
            return self._send(HTTPStatus.OK, {"ok": True})

        return self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})


def main() -> None:
    parser = argparse.ArgumentParser(description="RL web UI (this computer only)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"RL UI running at http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ...")
    finally:
        MANAGER.stop()
        server.server_close()


if __name__ == "__main__":
    main()
