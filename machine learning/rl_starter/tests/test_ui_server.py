"""The RL control panel. Needs only the standard library and pytest."""

import http.client
import json
import sys
import threading
import time

import pytest
import ui_server


@pytest.fixture
def models(tmp_path, monkeypatch):
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "lunarlander_ppo.zip").write_bytes(b"x")
    (folder / "my run.zip").write_bytes(b"x")
    (tmp_path / "outside.zip").write_bytes(b"x")
    monkeypatch.setattr(ui_server, "MODELS_DIR", folder)
    return folder


@pytest.fixture
def started(monkeypatch):
    """Record commands instead of starting them."""
    commands = []
    monkeypatch.setattr(ui_server.MANAGER, "start", lambda command: commands.append(command) or True)
    return commands


@pytest.fixture
def request_to(models):
    server = ui_server.ThreadingHTTPServer(("127.0.0.1", 0), ui_server.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def send(method, path, body=None, **headers):
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        if body is not None:
            headers.setdefault("Content-Type", "application/json")
            body = body if isinstance(body, (str, bytes)) else json.dumps(body)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response.status, data

    send.port = port
    yield send
    server.shutdown()
    server.server_close()


TRAIN = {"task": "train", "game": "lunarlander", "timesteps": 1000, "n_envs": 2}


def test_page_and_run(request_to, started):
    assert request_to("GET", "/")[0] == 200
    assert json.loads(request_to("GET", "/models?game=lunarlander")[1]) == {"files": ["lunarlander_ppo.zip"]}
    status, _ = request_to("POST", "/run", TRAIN, Origin=f"http://127.0.0.1:{request_to.port}")
    assert status == 200
    command = started[0]
    assert command[command.index("--timesteps") + 1] == "1000"
    assert command[command.index("--run-name") + 1] == "lunarlander_ppo"


@pytest.mark.parametrize("headers, status", [
    ({"Origin": "https://evil.example"}, 403),
    ({"Origin": "null"}, 403),
    ({"Host": "evil.example"}, 403),
    ({"Content_Type": "text/plain"}, 415),  # the kind a browser sends across sites without asking first
])
def test_other_websites_cannot_start_a_run(request_to, started, headers, status):
    assert request_to("POST", "/run", TRAIN, **headers)[0] == status
    assert not started


def test_rebinding_host_cannot_read_logs(request_to):
    assert request_to("GET", "/logs", Host="evil.example:8000")[0] == 403


@pytest.mark.parametrize("body", ["{not json", "[1, 2]", '"text"', b"\xff\xfe"])
def test_bad_bodies_get_an_answer(request_to, started, body):
    assert request_to("POST", "/run", body)[0] == 400
    assert not started


def test_large_body_is_refused(request_to):
    assert request_to("POST", "/run", "", Content_Length=str(10**9))[0] == 413


@pytest.mark.parametrize("change", [
    {"run_name": "../../evil"}, {"run_name": "/etc/x"}, {"run_name": "a\\b"}, {"run_name": "--device"}, {"run_name": 5},
    {"device": "cuda; rm"}, {"vec_env": "--help"}, {"timesteps": 0}, {"n_envs": 9999}, {"timesteps": "many"},
    {"task": "delete"}, {"game": ["pong"]},
])
def test_bad_training_values(models, change):
    with pytest.raises((ValueError, TypeError)):
        ui_server.build_command({**TRAIN, **change})


@pytest.mark.parametrize("path", [
    "../outside.zip", "models/../../outside.zip", "/tmp/outside.zip", r"\\evil\share\model.zip", "C:/x.zip", "missing.zip",
])
def test_models_load_only_from_the_models_folder(models, path):
    with pytest.raises(ValueError):
        ui_server.build_command({"task": "eval", "game": "lunarlander", "model_path": path})


def test_evaluate_known_models(models):
    for name in ("lunarlander_ppo.zip", "my run.zip"):
        command = ui_server.build_command({"task": "eval", "game": "lunarlander", "model_path": f"models/{name}"})
        assert command[command.index("--model-path") + 1] == str(models / name)


def test_process_logs_arrive_while_running():
    manager = ui_server.ProcessManager()
    code = "import time; print('first \\u2713'); time.sleep(60)"
    assert manager.start([sys.executable, "-c", code])
    assert not manager.start([sys.executable, "-c", code])
    deadline = time.time() + 15
    while "first \u2713" not in manager.get_logs() and time.time() < deadline:
        time.sleep(0.05)
    assert "first \u2713" in manager.get_logs()
    assert manager.status()["state"] == "running"
    manager.stop()
    manager.proc.wait(timeout=15)
    assert manager.status()["state"].startswith("exit(")
