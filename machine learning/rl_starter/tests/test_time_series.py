import numpy as np
import pytest

torch = pytest.importorskip("torch")

import lstm_forecaster
import transformer_forecaster


@pytest.mark.parametrize("script, args, files", [
    ("lstm_forecaster.py", [], {"lstm_forecast.png", "lstm_loss.png"}),
    ("lstm_forecaster.py", ["--horizon", 5], {"lstm_forecast.png", "lstm_loss.png"}),
    ("transformer_forecaster.py", [], {"transformer_forecast.png", "transformer_loss.png"}),
    ("classical_forecast.py", [], {
        "synthetic_decomposition.png", "synthetic_acf_pacf.png", "synthetic_forecast_comparison.png"}),
])
def test_smoke(run_script, smoke_outputs, script, args, files):
    run_script(f"time_series/{script}", "--smoke", *args)
    assert smoke_outputs() == files


def test_own_csv_with_a_date_column(run_script, tmp_path):
    csv = tmp_path / "sales.csv"
    rows = "\n".join(f"{2000 + i // 12}-{i % 12 + 1:02d}-01,{50 + i % 12 + i * 0.1:.2f}" for i in range(96))
    csv.write_text("date,sales\n" + rows + "\n")
    run_script("time_series/lstm_forecaster.py", "--csv", csv, "--window", 12, "--epochs", 1)
    run_script("time_series/classical_forecast.py", "--smoke", "--csv", csv, "--column", "sales")
    done = run_script("time_series/lstm_forecaster.py", "--csv", csv, "--column", "profit", ok=False)
    assert "'profit' not found" in done.stderr


@pytest.mark.parametrize("module", [lstm_forecaster, transformer_forecaster])
def test_scaler_round_trip_and_training_range(module):
    raw = np.arange(10, dtype=np.float32)
    scaler = module.MinMaxScaler()
    scaler.fit(raw[:5])
    scaled = scaler.transform(raw)
    assert scaled[0] == 0 and scaled[4] == pytest.approx(1) and scaled[-1] > 1
    np.testing.assert_allclose(scaler.inverse_transform(scaled), raw, rtol=1e-5)


@pytest.mark.parametrize("horizon", [1, 3])
def test_holdout_error_lines_up_predictions_with_targets(horizon):
    data = np.random.default_rng(0).random(50)
    window, train_size = 10, 40
    perfect = np.stack([data[s + window: s + window + horizon] for s in range(50 - window - horizon + 1)])
    assert lstm_forecaster.holdout_mse(perfect, data, train_size, window) == 0
    perfect[: train_size - window] += 1  # mistakes on training targets must not count
    assert lstm_forecaster.holdout_mse(perfect, data, train_size, window) == 0
    perfect[-1] += 1
    assert lstm_forecaster.holdout_mse(perfect, data, train_size, window) > 0


def test_transformer_takes_long_windows():
    model = transformer_forecaster.TransformerForecaster(max_len=600)
    assert model(torch.rand(2, 600, 1)).shape == (2, 1)
