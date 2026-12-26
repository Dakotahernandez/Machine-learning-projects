# Time Series Forecasting

LSTM and Transformer-based time series prediction with PyTorch, plus classical methods with statsmodels.

## Projects

### `lstm_forecaster.py` — LSTM Sequence Forecasting
- Sliding window approach for a single series
- Multi-step ahead prediction
- Works with synthetic data (sine waves) or a column of your own CSV
- Forecast vs actual plot, and error on the last 20% of the series

### `transformer_forecaster.py` — Transformer for Time Series
- Positional encoding + multi-head self-attention
- Encoder-only architecture adapted for regression
- Same synthetic series as the LSTM, so the two plots can be compared

### `classical_forecast.py` — ARIMA & Exponential Smoothing
- Auto ARIMA model selection
- Holt-Winters exponential smoothing
- Decomposition: trend + seasonal + residual
- ADF stationarity test
- ACF/PACF plots

## Quick Start

```bash
pip install -r requirements.txt

# LSTM forecasting (generates synthetic data by default)
python lstm_forecaster.py --epochs 50 --device auto

# Transformer forecasting
python transformer_forecaster.py --epochs 30 --device auto

# Classical methods
python classical_forecast.py

# Quick check: short series, one epoch
python lstm_forecaster.py --smoke
```
