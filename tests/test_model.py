"""Tests for the LSTM regressor output contract."""

import torch

from cmapss_rul.model import RULLSTM


def test_lstm_returns_positive_scalar_rul_for_each_sequence():
    model = RULLSTM(input_size=24, hidden_size=8, layers=1)
    predictions = model(torch.randn(3, 30, 24))
    assert predictions.shape == (3,)
    assert torch.isfinite(predictions).all()
    assert (predictions > 0).all()
