from pathlib import Path

import pytest
import torch

from er_agent.learning.dl.model import SeqRiskNet

MODEL = Path(__file__).parent.parent / "models" / "dl_gru.pt"


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_model_shapes_variable_length(cell):
    m = SeqRiskNet(5, 16, 1, 4, cell)
    x = torch.randn(3, 12, 5)
    out = m(x, torch.tensor([5, 12, 8]))
    assert out.shape == (3, 4)


@pytest.mark.skipif(not MODEL.exists(), reason="DL model not trained")
def test_predict_dl_trend_matters():
    from er_agent.learning.dl import predict_dl
    worse = [{"hr": 95 + 8 * t, "sbp": 120 - 8 * t, "spo2": 97 - 2 * t, "temp": 37.5, "rr": 18 + 2 * t} for t in range(6)]
    label, p = predict_dl(worse)
    assert label in ("High", "Critical") and 0 <= p <= 1
    assert predict_dl([{"hr": 75, "sbp": 125, "spo2": 98, "temp": 36.8, "rr": 15}] * 6)[0] in ("Low", "Medium")
