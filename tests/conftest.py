"""Stub predictors so logic/search/planning/agent tests run in CI without trained models."""
import pytest


def stub_ml(patient):
    v = patient["vitals"]
    score = (v.get("spo2", 98) < 90) + (v.get("sbp", 120) < 90) + (v.get("hr", 80) > 110) + (v.get("rr", 16) >= 24)
    return [("Low", 0.9), ("Medium", 0.8), ("High", 0.85), ("Critical", 0.9), ("Critical", 0.95)][score]


def stub_dl(history):
    first, last = history[0], history[-1]
    worsening = last.get("spo2", 98) < first.get("spo2", 98) - 3 or last.get("sbp", 120) < first.get("sbp", 120) - 15
    if worsening and last.get("spo2", 98) < 92:
        return ("Critical", 0.91)
    return ("Low", 0.9) if not worsening else ("High", 0.8)


@pytest.fixture
def stubs():
    return {"ml": stub_ml, "dl": stub_dl}
