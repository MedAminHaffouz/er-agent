from pathlib import Path

import pytest

from er_agent.agent import Agent, render
from er_agent.world import World

SCEN = Path(__file__).parent.parent / "scenarios"
MODELS = Path(__file__).parent.parent / "models"


def run(name, **kw):
    a = Agent(World.from_json(SCEN / f"{name}.json"), **kw)
    return a, a.run()


def test_base_happy_path(stubs):
    a, log = run("base_example", **stubs)
    first = next(e for e in log if e["kind"] == "cycle")
    assert first["allocation"]["assignments"]["P1"] == {"bed": "ICU1", "doctor": "D1"}
    assert ("PatientIn", "P1", "ICU1") in a.world.dyn
    assert all(any(f[0] == "TreatedBy" and f[1] == p for f in a.world.dyn) for p in ("P1", "P2", "P3"))
    assert "CYCLE 1" in render(log)


def test_icu_lost_replans(stubs):
    a, log = run("dynamic_icu_lost", **stubs)
    reasons = [e["reason"] for e in log if e["kind"] == "cycle"]
    assert any("new patient P4" in r for r in reasons)
    assert any("plan invalidated" in r for r in reasons)
    assert any("ICU1 available" in r for r in reasons)
    assert any(f[0] == "PatientIn" and f[2] == "ICU1" for f in a.world.dyn)      # ICU used again at the end


def test_deterioration_changes_requirements(stubs):
    a, log = run("dynamic_deterioration", **stubs)
    assert any("risk change for P2" in e["reason"] for e in log if e["kind"] == "cycle")


@pytest.mark.skipif(not (MODELS / "ml_rf.joblib").exists() or not (MODELS / "dl_gru.pt").exists(),
                    reason="trained models not built")
def test_real_models_deterioration_driven_by_dl():
    _, log = run("dynamic_deterioration")
    c = next(e for e in log if e["kind"] == "cycle" and "risk change for P2" in e["reason"])
    assert c["evidence"]["P2"]["dl"][0] == "Critical" and c["risk"]["P2"]["level"] == "Critical"
