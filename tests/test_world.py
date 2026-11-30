from pathlib import Path

import pytest

from er_agent.contracts import Event
from er_agent.world import World

SCEN = Path(__file__).parent.parent / "scenarios"


@pytest.fixture
def w():
    return World.from_json(SCEN / "base_example.json")


def test_facts_from_brief_example(w):
    f = w.to_facts()
    for fact in [("Patient", "P1"), ("Age", "P1", 72), ("HasSymptom", "P1", "ChestPain"), ("LowBloodPressure", "P1"),
                 ("LowOxygen", "P1"), ("Elderly", "P1"), ("Doctor", "D1"), ("Specialty", "D1", "Cardiology"),
                 ("Available", "D1"), ("Bed", "ICU1"), ("Type", "ICU1", "ICU"), ("Available", "ICU1"),
                 ("PatientWaiting", "P1"), ("Fever", "P2")]:
        assert fact in f, fact
    assert ("LowOxygen", "P3") not in f


def test_events_update_state(w):
    w.apply_event(Event(1, "resource_unavailable", {"id": "ICU1"}))
    f = w.to_facts()
    assert ("Available", "ICU1") not in f and ("InService", "ICU1") not in f
    w.apply_event(Event(2, "patient_arrival", {"patient": {"id": "P9", "age": 50, "vitals": {"hr": 80}}}))
    assert ("PatientWaiting", "P9") in w.to_facts()
    w.apply_event(Event(3, "vitals_update", {"pid": "P3", "vitals": {"spo2": 85}}))
    assert ("LowOxygen", "P3") in w.to_facts() and len(w.patients["P3"].history) == 3


def test_extends_merges_events():
    w = World.from_json(SCEN / "dynamic_icu_lost.json")
    assert set(w.patients) == {"P1", "P2", "P3"} and len(w.events) == 3


def test_duplicate_id_rejected(w):
    with pytest.raises(ValueError):
        w.add_patient({"id": "P1", "age": 3, "vitals": {}})
