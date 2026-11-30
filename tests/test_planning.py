from pathlib import Path

import pytest

from er_agent.contracts import Allocation, Event, validate
from er_agent.logic import build_kb
from er_agent.planning import SCHEMAS, goals_from_allocation, plan, plan_by_priority
from er_agent.world import World

SCEN = Path(__file__).parent.parent / "scenarios"
ALLOC = Allocation({"P1": {"bed": "ICU1", "doctor": "D1"}, "P2": {"bed": "EB1", "doctor": "D2"},
                    "P3": {"bed": None, "doctor": None}}, 5.0)


@pytest.fixture
def state():
    w = World.from_json(SCEN / "base_example.json")
    kb = build_kb(w.to_facts() | {("DL_Risk", "P1", "Critical", 0.91)})
    kb.forward_chain()
    return w, frozenset(kb.facts)


def test_plan_valid_and_ordered(state):
    _, s = state
    r = plan_by_priority(s, ALLOC, {"P1": 4, "P2": 2})
    names = [str(a) for a in r.plan]
    assert validate(r.plan, s) == (True, None)
    assert names.index("ReserveICUBed(P1, ICU1)") < names.index("TransferPatient(P1, ICU1)")
    assert names[0].endswith("(P1, D1)")                       # critical patient first


def test_joint_planner_reaches_same_goal(state):
    _, s = state
    pos, neg = goals_from_allocation(ALLOC, s)
    r = plan(s, pos, neg)
    assert r.plan and validate(r.plan, s)[0]


def test_cannot_transfer_before_reserving(state):
    _, s = state
    transfer = next(sc for sc in SCHEMAS if sc.name == "TransferPatient").ground({"P": "P1", "B": "ICU1"})
    assert not validate([transfer], s)[0]


def test_plan_invalidated_when_icu_lost(state):
    w, s = state
    r = plan_by_priority(s, ALLOC, {"P1": 4, "P2": 2})
    derived = s - w.to_facts()
    w.apply_event(Event(1, "resource_unavailable", {"id": "ICU1"}))
    s2 = frozenset(w.to_facts() | derived)
    ok, idx = validate(r.plan, s2)
    assert not ok and str(r.plan[idx]) == "ReserveICUBed(P1, ICU1)"


def test_unreachable_goal_returns_none(state):
    _, s = state
    r = plan(s - {("Available", "ICU1")}, frozenset({("PatientIn", "P1", "ICU1")}))
    assert r.plan is None
