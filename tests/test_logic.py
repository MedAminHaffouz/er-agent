from pathlib import Path

from er_agent.logic import ask, build_kb, unify
from er_agent.logic.kb import KB, Rule
from er_agent.world import World

SCEN = Path(__file__).parent.parent / "scenarios"


def test_unify_brief_example():
    assert unify(("RequiresSpecialist", "?x", "Cardiology"), ("RequiresSpecialist", "P1", "Cardiology")) == {"?x": "P1"}


def test_unify_failures():
    assert unify(("A", "?x", "B"), ("A", "P1", "C")) is None             # constant clash
    assert unify(("A", "?x"), ("A", "P1", "P2")) is None                   # arity
    assert unify("?x", ("f", "?x")) is None                                # occurs check
    assert unify(("A", "?x", "?x"), ("A", "P1", "P2")) is None             # same var, two values


def _kb(dl_p=0.91):
    w = World.from_json(SCEN / "base_example.json")
    kb = build_kb(w.to_facts() | {("ML_Risk", "P1", "High", 0.87), ("DL_Risk", "P1", "Critical", dl_p)})
    kb.forward_chain()
    return kb


def test_forward_chaining_derives_contract2():
    kb = _kb()
    for f in [("RequiresICU", "P1"), ("RequiresBed", "P1", "ICU"), ("RequiresSpecialist", "P1", "Cardiology"),
              ("Priority", "P1", 4), ("RequiresUrgentEvaluation", "P1"), ("RiskLevel", "P3", "Low"),
              ("RequiresSpecialist", "P3", "General"), ("RiskLevel", "P2", "Medium")]:
        assert f in kb.facts, f
    assert "DL_Risk(P1, Critical, 0.91)" in kb.explain(("RequiresICU", "P1"))


def test_resolution_proves_and_fails():
    kb = _kb()
    p = ask(kb, ("RequiresICU", "P1"))
    assert p.ok and "□" in str(p)
    assert not ask(kb, ("RequiresICU", "P3")).ok
    assert ask(kb, ("RequiresICU", "?p"), all_answers=True).answers == [{"?p": "P1"}]


def test_gate_below_threshold_falls_back_to_symbolic():
    kb = _kb(dl_p=0.5)                          # DL not trusted
    assert ("NeuralCritical", "P1") not in kb.facts
    assert ("CriticalRisk", "P1") in kb.facts    # still critical through symbolic rule S4 (low BP, low SpO2, tachypnea)
    assert kb.sources(("CriticalRisk", "P1")) == {"symbolic"}


def test_stratified_negation_max_severity():
    kb = KB()
    kb.add_rules([Rule((("A", "?x"),), ("High", "?x"), "r1"),
                  Rule((("P", "?x"), ("not", ("High", "?x"))), ("Low", "?x"), "r2", stratum=1)])
    kb.reset_from({("P", "a"), ("P", "b"), ("A", "a")})
    kb.forward_chain()
    assert ("Low", "b") in kb.facts and ("Low", "a") not in kb.facts
