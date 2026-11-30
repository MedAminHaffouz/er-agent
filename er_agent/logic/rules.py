"""Domain rule base (Block 2) — loosely coupled neurosymbolic design.

Three sources of evidence reach the same fused predicates:

  symbolic  : hand-written clinical-style rules over discretized vitals  -> Symbolic{Medium,High,Critical}
  neural    : ML_Risk / DL_Risk facts, accepted only above a confidence gate -> Neural{Medium,High,Critical}
  learned   : Horn rules extracted from a decision tree (Member 4)        -> LearnedHigh
  fusion    : any source -> MediumRisk / HighRisk / CriticalRisk  (max-severity policy via RiskLevel)

Strata:  0 = definite rules (usable by resolution)
         1 = RiskLevel + defaults (negation as failure, closed world on stratum 0)
         2 = requirements derived from RiskLevel (bed type, priority)

Output predicates (Contract 2): RiskLevel, Priority, RequiresBed, RequiresSpecialist, RequiresUrgentEvaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

from er_agent.logic.kb import KB, Rule

X, P = "?x", "?p"
NEURAL_GATE = 0.70          # confidence needed to trust a single neural prediction
CORROBORATED_GATE = 0.50    # lower gate when the prediction is corroborated by a symptom
LEARNED_RULES_PATH = Path(__file__).resolve().parents[1] / "learning" / "ml" / "learned_rules.json"


def R(name, premises, conclusion, stratum=0, source="symbolic") -> Rule:
    return Rule(tuple(premises), conclusion, name, stratum, source)


def symbolic_rules() -> list[Rule]:
    return [
        R("S1", [("HasSymptom", X, "ChestPain"), ("LowBloodPressure", X)], ("SymbolicHigh", X)),
        R("S2", [("LowOxygen", X), ("Tachycardia", X)], ("SymbolicHigh", X)),
        R("S3", [("SymbolicHigh", X), ("Elderly", X), ("LowOxygen", X)], ("SymbolicCritical", X)),
        R("S4", [("LowBloodPressure", X), ("LowOxygen", X), ("Tachypnea", X)], ("SymbolicCritical", X)),
        R("S5", [("AlteredConsciousness", X), ("LowBloodPressure", X)], ("SymbolicCritical", X)),
        R("S6", [("Fever", X)], ("SymbolicMedium", X)),
        R("S7", [("Tachycardia", X)], ("SymbolicMedium", X)),
        R("S8", [("HasSymptom", X, "ShortnessOfBreath")], ("SymbolicMedium", X)),
    ]


def neural_gate_rules(gate: float = NEURAL_GATE) -> list[Rule]:
    g = []
    for src in ("ML_Risk", "DL_Risk"):
        tag = src[:2]
        g += [
            R(f"G{tag}c", [(src, X, "Critical", P), ("GreaterEq", P, gate)], ("NeuralCritical", X), source="neural-gate"),
            R(f"G{tag}h", [(src, X, "High", P), ("GreaterEq", P, gate)], ("NeuralHigh", X), source="neural-gate"),
            R(f"G{tag}m", [(src, X, "Medium", P), ("GreaterEq", P, gate)], ("NeuralMedium", X), source="neural-gate"),
        ]
    # brief's example: an ML high-risk prediction + chest pain -> high risk (corroboration lowers the gate)
    g.append(R("GMLx", [("ML_Risk", X, "High", P), ("GreaterEq", P, CORROBORATED_GATE),
                        ("HasSymptom", X, "ChestPain")], ("NeuralHigh", X), source="neural-gate"))
    return g


def learned_rules(path: Path = LEARNED_RULES_PATH) -> list[Rule]:
    """Decision-tree rules (Member 4). Their conclusion HighRisk(x) is renamed LearnedHigh(x) to keep provenance."""
    if not path.exists():
        return []
    d = json.loads(path.read_text())
    out = []
    for r in d["rules"]:
        prem = [tuple(p) for p in r["premises"]]
        concl = ("Learned" + r["conclusion"][0].replace("Risk", ""), *r["conclusion"][1:])
        out.append(R(r["name"].replace("Learned_", "L"), prem, concl, source="learned"))
    return out


def fusion_rules() -> list[Rule]:
    return [
        R("F1", [("NeuralCritical", X)], ("CriticalRisk", X), source="fusion"),
        R("F2", [("SymbolicCritical", X)], ("CriticalRisk", X), source="fusion"),
        R("F3", [("NeuralHigh", X)], ("HighRisk", X), source="fusion"),
        R("F4", [("SymbolicHigh", X)], ("HighRisk", X), source="fusion"),
        R("F5", [("LearnedHigh", X)], ("HighRisk", X), source="fusion"),
        R("F6", [("NeuralMedium", X)], ("MediumRisk", X), source="fusion"),
        R("F7", [("SymbolicMedium", X)], ("MediumRisk", X), source="fusion"),
    ]


def requirement_rules() -> list[Rule]:
    req = "requirement"
    return [
        # stratum 0 — definite, provable by resolution (brief's chain)
        R("Q1", [("CriticalRisk", X)], ("RequiresICU", X), source=req),
        R("Q2", [("RequiresICU", X)], ("RequiresBed", X, "ICU"), source=req),
        R("Q3", [("HighRisk", X)], ("RequiresUrgentEvaluation", X), source=req),
        R("Q4", [("CriticalRisk", X)], ("RequiresUrgentEvaluation", X), source=req),
        R("Q5", [("HasSymptom", X, "ChestPain")], ("RequiresSpecialist", X, "Cardiology"), source=req),
        # stratum 1 — fused risk level, max severity wins (negation as failure)
        R("L4", [("CriticalRisk", X)], ("RiskLevel", X, "Critical"), 1, req),
        R("L3", [("HighRisk", X), ("not", ("CriticalRisk", X))], ("RiskLevel", X, "High"), 1, req),
        R("L2", [("MediumRisk", X), ("not", ("HighRisk", X)), ("not", ("CriticalRisk", X))],
          ("RiskLevel", X, "Medium"), 1, req),
        R("L1", [("Patient", X), ("not", ("MediumRisk", X)), ("not", ("HighRisk", X)),
                 ("not", ("CriticalRisk", X))], ("RiskLevel", X, "Low"), 1, req),
        R("D1", [("Patient", X), ("not", ("RequiresSpecialist", X, "Cardiology"))],
          ("RequiresSpecialist", X, "General"), 1, req),
        # stratum 2 — bed type and priority from the fused level
        R("B3", [("RiskLevel", X, "High")], ("RequiresBed", X, "Emergency"), 2, req),
        R("B2", [("RiskLevel", X, "Medium")], ("RequiresBed", X, "Emergency"), 2, req),
        R("B1", [("RiskLevel", X, "Low")], ("RequiresBed", X, "ExamRoom"), 2, req),
        R("P4", [("RiskLevel", X, "Critical")], ("Priority", X, 4), 2, req),
        R("P3", [("RiskLevel", X, "High")], ("Priority", X, 3), 2, req),
        R("P2", [("RiskLevel", X, "Medium")], ("Priority", X, 2), 2, req),
        R("P1", [("RiskLevel", X, "Low")], ("Priority", X, 1), 2, req),
    ]


def all_rules(use_learned: bool = True, gate: float = NEURAL_GATE) -> list[Rule]:
    rs = symbolic_rules() + neural_gate_rules(gate) + fusion_rules() + requirement_rules()
    return rs + (learned_rules() if use_learned else [])


def build_kb(facts, use_learned: bool = True, gate: float = NEURAL_GATE) -> KB:
    kb = KB()
    kb.add_rules(all_rules(use_learned, gate))
    kb.reset_from(facts)
    return kb
