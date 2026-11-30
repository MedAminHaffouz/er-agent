"""Block 1 — environment model and knowledge representation.

The World holds the entities of the emergency department (patients, doctors, nurses, beds) and a set of
*dynamic* facts produced by executed actions (assignments, reservations, evaluations, monitoring).
``to_facts()`` turns the whole state into Contract-1 facts for the reasoning, search and planning layers.

Availability is never stored as a free-floating fact: ``Available(X)`` is emitted iff the resource is
in service (environment) and not busy (agent's own actions). This keeps environment changes
(``resource_unavailable``) and agent actions (``delete Available(D)``) consistent.

Educational simulation only. No real medical diagnosis or treatment recommendation.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from er_agent.contracts import Action, Event, Fact
from er_agent.world import thresholds as th

VITAL_PRED = {"hr": "HeartRate", "sbp": "SystolicBP", "spo2": "OxygenSaturation",
              "temp": "Temperature", "rr": "RespiratoryRate"}
CONFUSION_SYMPTOMS = {"Confusion", "AlteredConsciousness", "Unconscious"}


# ------------------------------------------------------------------------------------------ entities
@dataclass
class Patient:
    id: str
    age: int
    vitals: dict[str, float]
    symptoms: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    arrival_t: int = 0

    @staticmethod
    def from_dict(d: dict, t: int = 0) -> "Patient":
        if "id" not in d or "age" not in d or "vitals" not in d:
            raise ValueError(f"patient needs id, age, vitals: {d}")
        hist = list(d.get("history") or [])
        if not hist:
            hist = [{"t": t, **d["vitals"]}]
        return Patient(d["id"], int(d["age"]), dict(d["vitals"]), list(d.get("symptoms", [])), hist, t)

    def to_dict(self) -> dict:
        return {"id": self.id, "age": self.age, "vitals": dict(self.vitals),
                "symptoms": list(self.symptoms), "history": [dict(h) for h in self.history]}

    def discretized(self) -> list[Fact]:
        v, p, out = self.vitals, self.id, []
        if v.get("spo2", 100) < th.SPO2_LOW:
            out.append(("LowOxygen", p))
        if v.get("hr", 0) > th.HR_TACHY:
            out.append(("Tachycardia", p))
        if v.get("sbp", 120) < th.SBP_LOW:
            out.append(("LowBloodPressure", p))
        if v.get("temp", 37) >= th.TEMP_FEVER:
            out.append(("Fever", p))
        if v.get("rr", 16) >= th.RR_HIGH:
            out.append(("Tachypnea", p))
        if self.age >= th.AGE_ELDERLY:
            out.append(("Elderly", p))
        if CONFUSION_SYMPTOMS & set(self.symptoms):
            out.append(("AlteredConsciousness", p))
        return out


@dataclass
class Resource:
    id: str
    kind: str                    # "Doctor" | "Nurse" | "Bed"
    attr: str = ""               # specialty for doctors, type for beds
    in_service: bool = True      # environment (equipment failure, staff leaves)
    busy: bool = False           # agent's own assignments


# ------------------------------------------------------------------------------------------ world
class World:
    def __init__(self) -> None:
        self.t = 0
        self.patients: dict[str, Patient] = {}
        self.resources: dict[str, Resource] = {}
        self.dyn: set[Fact] = set()          # facts created by actions / arrivals
        self.events: list[Event] = []        # pending scenario events (sorted by t)
        self.name = ""

    # ---------------------------------------------------------------- construction
    @staticmethod
    def from_dict(d: dict) -> "World":
        w = World()
        w.name = d.get("name", "")
        for p in d.get("patients", []):
            w.add_patient(p)
        for r in d.get("doctors", []):
            w._add_res(Resource(r["id"], "Doctor", r.get("specialty", "General"), r.get("available", True)))
        for r in d.get("nurses", []):
            w._add_res(Resource(r["id"], "Nurse", "", r.get("available", True)))
        for r in d.get("beds", []):
            w._add_res(Resource(r["id"], "Bed", r["type"], r.get("available", True)))
        w.events = sorted((Event.from_dict(e) for e in d.get("events", [])), key=lambda e: e.t)
        return w

    @staticmethod
    def load_scenario(path: str | Path) -> dict:
        """Reads a scenario JSON, resolving ``"extends"`` (base scenario + this file's events)."""
        path = Path(path)
        d = json.loads(path.read_text())
        if "extends" in d:
            base = World.load_scenario(path.parent / d["extends"])
            merged = {**base, **{k: v for k, v in d.items() if k != "extends"}}
            merged["events"] = base.get("events", []) + d.get("events", [])
            return merged
        return d

    @staticmethod
    def from_json(path: str | Path) -> "World":
        return World.from_dict(World.load_scenario(path))

    def _add_res(self, r: Resource) -> None:
        if r.id in self.resources or r.id in self.patients:
            raise ValueError(f"duplicate id {r.id}")
        self.resources[r.id] = r

    def add_patient(self, d: dict) -> Patient:
        p = Patient.from_dict(d, self.t)
        if p.id in self.patients or p.id in self.resources:
            raise ValueError(f"duplicate id {p.id}")
        self.patients[p.id] = p
        self.dyn.add(("PatientWaiting", p.id))
        return p

    # ---------------------------------------------------------------- queries
    def beds(self, available_only: bool = False) -> list[Resource]:
        return [r for r in self.resources.values() if r.kind == "Bed" and (not available_only or self.is_free(r.id))]

    def doctors(self, available_only: bool = False) -> list[Resource]:
        return [r for r in self.resources.values() if r.kind == "Doctor" and (not available_only or self.is_free(r.id))]

    def is_free(self, rid: str) -> bool:
        r = self.resources[rid]
        return r.in_service and not r.busy

    def held_by(self, pid: str) -> dict[str, str | None]:
        """Resources currently attached to a patient by previous actions."""
        bed = next((f[1] for f in self.dyn if f[0] == "Reserved" and f[2] == pid
                    and self.resources[f[1]].in_service), None)
        doc = next((f[2] for f in self.dyn if f[0] == "DoctorAssigned" and f[1] == pid), None)
        return {"bed": bed, "doctor": doc}

    def has(self, fact: Fact) -> bool:
        return fact in self.dyn

    # ---------------------------------------------------------------- knowledge representation
    def static_facts(self) -> set[Fact]:
        facts: set[Fact] = set()
        for p in self.patients.values():
            facts.add(("Patient", p.id))
            facts.add(("Age", p.id, p.age))
            for k, pred in VITAL_PRED.items():
                if k in p.vitals:
                    facts.add((pred, p.id, p.vitals[k]))
            for s in p.symptoms:
                facts.add(("HasSymptom", p.id, s))
            facts.update(p.discretized())
        for r in self.resources.values():
            facts.add((r.kind, r.id))
            if r.kind == "Doctor":
                facts.add(("Specialty", r.id, r.attr))
            elif r.kind == "Bed":
                facts.add(("Type", r.id, r.attr))
            if r.in_service:
                facts.add(("InService", r.id))
            if r.in_service and not r.busy:
                facts.add(("Available", r.id))
        return facts

    def to_facts(self) -> set[Fact]:
        return self.static_facts() | self.dyn

    # ---------------------------------------------------------------- environment dynamics (Contract 5)
    def apply_event(self, ev: Event) -> str:
        """Applies an environment change. Returns a one-line description for the decision log."""
        pl = ev.payload
        if ev.type == "patient_arrival":
            p = self.add_patient(pl["patient"])
            return f"t={ev.t}: patient {p.id} arrived"
        if ev.type == "resource_unavailable":
            rid = pl["id"]
            self.resources[rid].in_service = False
            # reservations / occupancy on a lost resource are void
            lost = {f for f in self.dyn if (f[0] == "Reserved" and f[1] == rid)
                    or (f[0] == "PatientIn" and f[2] == rid)}
            self.dyn -= lost
            self.dyn -= {("InBed", f[1]) for f in lost if f[0] == "PatientIn"}
            return f"t={ev.t}: resource {rid} became unavailable" + (f" (voided {sorted(lost)})" if lost else "")
        if ev.type == "resource_available":
            rid = pl["id"]
            self.resources[rid].in_service = True
            return f"t={ev.t}: resource {rid} available again"
        if ev.type == "vitals_update":
            p = self.patients[pl["pid"]]
            p.vitals = {**p.vitals, **pl["vitals"]}
            p.history.append({"t": ev.t, **p.vitals})
            return f"t={ev.t}: new vitals for {p.id}: {pl['vitals']}"
        raise ValueError(f"unknown event type {ev.type}")

    def retriage(self, pid: str) -> None:
        """A patient whose requirements changed must be evaluated again (new care episode)."""
        self.dyn -= {f for f in self.dyn if f[0] in ("Evaluated", "ReEvaluated", "TreatedBy") and f[1] == pid}
        self.dyn.add(("PatientWaiting", pid))

    # ---------------------------------------------------------------- agent actions (Contract 4)
    def apply_action(self, a: Action, derived: set[Fact] | frozenset = frozenset()) -> None:
        """``derived`` = facts concluded by the reasoning layer (e.g. CriticalRisk) that preconditions may use."""
        state = self.to_facts() | set(derived)
        if not (a.pre <= state and not (a.pre_neg & state)):
            raise RuntimeError(f"precondition violated for {a}")
        for f in a.delete:
            if f[0] == "Available":
                self.resources[f[1]].busy = True
            else:
                self.dyn.discard(f)
        for f in a.add:
            if f[0] == "Available":
                self.resources[f[1]].busy = False
            else:
                self.dyn.add(f)

    # ---------------------------------------------------------------- snapshots
    def snapshot(self) -> dict[str, Any]:
        return {"t": self.t, "facts": sorted(map(str, self.to_facts()))}

    def copy(self) -> "World":
        return copy.deepcopy(self)

    @staticmethod
    def diff(old: set[Fact], new: set[Fact]) -> dict[str, list]:
        return {"added": sorted(map(str, new - old)), "removed": sorted(map(str, old - new))}
