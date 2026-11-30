"""Block 5 — STRIPS planning.

Search (Block 4) chooses the target *configuration* (who gets which bed and doctor).
Planning chooses the ordered *sequence of actions* that reaches it, respecting preconditions and effects.

Action schemas have variables (P = patient, D = doctor, B = bed) and are grounded over the objects that are
relevant to the goal (relevance pruning). The planner is a forward state-space A* search over sets of
facts with h(s) = number of unsatisfied goal literals (not admissible in general — one action can
satisfy several goals — so it is used as a fast, satisficing heuristic; BFS gives the shortest plan).
"""
from __future__ import annotations

import heapq
import itertools
import time
from collections import deque
from dataclasses import dataclass

from er_agent.contracts import Action, Allocation, Fact, apply, is_applicable


@dataclass(frozen=True)
class Schema:
    name: str
    params: tuple                 # e.g. ("P", "D")
    pre: tuple
    pre_neg: tuple
    add: tuple
    delete: tuple
    doc: str = ""

    def ground(self, binding: dict) -> Action:
        def g(atoms):
            return frozenset(tuple(binding.get(a, a) for a in atom) for atom in atoms)
        return Action(self.name, tuple(binding[p] for p in self.params),
                      g(self.pre), g(self.pre_neg), g(self.add), g(self.delete))


SCHEMAS: list[Schema] = [
    Schema("AssignDoctor", ("P", "D"),
           pre=(("PatientWaiting", "P"), ("Available", "D"), ("Doctor", "D")),
           pre_neg=(("DoctorAssigned", "P", "D"),),
           add=(("DoctorAssigned", "P", "D"),), delete=(("Available", "D"),),
           doc="doctor D takes charge of waiting patient P"),
    Schema("PerformUrgentEvaluation", ("P", "D"),
           pre=(("DoctorAssigned", "P", "D"), ("RequiresUrgentEvaluation", "P"), ("PatientWaiting", "P")),
           pre_neg=(),
           add=(("Evaluated", "P"),), delete=(("PatientWaiting", "P"),)),
    Schema("PerformEvaluation", ("P", "D"),
           pre=(("DoctorAssigned", "P", "D"), ("PatientWaiting", "P")),
           pre_neg=(("RequiresUrgentEvaluation", "P"),),
           add=(("Evaluated", "P"),), delete=(("PatientWaiting", "P"),)),
    Schema("ReserveICUBed", ("P", "B"),
           pre=(("CriticalRisk", "P"), ("Available", "B"), ("Type", "B", "ICU"), ("InService", "B")),
           pre_neg=(),
           add=(("Reserved", "B", "P"),), delete=(("Available", "B"),)),
    Schema("ReserveBed", ("P", "B"),
           pre=(("Available", "B"), ("Bed", "B"), ("InService", "B")),
           pre_neg=(("Type", "B", "ICU"),),
           add=(("Reserved", "B", "P"),), delete=(("Available", "B"),)),
    Schema("TransferPatient", ("P", "B"),
           pre=(("Reserved", "B", "P"), ("Evaluated", "P"), ("InService", "B")),
           pre_neg=(("InBed", "P"),),
           add=(("PatientIn", "P", "B"), ("InBed", "P")), delete=(),
           doc="first installation of a patient who is not in any bed yet"),
    Schema("MovePatient", ("P", "B", "B2"),
           pre=(("PatientIn", "P", "B"), ("Reserved", "B2", "P"), ("Evaluated", "P"), ("InService", "B2")),
           pre_neg=(),
           add=(("PatientIn", "P", "B2"), ("Available", "B")),
           delete=(("PatientIn", "P", "B"), ("Reserved", "B", "P"), ("Monitoring", "P")),
           doc="move from bed B to bed B2 (B != B2): frees B, monitoring must restart in B2"),
    Schema("StartMonitoring", ("P", "B"),
           pre=(("PatientIn", "P", "B"),),
           pre_neg=(("Monitoring", "P"),),
           add=(("Monitoring", "P"),), delete=()),
    Schema("ReEvaluate", ("P", "D"),
           pre=(("Monitoring", "P"), ("DoctorAssigned", "P", "D")),
           pre_neg=(("ReEvaluated", "P"),),
           add=(("ReEvaluated", "P"),), delete=()),
    Schema("ReleaseDoctor", ("P", "D"),
           pre=(("DoctorAssigned", "P", "D"), ("ReEvaluated", "P")),
           pre_neg=(),
           add=(("Available", "D"), ("TreatedBy", "P", "D")), delete=(("DoctorAssigned", "P", "D"),)),
]


def goals_from_allocation(alloc: Allocation, state: frozenset) -> tuple[frozenset, frozenset]:
    """(positive goals, negative goals). Assigned patient: in the chosen bed, monitored, re-evaluated and
    treated by the chosen doctor. Beds a patient holds but was not allocated must be released."""
    pos, neg = set(), set()
    for pid, a in alloc.assignments.items():
        b, d = a.get("bed"), a.get("doctor")
        if b is None:
            continue
        pos |= {("PatientIn", pid, b), ("Monitoring", pid), ("TreatedBy", pid, d)}
        for f in state:
            if f[0] == "Reserved" and f[2] == pid and f[1] != b:
                neg.add(f)
    return frozenset(pos), frozenset(neg)


def ground_actions(state: frozenset, patients: set, doctors: set, beds: set) -> list[Action]:
    acts = []
    dom = {"P": sorted(patients), "D": sorted(doctors), "B": sorted(beds), "B2": sorted(beds)}
    for s in SCHEMAS:
        for combo in itertools.product(*(dom[p] for p in s.params)):
            b = dict(zip(s.params, combo))
            if "B2" in b and b["B"] == b["B2"]:
                continue
            acts.append(s.ground(b))
    # static pruning: drop actions whose static preconditions (types, risk, requirements) can never hold
    static_preds = {"Doctor", "Bed", "Type", "CriticalRisk", "RequiresUrgentEvaluation", "InService"}
    return [a for a in acts if all(f in state for f in a.pre if f[0] in static_preds)
            and not any(f in state for f in a.pre_neg if f[0] in static_preds)]


@dataclass
class PlanResult:
    plan: list[Action] | None
    expanded: int
    time_ms: float
    algo: str


def _satisfied(s: frozenset, pos: frozenset, neg: frozenset) -> bool:
    return pos <= s and not (neg & s)


def _h(s: frozenset, pos: frozenset, neg: frozenset) -> int:
    return len(pos - s) + len(neg & s)


def plan(state: frozenset, pos: frozenset, neg: frozenset = frozenset(), objects: dict | None = None,
         algo: str = "astar", max_expanded: int = 200_000) -> PlanResult:
    """Forward state-space planning. ``objects`` = {"patients", "doctors", "beds"} to ground over
    (defaults: objects mentioned in the goals)."""
    t0 = time.perf_counter()
    state = frozenset(state)
    if objects is None:
        objects = {"patients": {g[1] for g in pos | neg if g[0] != "Reserved"} | {g[2] for g in neg if g[0] == "Reserved"},
                   "doctors": {g[2] for g in pos if g[0] == "TreatedBy"},
                   "beds": {g[2] for g in pos if g[0] == "PatientIn"} | {g[1] for g in neg if g[0] == "Reserved"}}
    acts = ground_actions(state, objects["patients"], objects["doctors"], objects["beds"])
    if _satisfied(state, pos, neg):
        return PlanResult([], 0, 0.0, algo)
    tie = itertools.count()
    parent = {state: None}
    expanded = 0
    if algo == "bfs":
        frontier: deque | list = deque([state])
        pop = frontier.popleft
        push = frontier.append
    else:
        frontier = [(_h(state, pos, neg), 0, next(tie), state)]
        gcost = {state: 0}
    while frontier and expanded < max_expanded:
        if algo == "bfs":
            s = pop()
        else:
            _, gs, _, s = heapq.heappop(frontier)
            if gs > gcost.get(s, 1 << 30):
                continue
        expanded += 1
        for a in acts:
            if not is_applicable(a, s):
                continue
            ns = apply(a, s)
            if algo == "bfs":
                if ns in parent:
                    continue
                parent[ns] = (s, a)
                if _satisfied(ns, pos, neg):
                    return PlanResult(_extract(parent, ns), expanded, _ms(t0), "BFS")
                push(ns)
            else:
                ng = gcost[s] + 1
                if ng < gcost.get(ns, 1 << 30):
                    gcost[ns] = ng
                    parent[ns] = (s, a)
                    if _satisfied(ns, pos, neg):
                        return PlanResult(_extract(parent, ns), expanded, _ms(t0), "A*")
                    heapq.heappush(frontier, (ng + _h(ns, pos, neg), ng, next(tie), ns))
    return PlanResult(None, expanded, _ms(t0), algo)


def plan_by_priority(state: frozenset, alloc: Allocation, priority: dict[str, int],
                     algo: str = "astar") -> PlanResult:
    """Goal serialization: plan each patient's goals in decreasing priority, chaining the resulting states.
    The critical patient's actions come first (important if the environment changes mid-plan), and each
    sub-problem is tiny. Falls back to one joint plan if a serialized sub-goal is unreachable."""
    t0 = time.perf_counter()
    s, full, expanded = frozenset(state), [], 0
    order = sorted(alloc.assignments, key=lambda p: (-priority.get(p, 0), p))
    for pid in order:
        sub = Allocation({pid: alloc.assignments[pid]}, 0.0)
        pos, neg = goals_from_allocation(sub, s)
        if not pos and not neg:
            continue
        r = plan(s, pos, neg, algo=algo)
        expanded += r.expanded
        if r.plan is None:
            pos, neg = goals_from_allocation(alloc, state)
            joint = plan(state, pos, neg, algo=algo)
            joint.algo += " (joint fallback)"
            return joint
        for a in r.plan:
            s = apply(a, s)
        full += r.plan
    return PlanResult(full, expanded, _ms(t0), f"{'A*' if algo == 'astar' else 'BFS'} serialized by priority")


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _extract(parent: dict, s: frozenset) -> list[Action]:
    out = []
    while parent[s] is not None:
        s, a = parent[s]
        out.append(a)
    return out[::-1]


def format_plan(p: list[Action]) -> list[str]:
    lines = []
    for i, a in enumerate(p, 1):
        pre = ", ".join(_f(f) for f in sorted(a.pre)) + "".join(f", ¬{_f(f)}" for f in sorted(a.pre_neg))
        eff = ", ".join(_f(f) for f in sorted(a.add)) + "".join(f", ¬{_f(f)}" for f in sorted(a.delete))
        lines.append(f"{i:>2}. {a}\n      pre: {pre}\n      eff: {eff}")
    return lines


def _f(f: Fact) -> str:
    return f"{f[0]}({', '.join(map(str, f[1:]))})"
