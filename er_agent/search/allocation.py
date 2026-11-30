"""Block 4 — resource allocation as state-space search (UCS, A*, greedy best-first).

Formulation
-----------
* Patients are decided one at a time, in decreasing priority (then longest waiting first).
* State  = (i, used): i = index of the next patient to decide, used = frozenset of resource ids taken.
  Future cost depends only on (i, used), so this is a sufficient state for optimal search.
* Initial state = (0, ∅).
* Actions for patient i:  Assign(P, bed, doctor)  for each compatible free bundle,  or  Defer(P).
  A patient that already holds a bed/doctor (from an earlier plan) may keep it; a held doctor is fixed.
* Transition: the bundle's resources join ``used``.
* Goal test: i == n (every patient decided). "No resource assigned twice" is a hard constraint by
  construction; bed/specialty mismatches are soft constraints (penalised), so a solution always exists
  even when the environment degrades (e.g. ICU lost) — the agent never gets stuck.
* Step cost (see COSTS): deferral penalty scaled by priority and waiting time, bed downgrade/waste,
  specialty mismatch, and a small transfer cost for moving a patient who already holds a bed.

Heuristics (both admissible, h2 <= h1)
--------------------------------------
* h1(n) = Σ_{j ≥ i} min_{options of j given the CURRENT free pool} step_cost(j, option)
  Each remaining patient must pay at least its cheapest option; the pool can only shrink, so the
  real cost of j is >= this minimum -> h1 never overestimates. It is also consistent.
* h2(n) = same but ignoring doctors (bed or defer only) -> a relaxation of h1, weaker but cheaper.
"""
from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass

from er_agent.contracts import Allocation, PatientRequirement

W_DEFER = {4: 100.0, 3: 40.0, 2: 15.0, 1: 5.0}
WAIT_FACTOR = 0.05
BED_COST = {  # (required, given) -> cost
    ("ICU", "ICU"): 0, ("ICU", "Emergency"): 40, ("ICU", "ExamRoom"): 60,
    ("Emergency", "Emergency"): 0, ("Emergency", "ICU"): 25, ("Emergency", "ExamRoom"): 20,
    ("ExamRoom", "ExamRoom"): 0, ("ExamRoom", "Emergency"): 3, ("ExamRoom", "ICU"): 30,
}
DOWNGRADES = {("ICU", "Emergency"), ("ICU", "ExamRoom"), ("Emergency", "ExamRoom")}
MOVE_COST = 3.0
STABILITY_COST = 2.0   # changing a bed chosen in the previous allocation (minimal perturbation of plans)


def doctor_cost(required: str, given: str) -> float:
    if required == given:
        return 0.0
    if given == "General":
        return 6.0          # a specialist case handled by a generalist
    if required == "General":
        return 2.0          # a specialist used on a general case (opportunity cost)
    return 8.0


@dataclass
class Problem:
    reqs: list[PatientRequirement]
    beds: dict[str, str]                # free bed id -> type
    doctors: dict[str, str]             # free doctor id -> specialty
    held: dict[str, dict]               # pid -> {"bed": (id, type) | None, "doctor": (id, spec) | None}
    now: int = 0
    symmetry: bool = True
    previous: dict | None = None        # pid -> bed chosen by the previous allocation (plan stability)               # treat identical free resources as interchangeable

    def __post_init__(self):
        self.order = sorted(self.reqs, key=lambda r: (-r.priority, r.waiting_since, r.pid))

    def defer_cost(self, r: PatientRequirement) -> float:
        return W_DEFER.get(r.priority, 5.0) * (1 + WAIT_FACTOR * max(0, self.now - r.waiting_since))

    def options(self, i: int, used: frozenset, with_doctors: bool = True):
        """(cost, bed_id, doctor_id) options for patient order[i]; bed/doctor None = deferred."""
        r = self.order[i]
        h = self.held.get(r.pid, {})
        hb, hd = h.get("bed"), h.get("doctor")
        beds = [(b, t) for b, t in self.beds.items() if b not in used]
        if self.symmetry:  # keep one representative per bed type (identical resources)
            seen, rep = set(), []
            prev = (self.previous or {}).get(r.pid)
            for b, t in sorted(beds, key=lambda x: (x[0] != prev, x[0])):
                if t not in seen:
                    seen.add(t)
                    rep.append((b, t))
            beds = rep
        if hb:
            beds = [hb] + beds
        if hd:
            docs = [hd]
        else:
            docs = [(d, s) for d, s in self.doctors.items() if d not in used]
            if self.symmetry:
                seen, rep = set(), []
                for d, s in sorted(docs):
                    if s not in seen:
                        seen.add(s)
                        rep.append((d, s))
                docs = rep
        out = [(self.defer_cost(r), None, None)]
        for b, t in beds:
            bc = BED_COST[(r.bed_type, t)]
            if (r.bed_type, t) in DOWNGRADES:   # unmet need grows with waiting time, like deferral
                bc *= 1 + WAIT_FACTOR * max(0, self.now - r.waiting_since)
            bc += MOVE_COST if hb and b != hb[0] else 0.0
            prev = (self.previous or {}).get(r.pid)
            if prev and prev != b and prev in self.beds:
                bc += STABILITY_COST
            if not with_doctors:
                out.append((bc, b, None))
                continue
            for d, s in docs:
                out.append((bc + doctor_cost(r.specialty, s), b, d))
        return out

    def h1(self, i: int, used: frozenset) -> float:
        return sum(min(c for c, _, _ in self.options(j, used)) for j in range(i, len(self.order)))

    def h2(self, i: int, used: frozenset) -> float:
        return sum(min(c for c, _, _ in self.options(j, used, with_doctors=False))
                   for j in range(i, len(self.order)))


def solve(pb: Problem, algo: str = "astar", heuristic: str = "h1") -> Allocation:
    t0 = time.perf_counter()
    hfun = {"h1": pb.h1, "h2": pb.h2, "zero": lambda i, u: 0.0}[heuristic if algo != "ucs" else "zero"]
    n = len(pb.order)
    tie = itertools.count()
    start = (0, frozenset())
    g = {start: 0.0}
    parent: dict = {start: None}
    frontier = [(hfun(0, frozenset()), next(tie), start)]
    explored: set = set()
    expanded = generated = 0
    max_frontier = 1
    while frontier:
        f, _, s = heapq.heappop(frontier)
        if s in explored:
            continue
        i, used = s
        if i == n:  # goal test on expansion (needed for optimality of UCS/A*)
            break
        explored.add(s)
        expanded += 1
        for c, b, d in pb.options(i, used):
            ns = (i + 1, used | {x for x in (b, d) if x})
            ng = g[s] + c
            generated += 1
            if ns not in explored and ng < g.get(ns, float("inf")):
                g[ns] = ng
                parent[ns] = (s, pb.order[i].pid, b, d)
                prio = hfun(ns[0], ns[1]) if algo == "greedy" else ng + hfun(ns[0], ns[1])
                heapq.heappush(frontier, (prio, next(tie), ns))
        max_frontier = max(max_frontier, len(frontier))
    else:
        raise RuntimeError("search space exhausted without a goal (should not happen: Defer always exists)")
    # reconstruct
    assignments: dict = {}
    node = s
    while parent[node] is not None:
        prev, pid, b, d = parent[node]
        assignments[pid] = {"bed": b, "doctor": d}
        node = prev
    name = {"ucs": "UCS", "astar": f"A*({heuristic})", "greedy": f"Greedy({heuristic})"}[algo]
    return Allocation(
        assignments={r.pid: assignments[r.pid] for r in pb.order},
        cost=round(g[s], 3),
        stats={"algo": name, "expanded": expanded, "generated": generated, "max_frontier": max_frontier,
               "time_ms": round((time.perf_counter() - t0) * 1000, 3)},
    )


def search(reqs: list[PatientRequirement], resources: dict, algo: str = "astar", heuristic: str = "h1",
           now: int = 0, previous: dict | None = None) -> Allocation:
    """Contract 3 entry point. ``resources`` = {"beds": {id: type}, "doctors": {id: spec}, "held": {...}}."""
    if not reqs:
        return Allocation({}, 0.0, {"algo": algo, "expanded": 0, "generated": 0, "max_frontier": 0, "time_ms": 0})
    pb = Problem(reqs, dict(resources.get("beds", {})), dict(resources.get("doctors", {})),
                 dict(resources.get("held", {})), now, previous=previous)
    return solve(pb, algo, heuristic)


def explain_allocation(pb_reqs: list[PatientRequirement], alloc: Allocation) -> list[str]:
    lines = []
    for r in sorted(pb_reqs, key=lambda r: -r.priority):
        a = alloc.assignments.get(r.pid, {})
        what = "DEFERRED" if a.get("bed") is None else f"bed {a['bed']}, doctor {a['doctor']}"
        lines.append(f"{r.pid} (prio {r.priority}, needs {r.bed_type}/{r.specialty}) -> {what}")
    return lines
