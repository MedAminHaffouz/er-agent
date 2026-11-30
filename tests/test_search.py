import itertools
import random

from er_agent.contracts import PatientRequirement as R
from er_agent.search import Problem, search, solve

BASE = [R("P1", 4, "ICU", "Cardiology"), R("P2", 2, "Emergency", "General"), R("P3", 1, "ExamRoom", "General")]
RES = {"beds": {"EB1": "Emergency", "EB2": "Emergency", "ICU1": "ICU"},
       "doctors": {"D1": "Cardiology", "D2": "General"}, "held": {}}


def test_base_allocation_and_optimality():
    ucs, ast = search(BASE, RES, "ucs"), search(BASE, RES, "astar")
    assert ast.assignments["P1"] == {"bed": "ICU1", "doctor": "D1"}
    assert ucs.cost == ast.cost


def test_no_double_assignment():
    a = search(BASE + [R("P4", 4, "ICU", "General")], RES, "astar")
    used = [x for v in a.assignments.values() for x in v.values() if x]
    assert len(used) == len(set(used))


def test_icu_lost_downgrades_critical():
    res = {**RES, "beds": {"EB1": "Emergency", "EB2": "Emergency"}}
    a = search(BASE, res, "astar")
    assert a.assignments["P1"]["bed"] in ("EB1", "EB2")


def _brute(pb: Problem) -> float:
    best = float("inf")

    def rec(i, used, cost):
        nonlocal best
        if i == len(pb.order):
            best = min(best, cost)
            return
        for c, b, d in pb.options(i, frozenset(used)):
            rec(i + 1, used | {x for x in (b, d) if x}, cost + c)

    rec(0, set(), 0.0)
    return best


def test_astar_optimal_and_heuristics_admissible_bruteforce():
    rng = random.Random(0)
    for _ in range(25):
        n = rng.randint(2, 5)
        reqs = [R(f"P{i}", p, {4: "ICU", 3: "Emergency", 2: "Emergency", 1: "ExamRoom"}[p],
                  rng.choice(["Cardiology", "General"]), rng.randint(0, 3))
                for i, p in enumerate(rng.choices([1, 2, 3, 4], k=n))]
        beds = {f"B{j}": rng.choice(["ICU", "Emergency", "ExamRoom"]) for j in range(rng.randint(1, 3))}
        docs = {f"D{j}": rng.choice(["Cardiology", "General"]) for j in range(rng.randint(1, 3))}
        pb = Problem(reqs, beds, docs, {}, now=4)
        opt = _brute(pb)
        assert abs(solve(pb, "astar", "h1").cost - opt) < 1e-9
        assert abs(solve(pb, "ucs").cost - opt) < 1e-9
        assert pb.h1(0, frozenset()) <= opt + 1e-9 and pb.h2(0, frozenset()) <= pb.h1(0, frozenset()) + 1e-9
