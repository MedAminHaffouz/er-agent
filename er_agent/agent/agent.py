"""Block 6 — the integrated agent: perceive → learn → reason → search → plan → act → adapt.

No component decides alone:
  ML / DL give *evidence*  →  the KB interprets it (gated by confidence) together with explicit rules
  →  requirements (Contract 2)  →  Search picks a configuration  →  Planning orders the actions
  →  the executor checks every precondition against the *current* world before acting.

Replanning triggers: new patient, resource lost (if it invalidates the remaining plan), resource back,
risk change after new vitals, failed precondition, and plan completion with patients still waiting.
Every cycle is recorded in ``self.log`` (the decision log used by the CLI, the UI and the report).

Educational simulation only. No real medical diagnosis or treatment recommendation.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Callable

from er_agent.contracts import RISK_ORDER, Action, Allocation, PatientRequirement, is_applicable, validate
from er_agent.logic import KB, ask, build_kb, fmt
from er_agent.planning import format_plan, plan_by_priority
from er_agent.search import search
from er_agent.world import World


def _default_ml():
    from er_agent.learning.ml import predict_ml
    return predict_ml


def _default_dl():
    from er_agent.learning.dl import predict_dl
    return predict_dl


class Agent:
    def __init__(self, world: World, ml: Callable | None = None, dl: Callable | None = None,
                 gate: float = 0.7, use_learned: bool = True, algo: str = "astar", heuristic: str = "h1",
                 verbose_proofs: bool = True):
        self.world = world
        self.ml = ml or _default_ml()
        self.dl = dl or _default_dl()
        self.gate, self.use_learned = gate, use_learned
        self.algo, self.heuristic = algo, heuristic
        self.verbose_proofs = verbose_proofs
        self.plan: list[Action] = []
        self.kb: KB | None = None
        self.reqs: dict[str, PatientRequirement] = {}
        self.alloc: Allocation | None = None
        self.log: list[dict] = []
        self.cycles = 0
        self._last_cycle_state: frozenset | None = None

    # ------------------------------------------------------------------ perception + learning
    def evidence(self) -> tuple[set, dict]:
        facts, ev = set(), {}
        for pid, p in self.world.patients.items():
            ml = self.ml(p.to_dict())
            dl = self.dl(p.history)
            facts |= {("ML_Risk", pid, ml[0], round(ml[1], 2)), ("DL_Risk", pid, dl[0], round(dl[1], 2))}
            ev[pid] = {"ml": [ml[0], round(ml[1], 2)], "dl": [dl[0], round(dl[1], 2)]}
        return facts, ev

    # ------------------------------------------------------------------ reasoning
    def reason(self) -> tuple[KB, dict]:
        neural, ev = self.evidence()
        kb = build_kb(self.world.to_facts() | neural, self.use_learned, self.gate)
        kb.forward_chain()
        self.kb = kb
        return kb, ev

    def requirements(self, kb: KB) -> dict[str, PatientRequirement]:
        def one(pattern, var="?v", default=None):
            r = kb.query_all(pattern)
            return r[0][var] if r else default

        out = {}
        for pid, p in self.world.patients.items():
            out[pid] = PatientRequirement(
                pid=pid,
                priority=one(("Priority", pid, "?v"), default=1),
                bed_type=one(("RequiresBed", pid, "?v"), default="ExamRoom"),
                specialty=one(("RequiresSpecialist", pid, "?v"), default="General"),
                waiting_since=p.arrival_t,
            )
        return out

    def risk_level(self, kb: KB, pid: str) -> str:
        r = kb.query_all(("RiskLevel", pid, "?v"))
        return r[0]["?v"] if r else "Low"

    # ------------------------------------------------------------------ settled / active patients
    def _bed_of(self, pid: str) -> str | None:
        return next((f[2] for f in self.world.dyn if f[0] == "PatientIn" and f[1] == pid
                     and self.world.resources[f[2]].in_service), None)

    def _treated(self, pid: str) -> bool:
        return any(f[0] == "TreatedBy" and f[1] == pid for f in self.world.dyn)

    def _better_bed_free(self, req: PatientRequirement) -> bool:
        return any(b.attr == req.bed_type for b in self.world.beds(available_only=True))

    def active_patients(self, reqs: dict) -> tuple[list[str], list[str]]:
        """(patients to include in the allocation problem, settled patients that could be upgraded)."""
        active, upgrade = [], []
        for pid, r in reqs.items():
            bed = self._bed_of(pid)
            if bed and self._treated(pid):
                right_type = self.world.resources[bed].attr == r.bed_type
                if right_type or not self._better_bed_free(r):
                    continue                      # settled (possibly downgraded with nothing better free)
                upgrade.append(pid)               # an adequate bed is free now -> candidate for a move
            active.append(pid)
        return active, upgrade

    # ------------------------------------------------------------------ one deliberation cycle
    def cycle(self, reason: str) -> dict:
        self.cycles += 1
        kb, ev = self.reason()
        reqs = self.requirements(kb)
        active, upgrade = self.active_patients(reqs)
        self.reqs = reqs
        # Search input (Contract 2): only active patients; free resources + what each one already holds
        held = {}
        for pid in active:
            h = self.world.held_by(pid)
            hb = h["bed"] or self._bed_of(pid)
            held[pid] = {"bed": (hb, self.world.resources[hb].attr) if hb else None,
                         "doctor": (h["doctor"], self.world.resources[h["doctor"]].attr) if h["doctor"] else None}
        resources = {"beds": {b.id: b.attr for b in self.world.beds(True)},
                     "doctors": {d.id: d.attr for d in self.world.doctors(True)}, "held": held}
        act_reqs = [reqs[p] for p in active]
        previous = {p: a["bed"] for p, a in (self.alloc.assignments.items() if self.alloc else []) if a["bed"]}
        alloc = search(act_reqs, resources, self.algo, self.heuristic, now=self.world.t, previous=previous)
        compare = {s["algo"]: s for s in (search(act_reqs, resources, a, h, now=self.world.t, previous=previous).stats
                                           for a, h in (("ucs", "h1"), ("astar", "h1"), ("astar", "h2")))}
        # upgrade candidates: re-triage only those who actually move; the others stay settled
        retriage, kept = [], []
        for pid in upgrade:
            a = alloc.assignments.get(pid, {})
            if a.get("bed") and a["bed"] != self._bed_of(pid):
                self.world.retriage(pid)
                retriage.append(pid)
            else:
                alloc.assignments.pop(pid, None)
                kept.append(f"{pid} stays in {self._bed_of(pid)}")
        self.alloc = alloc
        # Planning (Contract 4): state = world facts + derived facts used in preconditions
        state = frozenset(self.world.to_facts() | kb.derived_facts())
        pr = plan_by_priority(state, alloc, {p: r.priority for p, r in reqs.items()})
        self.plan = list(pr.plan or [])
        self._last_cycle_state = frozenset(self.world.to_facts())

        risk = {pid: {"level": self.risk_level(kb, pid),
                      "sources": sorted(kb.sources(("RiskLevel", pid, self.risk_level(kb, pid)))
                                        | kb.sources((f"{self.risk_level(kb, pid)}Risk", pid)))}
                for pid in reqs}
        proofs = {}
        if self.verbose_proofs:
            for pid in reqs:
                if risk[pid]["level"] == "Critical":
                    proofs[pid] = str(ask(kb, ("RequiresICU", pid)))
        entry = {
            "kind": "cycle", "t": self.world.t, "cycle": self.cycles, "reason": reason,
            "retriaged": retriage, "kept": kept,
            "evidence": ev,
            "kb_new_facts": sorted(fmt(f) for f in kb.base if f[0] in ("ML_Risk", "DL_Risk")),
            "derived": [line for line in kb.log if any(k in line.split(" by ")[0] for k in
                                                       ("Risk(", "Requires", "Priority", "Neural", "Symbolic",
                                                        "Learned"))],
            "risk": risk,
            "explanations": {pid: kb.explain(("RiskLevel", pid, risk[pid]["level"])) for pid in reqs},
            "requirements": {p: asdict(r) for p, r in reqs.items()},
            "active": active,
            "allocation": {"assignments": alloc.assignments, "cost": alloc.cost, "stats": alloc.stats},
            "search_comparison": compare,
            "plan": [str(a) for a in self.plan],
            "plan_detail": format_plan(self.plan),
            "plan_stats": {"algo": pr.algo, "expanded": pr.expanded, "time_ms": pr.time_ms,
                           "found": pr.plan is not None},
            "proofs": proofs,
        }
        self.log.append(entry)
        return entry

    # ------------------------------------------------------------------ acting
    def current_state(self) -> frozenset:
        derived = self.kb.derived_facts() if self.kb else set()
        return frozenset(self.world.to_facts() | derived)

    def _log(self, kind: str, msg: str, **kw) -> None:
        self.log.append({"kind": kind, "t": self.world.t, "msg": msg, **kw})

    def handle_event(self, ev) -> str | None:
        """Applies an event; returns a replanning reason or None if the current plan stays valid."""
        old_req = self.reqs.get(ev.payload.get("pid", ""))
        msg = self.world.apply_event(ev)
        self._log("event", msg, event=ev.type)
        if ev.type == "patient_arrival":
            return f"new patient {ev.payload['patient']['id']}"
        if ev.type == "resource_available":
            return f"resource {ev.payload['id']} available"
        if ev.type == "resource_unavailable":
            ok, idx = validate(self.plan, self.current_state())
            if not ok:
                return f"plan invalidated: step {idx + 1} '{self.plan[idx]}' no longer applicable"
            self._log("check", f"remaining plan still valid after losing {ev.payload['id']}")
            return None
        if ev.type == "vitals_update":
            pid = ev.payload["pid"]
            kb, evd = self.reason()
            new = self.requirements(kb)[pid]
            if old_req is None or (new.priority, new.bed_type, new.specialty) != \
                    (old_req.priority, old_req.bed_type, old_req.specialty):
                before = f"prio {old_req.priority}/{old_req.bed_type}" if old_req else "?"
                return (f"risk change for {pid}: {before} -> prio {new.priority}/{new.bed_type} "
                        f"(ML {evd[pid]['ml']}, DL {evd[pid]['dl']})")
            self._log("check", f"{pid} re-assessed, requirements unchanged (DL {evd[pid]['dl']})")
            return None
        return None

    def step(self) -> bool:
        """Executes the next action if its preconditions hold. Returns False if nothing to do."""
        if not self.plan:
            return False
        a = self.plan[0]
        st = self.current_state()
        if not is_applicable(a, st):
            missing = [fmt(f) for f in a.pre - st] + [f"¬{fmt(f)}" for f in a.pre_neg & st]
            self.cycle(f"precondition failed for {a}: missing {missing}")
            return True
        self.world.apply_action(a, self.kb.derived_facts())
        self.plan.pop(0)
        self._log("execute", str(a))
        return True

    # ------------------------------------------------------------------ main loop (stepwise for the UI)
    def start(self) -> None:
        self._pending = list(self.world.events)
        self.cycle("initial perception")

    def inject(self, ev) -> None:
        """Event coming from the interface (applied now, at the current tick)."""
        ev.t = self.world.t
        r = self.handle_event(ev)
        if r:
            self.cycle(r)

    def tick(self) -> bool:
        """One time step: scenario events at t, then one action. Returns False when the agent is idle
        (no plan, nothing changed, no pending scenario events)."""
        self.world.t += 1
        now = [e for e in self._pending if e.t == self.world.t]
        self._pending = [e for e in self._pending if e.t > self.world.t]
        reasons = [r for ev in now if (r := self.handle_event(ev))]
        if reasons:
            self.cycle("; ".join(reasons))
        if self.plan:
            return self.step()
        # plan finished: anyone still waiting that could now be served?
        if self.world.to_facts() != self._last_cycle_state:
            self.cycle("plan complete — re-evaluating waiting patients")
            if self.plan:
                return self.step()
        return bool(self._pending)

    def run(self, max_t: int = 80) -> list[dict]:
        self.start()
        while self.world.t < max_t and self.tick():
            pass
        self._log("end", f"stopped at t={self.world.t}; " + self.status_line())
        return self.log

    def status_line(self) -> str:
        parts = []
        for pid in self.world.patients:
            bed = self._bed_of(pid)
            parts.append(f"{pid}:{bed or 'waiting'}{'(treated)' if self._treated(pid) else ''}")
        return " ".join(parts)


def render(log: list[dict], proofs: bool = True) -> str:
    out = []
    for e in log:
        if e["kind"] != "cycle":
            tag = {"event": "EVENT", "execute": "  do ", "check": "check", "end": "END  "}[e["kind"]]
            out.append(f"[t={e['t']:>2}] {tag} {e['msg']}")
            continue
        out.append("")
        out.append(f"=================== CYCLE {e['cycle']} (t={e['t']}) — {e['reason']}")
        if e["retriaged"]:
            out.append(f"  re-triaged (moving to a better bed): {e['retriaged']}")
        out.append("  evidence (ML snapshot / DL trajectory):")
        for pid, v in e["evidence"].items():
            out.append(f"    {pid}: ML {v['ml'][0]} {v['ml'][1]:.2f} | DL {v['dl'][0]} {v['dl'][1]:.2f}"
                       f"  -> fused {e['risk'][pid]['level']}  sources={e['risk'][pid]['sources']}")
        out.append("  requirements (from KB):")
        for pid, r in e["requirements"].items():
            mark = "" if pid in e["active"] else "  (settled)"
            out.append(f"    {pid}: prio {r['priority']}, bed {r['bed_type']}, {r['specialty']}{mark}")
        for k in e.get("kept", []):
            out.append(f"  {k} (no better option)")
        a = e["allocation"]
        out.append(f"  allocation  cost={a['cost']}  [{a['stats'].get('algo')}]")
        for pid, x in a["assignments"].items():
            out.append(f"    {pid} -> " + ("DEFERRED" if x["bed"] is None else f"{x['bed']} + {x['doctor']}"))
        cmp_ = "  ".join(f"{k}: {v['expanded']} exp" for k, v in e["search_comparison"].items())
        out.append(f"  search comparison: {cmp_}")
        ps = e["plan_stats"]
        out.append(f"  plan ({len(e['plan'])} steps, {ps['algo']}, {ps['expanded']} expanded): " +
                   (" → ".join(e["plan"]) if e["plan"] else "nothing to do"))
        if proofs:
            for pid, pr in e["proofs"].items():
                out.append(f"  resolution proof for RequiresICU({pid}):")
                out += ["    " + line for line in pr.splitlines()]
    return "\n".join(out)
