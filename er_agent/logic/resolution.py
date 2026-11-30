"""Resolution refutation (Block 2).

To prove a query Q from KB we add the negated goal ¬Q and derive the empty clause □.
For a Horn KB we use SLD resolution (linear input resolution with the negated goal as set of support),
which is refutation-complete for definite clauses. Each step resolves the selected goal literal with a
clause whose positive literal unifies with it; the most general unifier θ is applied to the resolvent.

Only the definite part of the KB is used (base facts + stratum-0 rules without negation): conclusions that
rely on negation-as-failure (defaults) are produced by forward chaining, not by refutation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from er_agent.contracts import Fact, Theta, is_var
from er_agent.logic.kb import BUILTINS, KB
from er_agent.logic.unify import fmt, fmt_theta, rename_vars, substitute, unify


def _variant(a, b) -> bool:
    """Same atom up to a renaming of variables."""
    if len(a) != len(b):
        return False
    m: dict = {}
    for x, y in zip(a, b):
        if is_var(x) and is_var(y):
            if m.setdefault(x, y) != y:
                return False
        elif x != y:
            return False
    return True


def clause_str(lits) -> str:
    return " ∨ ".join(fmt(lit) for lit in lits) if lits else "□"


@dataclass
class Proof:
    ok: bool
    answers: list[Theta] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    explored: int = 0

    def __str__(self) -> str:
        return "\n".join(self.trace) + f"\n=> {'PROVED' if self.ok else 'NOT PROVED'} ({self.explored} resolution attempts)"


def ask(kb: KB, query: Fact, max_depth: int = 40, all_answers: bool = False) -> Proof:
    """Refutation proof of ``query`` (may contain variables -> answer extraction)."""
    facts = list(kb.base)
    rules = [r for r in kb.rules if r.stratum == 0 and not any(p[0] == "not" for p in r.premises)]
    qvars = sorted({a for a in query[1:] if is_var(a)})
    proof = Proof(False)
    counter = {"n": 0}

    def solve(goals: list, theta: Theta, depth: int, steps: list[str], ancestors: tuple):
        if not goals:
            yield theta, steps
            return
        if depth > max_depth:
            return
        g, rest = substitute(goals[0], theta), goals[1:]
        if g[0] in BUILTINS:
            if all(not is_var(a) for a in g[1:]) and BUILTINS[g[0]](*g[1:]):
                yield from solve(rest, theta, depth + 1,
                                 steps + [_step(rest, theta, f"builtin {fmt(g)} = true", {})], ancestors)
            return
        if any(_variant(g, a) for a in ancestors):
            return  # loop check: goal is a variant of an ancestor goal
        for f in facts:
            if f[0] != g[0]:
                continue
            counter["n"] += 1
            th = unify(g, f, dict(theta))
            if th is not None:
                yield from solve(rest, th, depth + 1,
                                 steps + [_res_step(f"{fmt(f)}", "fact", rest, th, theta, g)], ancestors)
        for r in rules:
            if r.conclusion[0] != g[0]:
                continue
            m: dict = {}
            head = rename_vars(r.conclusion, m)
            body = [rename_vars(p, m) for p in r.premises]
            counter["n"] += 1
            th = unify(g, head, dict(theta))
            if th is not None:
                clause = clause_str([("not", b) for b in body] + [head])
                yield from solve(body + rest, th, depth + 1,
                                 steps + [_res_step(clause, r.name, body + rest, th, theta, g)],
                                 ancestors + (g,))

    def _res_step(clause, src, new_goals, th, old_th, g):
        delta = {k: v for k, v in th.items() if k not in old_th}
        resolvent = clause_str([("not", substitute(x, th)) for x in new_goals])
        return f"   resolve ¬{fmt(g)} with [{src}] {clause}\n      θ={fmt_theta(delta)}  ⇒  {resolvent}"

    def _step(new_goals, th, why, _):
        return f"   {why}  ⇒  {clause_str([('not', substitute(x, th)) for x in new_goals])}"

    header = [f"KB ∧ ¬{fmt(query)}  — refutation by SLD resolution",
              f"   negated goal: {clause_str([('not', query)])}"]
    for theta, steps in solve([query], {}, 0, [], ()):
        ans = {v: substitute(v, theta) for v in qvars}
        if not proof.ok:
            proof.trace = header + steps + [f"   empty clause □ derived" + (f" — answer {fmt_theta(ans)}" if ans else "")]
        proof.ok = True
        if ans not in proof.answers:
            proof.answers.append(ans)
        if not all_answers:
            break
    if not proof.ok:
        proof.trace = header + ["   no refutation found: the query does not follow from the definite KB"]
    proof.explored = counter["n"]
    return proof
