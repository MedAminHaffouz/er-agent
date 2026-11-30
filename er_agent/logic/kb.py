"""Knowledge Base + deduction by forward chaining (Block 2).

* Rules are definite (Horn) clauses ``p1 ∧ ... ∧ pn → c``. Premises may also be
  - builtins (``GreaterEq``, ``Less``, ...), evaluated once their arguments are ground;
  - ``("not", atom)`` = negation as failure, allowed only in strata > 0 (stratified negation,
    closed-world assumption on the lower strata).
* Every derived fact keeps its provenance (rule, ground premises, substitution) so ``explain`` can
  print the proof tree — the "inference trace" required by the brief.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator

from er_agent.contracts import Fact, Theta, is_var
from er_agent.logic.unify import fmt, fmt_theta, rename_vars, substitute, unify

BUILTINS = {
    "GreaterEq": lambda a, b: a >= b,
    "Greater": lambda a, b: a > b,
    "LessEq": lambda a, b: a <= b,
    "Less": lambda a, b: a < b,
    "Neq": lambda a, b: a != b,
}


@dataclass(frozen=True)
class Rule:
    premises: tuple
    conclusion: Fact
    name: str
    stratum: int = 0
    source: str = "symbolic"     # symbolic | neural-gate | fusion | learned | requirement

    def __str__(self) -> str:
        return f"{self.name}: {' ∧ '.join(fmt(p) for p in self.premises)} → {fmt(self.conclusion)}"

    def to_clause(self) -> tuple:
        """Clausal form (disjunction of literals): ¬p1 ∨ ... ∨ ¬pn ∨ c."""
        return tuple(("not", p) for p in self.premises) + (self.conclusion,)


@dataclass
class Derivation:
    rule: str
    premises: tuple
    theta: Theta
    step: int


@dataclass
class KB:
    facts: set = field(default_factory=set)
    rules: list[Rule] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)     # fact -> Derivation (None for base facts)
    base: set = field(default_factory=set)
    log: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- building
    def add_fact(self, f: Fact) -> None:
        self.facts.add(f)
        self.base.add(f)

    def add_rule(self, r: Rule) -> None:
        self.rules.append(r)

    def add_rules(self, rs) -> None:
        for r in rs:
            self.add_rule(r)

    def reset_from(self, facts) -> "KB":
        self.facts, self.base, self.provenance, self.log = set(facts), set(facts), {}, []
        self._support = None
        return self

    def derived_facts(self) -> set:
        return self.facts - self.base

    # ---------------------------------------------------------------- matching
    def _index(self) -> dict[str, list]:
        idx = defaultdict(list)
        for f in self.facts:
            idx[f[0]].append(f)
        return idx

    def _match(self, premises, theta: Theta, idx) -> Iterator[tuple[Theta, list]]:
        """All substitutions satisfying the premise list (left-to-right join), with the ground facts used."""
        if not premises:
            yield theta, []
            return
        p, rest = premises[0], premises[1:]
        if p[0] == "not":
            g = substitute(p[1], theta)
            if any(is_var(a) for a in g[1:]):
                # negated atom with free vars: true iff no fact unifies
                hit = any(unify(g, f, {}) is not None for f in idx.get(g[0], []))
            else:
                hit = g in self.facts
            if not hit:
                for th2, used in self._match(rest, theta, idx):
                    yield th2, [("not", g)] + used
            return
        if p[0] in BUILTINS:
            args = [substitute(a, theta) for a in p[1:]]
            if any(is_var(a) for a in args):
                raise ValueError(f"builtin {fmt(p)} needs ground args (reorder premises)")
            if BUILTINS[p[0]](*args):
                for th2, used in self._match(rest, theta, idx):
                    yield th2, [tuple([p[0], *args])] + used
            return
        for f in idx.get(p[0], []):
            th1 = unify(p, f, dict(theta))
            if th1 is not None:
                for th2, used in self._match(rest, th1, idx):
                    yield th2, [f] + used

    # ---------------------------------------------------------------- deduction
    def forward_chain(self, max_iter: int = 100) -> list[str]:
        """Stratified forward chaining to fixpoint. Returns a human-readable inference trace."""
        step = 0
        for s in sorted({r.stratum for r in self.rules}):
            rules = [r for r in self.rules if r.stratum == s]
            for _ in range(max_iter):
                idx = self._index()
                new: dict = {}
                for r in rules:
                    for theta, used in self._match(r.premises, {}, idx):
                        c = substitute(r.conclusion, theta)
                        if c not in self.facts and c not in new:
                            new[c] = Derivation(r.name, tuple(used), {k: v for k, v in theta.items()
                                                                        if not k.count("_")}, 0)
                if not new:
                    break
                for c, d in new.items():
                    step += 1
                    d.step = step
                    self.facts.add(c)
                    self.provenance[c] = d
                    self.log.append(f"[{step:>3}] {fmt(c):<38} by {d.rule:<6} θ={fmt_theta(d.theta)}  "
                                    f"from {', '.join(fmt(u) for u in d.premises)}")
        return self.log

    # ---------------------------------------------------------------- queries
    def query_all(self, pattern: Fact) -> list[Theta]:
        return [th for f in self._index().get(pattern[0], []) if (th := unify(pattern, f, {})) is not None]

    def explain(self, f: Fact, depth: int = 0, seen: set | None = None) -> str:
        """Proof tree of a derived fact."""
        seen = seen or set()
        pad = "  " * depth
        if f[0] == "not":
            return f"{pad}{fmt(f)}   [negation as failure]\n"
        if f[0] in BUILTINS:
            return f"{pad}{fmt(f)}   [builtin: true]\n"
        if f not in self.provenance:
            return f"{pad}{fmt(f)}   [fact]\n"
        if f in seen:
            return f"{pad}{fmt(f)}   [...]\n"
        d = self.provenance[f]
        out = f"{pad}{fmt(f)}   [{d.rule}, θ={fmt_theta(d.theta)}]\n"
        for p in d.premises:
            out += self.explain(p, depth + 1, seen | {f})
        return out

    def all_support(self) -> dict:
        """Every rule instance supporting each derived fact (not only the first one found)."""
        if getattr(self, "_support", None) is None:
            idx, sup = self._index(), defaultdict(list)
            for r in self.rules:
                for theta, used in self._match(r.premises, {}, idx):
                    c = substitute(r.conclusion, theta)
                    if c in self.provenance:
                        sup[c].append((r, tuple(used)))
            self._support = sup
        return self._support

    def sources(self, f: Fact) -> set[str]:
        """Which kinds of evidence a conclusion rests on, over ALL its derivations: neural / symbolic / learned."""
        sup = self.all_support()
        out: set[str] = set()
        seen: set = set()

        def rec(x: Any) -> None:
            if x in seen or x not in sup:
                return
            seen.add(x)
            for r, used in sup[x]:
                if r.source in ("symbolic", "learned", "neural-gate"):
                    out.add("neural" if r.source == "neural-gate" else r.source)
                for p in used:
                    rec(p)

        rec(f)
        return out
