"""Unification (Block 2) — Robinson's algorithm with occurs check, on Contract-1 terms.

Terms: constants (str / int / float), variables (str starting with "?"), compound terms = tuples
(an atom ``("RequiresSpecialist", "?x", "Cardiology")`` is a compound term whose functor is the predicate).
"""
from __future__ import annotations

import itertools
from typing import Any

from er_agent.contracts import Theta, is_var

_counter = itertools.count(1)


def walk(t: Any, theta: Theta) -> Any:
    while is_var(t) and t in theta:
        t = theta[t]
    return t


def substitute(t: Any, theta: Theta) -> Any:
    t = walk(t, theta)
    if isinstance(t, tuple):
        return tuple(substitute(a, theta) for a in t)
    return t


def occurs(v: str, t: Any, theta: Theta) -> bool:
    t = walk(t, theta)
    if t == v:
        return True
    return isinstance(t, tuple) and any(occurs(v, a, theta) for a in t)


def unify(x: Any, y: Any, theta: Theta | None = None, trace: list[str] | None = None) -> Theta | None:
    """Most general unifier of x and y extending theta, or None. Optionally logs each step into ``trace``."""
    if theta is None:
        theta = {}
    x, y = walk(x, theta), walk(y, theta)
    if x == y and type(x) is type(y):
        return theta
    if is_var(x):
        return _bind(x, y, theta, trace)
    if is_var(y):
        return _bind(y, x, theta, trace)
    if isinstance(x, tuple) and isinstance(y, tuple):
        if len(x) != len(y):
            if trace is not None:
                trace.append(f"FAIL arity {len(x)} != {len(y)}")
            return None
        for a, b in zip(x, y):
            theta = unify(a, b, theta, trace)
            if theta is None:
                return None
        return theta
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and x == y:
        return theta
    if trace is not None:
        trace.append(f"FAIL clash {x!r} vs {y!r}")
    return None


def _bind(v: str, t: Any, theta: Theta, trace: list[str] | None) -> Theta | None:
    if occurs(v, t, theta):
        if trace is not None:
            trace.append(f"FAIL occurs check {v} in {t!r}")
        return None
    if trace is not None:
        trace.append(f"bind {v} / {t!r}")
    return {**theta, v: t}


def rename_vars(t: Any, mapping: dict[str, str] | None = None) -> Any:
    """Standardizing apart: fresh variable names for each use of a rule."""
    if mapping is None:
        mapping = {}
    if is_var(t):
        if t not in mapping:
            mapping[t] = f"{t}_{next(_counter)}"
        return mapping[t]
    if isinstance(t, tuple):
        return tuple(rename_vars(a, mapping) for a in t)
    return t


def fmt(t: Any) -> str:
    """Pretty print: ("HighRisk","P1") -> HighRisk(P1)."""
    if isinstance(t, tuple) and t and isinstance(t[0], str):
        if t[0] == "not":
            return "¬" + fmt(t[1])
        return f"{t[0]}({', '.join(fmt(a) for a in t[1:])})"
    if is_var(t):
        return t[1:]
    return str(t)


def fmt_theta(theta: Theta) -> str:
    return "{" + ", ".join(f"{fmt(k)}/{fmt(v)}" for k, v in theta.items()) + "}"
