"""Block 4 experiments — UCS vs A*(h1) vs A*(h2) vs Greedy on random allocation instances.

    python experiments/search_bench.py          # -> experiments/search/results.{json,md}, report/figures/search_*.png
"""
from __future__ import annotations

import json
import random
import statistics as st
from pathlib import Path

from er_agent.contracts import PatientRequirement
from er_agent.search.allocation import Problem, solve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "search"
FIG = ROOT / "report" / "figures"
RUNS = [("ucs", "h1"), ("astar", "h1"), ("astar", "h2"), ("greedy", "h1")]
SIZES = [3, 5, 7, 9, 11, 13]
SEEDS = range(10)


def instance(n: int, seed: int, symmetry: bool) -> Problem:
    rng = random.Random(seed * 100 + n)
    prio_bed = {4: "ICU", 3: "Emergency", 2: "Emergency", 1: "ExamRoom"}
    reqs = []
    for i in range(n):
        pr = rng.choices([4, 3, 2, 1], [0.2, 0.25, 0.3, 0.25])[0]
        reqs.append(PatientRequirement(f"P{i}", pr, prio_bed[pr], rng.choice(["Cardiology", "General", "General"]),
                                       rng.randint(0, 5)))
    nb = max(2, int(n * 0.7))
    beds = {f"B{j}": rng.choices(["ICU", "Emergency", "ExamRoom"], [0.2, 0.5, 0.3])[0] for j in range(nb)}
    docs = {f"D{j}": rng.choice(["Cardiology", "General"]) for j in range(max(2, int(n * 0.6)))}
    return Problem(reqs, beds, docs, {}, now=6, symmetry=symmetry)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for symmetry in (True, False):
        for n in SIZES:
            if not symmetry and n > 9:
                continue  # without symmetry breaking the space explodes; keep the run short
            for seed in SEEDS:
                costs = {}
                for algo, h in RUNS:
                    a = solve(instance(n, seed, symmetry), algo, h)
                    costs[a.stats["algo"]] = a.cost
                    rows.append({"symmetry": symmetry, "n": n, "seed": seed, **a.stats, "cost": a.cost})
                assert abs(costs["UCS"] - costs["A*(h1)"]) < 1e-6 and abs(costs["UCS"] - costs["A*(h2)"]) < 1e-6, \
                    f"optimality violated n={n} seed={seed}: {costs}"
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    table = summarize(rows)
    (OUT / "results.md").write_text("# Search benchmark (10 random instances per size)\n\n" + table)
    print(table)
    plot(rows)


def summarize(rows) -> str:
    lines = ["| sym | n | algo | expanded (mean) | time ms (mean) | cost (mean) | cost / optimal |",
             "|---|---|---|---|---|---|---|"]
    keys = sorted({(r["symmetry"], r["n"], r["algo"]) for r in rows}, key=lambda k: (not k[0], k[1], k[2]))
    for sym, n, algo in keys:
        rs = [r for r in rows if (r["symmetry"], r["n"], r["algo"]) == (sym, n, algo)]
        opt = {r["seed"]: r["cost"] for r in rows if (r["symmetry"], r["n"], r["algo"]) == (sym, n, "UCS")}
        ratio = st.mean(r["cost"] / opt[r["seed"]] if opt[r["seed"]] else 1.0 for r in rs)
        lines.append(f"| {'on' if sym else 'off'} | {n} | {algo} | {st.mean(r['expanded'] for r in rs):.1f} | "
                     f"{st.mean(r['time_ms'] for r in rs):.2f} | {st.mean(r['cost'] for r in rs):.1f} | {ratio:.3f} |")
    return "\n".join(lines) + "\n"


def plot(rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, sym in zip(axs, (True, False)):
        for algo in ("UCS", "A*(h1)", "A*(h2)", "Greedy(h1)"):
            ns = sorted({r["n"] for r in rows if r["symmetry"] == sym})
            ys = [st.mean(r["expanded"] for r in rows if r["symmetry"] == sym and r["n"] == n and r["algo"] == algo)
                  for n in ns]
            ax.plot(ns, ys, marker="o", label=algo)
        ax.set_yscale("log")
        ax.set_xlabel("patients")
        ax.set_ylabel("nodes expanded (mean, log)")
        ax.set_title(f"symmetry breaking {'on' if sym else 'off'}", fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "search_expanded.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
