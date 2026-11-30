"""python -m er_agent.agent scenarios/base_example.json [--json out.json] [--gate 0.7] [--no-learned] [--no-proofs]"""
from __future__ import annotations

import argparse
import json

from er_agent.agent.agent import Agent, render
from er_agent.contracts import DISCLAIMER
from er_agent.world import World


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--json", help="write the decision log as JSON")
    ap.add_argument("--gate", type=float, default=0.7)
    ap.add_argument("--no-learned", action="store_true")
    ap.add_argument("--no-proofs", action="store_true")
    ap.add_argument("--algo", default="astar", choices=["astar", "ucs", "greedy"])
    a = ap.parse_args()
    agent = Agent(World.from_json(a.scenario), gate=a.gate, use_learned=not a.no_learned, algo=a.algo)
    log = agent.run()
    print(DISCLAIMER)
    print(render(log, proofs=not a.no_proofs))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(log, f, indent=2, default=str)


if __name__ == "__main__":
    main()
