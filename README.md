# er-agent — Integrated AI Agent for Emergency Management

GL4 Artificial Intelligence project, INSAT. **Deadline: Dec 1, 2026.**

> Educational simulation only. No real medical diagnosis or treatment recommendation.

One agent that cooperates across: knowledge representation → ML/DL risk evidence → logical reasoning
(unification, deduction, resolution) → search (resource allocation) → planning (action sequence) →
replanning when the environment changes.

## Quick start

```bash
pip install -e ".[dev]"
python -m er_agent.learning.data_gen --seed 42     # datasets (seconds)
python -m er_agent.learning.ml.train                # ML model, ~4 min (120 MB, not in git)
# DL models (models/dl_*.pt) are committed; retrain with: python -m er_agent.learning.dl.train
python -m er_agent.agent scenarios/dynamic_icu_lost.json    # full agent + decision log
streamlit run ui/app.py                             # interactive demo
python experiments/search_bench.py                  # Block 4 experiments
pytest -q                                           # 49 tests (agent tests use stub learners)
cd report && latexmk -pdf main.tex                  # report
```

See `docs/DEMO.md` for the 5-minute demo script and `docs/architecture.mmd` for the diagram.

## Setup

```bash
git clone <repo-url> && cd er-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

## Who owns what

| Folder | Owner | Block |
|--------|-------|-------|
| `er_agent/contracts.py`, `er_agent/agent/`, `er_agent/learning/dl/`, `ui/` | Amin (lead) | 3 (DL), 6 |
| `er_agent/world/`, `er_agent/planning/`, `scenarios/` | Member 2 | 1, 5 |
| `er_agent/logic/` | Member 3 | 2 |
| `er_agent/learning/ml/`, `er_agent/learning/data_gen.py` | Member 4 | 3 (ML + data) |
| `er_agent/search/`, `experiments/`, `report/` | Member 5 | 4 + report |

Full task lists: see `docs/` (one md per member) and `docs/00_shared_contracts.md`.

## Rules

1. **`contracts.py` is the API.** Code against it. Changing it = PR + lead review.
2. **Never push to `main`.** Branch `feat/<module>-<thing>` → PR → 1 review → merge.
3. **`main` must pass `pytest`.** CI runs on every PR.
4. Every module ships `tests/test_<module>.py` that runs on `scenarios/base_example.json`.
5. No LLM anywhere (project rule).
6. Late module? Commit a **stub with the right signature** so integration never blocks.
7. Daily async standup in the group chat: *done / next / blocked*.

## Milestones

| Date | Gate |
|------|------|
| Nov 22 | each module runs standalone on `base_example.json` |
| Nov 25 | end-to-end happy path: JSON → plan |
| Nov 28 | dynamic scenarios + experiments |
| Nov 30 | report compiled, demo rehearsed |
| Dec 1 | submit |
