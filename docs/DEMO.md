# 5-minute demo script

Setup before presenting: `streamlit run ui/app.py`, models trained, browser zoom ~80%.

1. **Static scenario (1 min)** — select `base_example`, *Load / reset*.
   - Panel ①: ML snapshot vs DL trajectory for P1/P2/P3 → fused risk + "rests on" badges.
     Point at P2: ML says Low 0.55 (below the 0.7 gate) but fever → Medium (max-severity policy).
   - Expand *Resolution refutation*: RequiresICU(P1) proved down to the DL_Risk fact → □.
   - Panel ③: P1 → ICU1 + D1, P2 → EB1 + D2, P3 deferred (no doctor). UCS vs A* stats.
   - Panel ④: the 14-step plan; open *preconditions / effects*.
2. **Deterioration (1 min)** — select `dynamic_deterioration`, reset, *Next tick* ×2.
   - Cycle 2: ML High 0.50 (ignored by the gate), DL Critical 0.98 → CriticalRisk(P2) rests on 🧠 neural only.
     "The trajectory model sees it one tick before the snapshot model is confident."
3. **Resource loss + new critical patient (2 min)** — select `dynamic_icu_lost`, reset, *Next tick* ×3.
   - t=2: P4 arrives → new cycle; red marks show what changed.
   - t=3: ICU1 lost → "plan invalidated at ReserveICUBed(P1, ICU1)" → both critical patients in emergency beds.
   - *Run to end*: at t=16 ICU1 returns → P1 moved (MovePatient), P4 stays, freed bed goes to P2.
4. **Live disturbance (1 min)** — add a patient with the form (SpO2 84, SBP 80) or make D1 unavailable;
   show the agent re-reasoning and replanning.

Key sentence: *no component decides alone — learners give evidence, logic interprets it, search chooses,
planning orders, and the agent re-runs the chain whenever the world changes.*
