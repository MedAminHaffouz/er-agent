"""Streamlit demo — watch the AI techniques cooperate, then disturb the environment.

    streamlit run ui/app.py

Educational simulation only. No real medical diagnosis or treatment recommendation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from er_agent.agent import Agent  # noqa: E402
from er_agent.contracts import DISCLAIMER, Event  # noqa: E402
from er_agent.world import World  # noqa: E402

st.set_page_config(page_title="ER Agent — GL4 AI", layout="wide")
st.warning(DISCLAIMER)

SCEN = sorted((ROOT / "scenarios").glob("*.json"))
SRC_BADGE = {"neural": "🧠 neural", "symbolic": "📐 symbolic", "learned": "🌳 learned rule"}

# ------------------------------------------------------------------ sidebar: configuration + controls
with st.sidebar:
    st.header("Scenario")
    scen = st.selectbox("file", SCEN, format_func=lambda p: p.stem)
    gate = st.slider("neural confidence gate", 0.5, 0.95, 0.70, 0.05)
    learned = st.checkbox("use learned decision-tree rules", True)
    algo = st.selectbox("search algorithm", ["astar", "ucs", "greedy"])
    if st.button("▶ Load / reset", type="primary") or "agent" not in st.session_state:
        st.session_state.agent = Agent(World.from_json(scen), gate=gate, use_learned=learned, algo=algo)
        st.session_state.agent.start()
    ag: Agent = st.session_state.agent

    st.header("Time")
    c1, c2 = st.columns(2)
    if c1.button("Next tick"):
        ag.tick()
    if c2.button("Run to end"):
        while ag.world.t < 80 and ag.tick():
            pass

    st.header("Disturb the environment")
    res_ids = sorted(ag.world.resources)
    rid = st.selectbox("resource", res_ids)
    c3, c4 = st.columns(2)
    if c3.button("make unavailable"):
        ag.inject(Event(0, "resource_unavailable", {"id": rid}))
    if c4.button("make available"):
        ag.inject(Event(0, "resource_available", {"id": rid}))
    pid = st.selectbox("patient", sorted(ag.world.patients))
    if st.button(f"deteriorate {pid}"):
        v = ag.world.patients[pid].vitals
        ag.inject(Event(0, "vitals_update", {"pid": pid, "vitals": {
            "hr": v.get("hr", 90) + 15, "sbp": v.get("sbp", 120) - 15, "spo2": v.get("spo2", 97) - 4,
            "rr": v.get("rr", 18) + 4, "temp": v.get("temp", 37.5)}}))

    with st.form("new_patient"):
        st.subheader("New patient")
        npid = st.text_input("id", f"P{len(ag.world.patients) + 1}")
        age = st.number_input("age", 0, 110, 70)
        hr = st.number_input("heart rate", 30, 220, 120)
        sbp = st.number_input("systolic BP", 50, 220, 88)
        spo2 = st.number_input("SpO2 %", 60, 100, 88)
        temp = st.number_input("temperature °C", 34.0, 42.0, 38.5)
        rr = st.number_input("resp. rate", 5, 50, 26)
        sym = st.multiselect("symptoms", ["ChestPain", "ShortnessOfBreath", "AbdominalPain", "Fever", "Confusion"])
        if st.form_submit_button("arrives now"):
            vit = {"hr": hr, "sbp": sbp, "spo2": spo2, "temp": temp, "rr": rr}
            ag.inject(Event(0, "patient_arrival", {"patient": {"id": npid, "age": int(age), "vitals": vit,
                                                              "symptoms": sym}}))

# ------------------------------------------------------------------ header: world state
cycles = [e for e in ag.log if e["kind"] == "cycle"]
cur = cycles[-1]
prev = cycles[-2] if len(cycles) > 1 else None
st.title(f"t = {ag.world.t}   ·   cycle {cur['cycle']}")
st.caption(f"last deliberation: **{cur['reason']}**")

cols = st.columns(len(ag.world.resources))
for c, r in zip(cols, ag.world.resources.values()):
    occ = next((f[1] for f in ag.world.dyn if (f[0] == "PatientIn" and f[2] == r.id)), None) \
        or next((f[1] for f in ag.world.dyn if f[0] == "DoctorAssigned" and f[2] == r.id), None)
    state = "⛔ out" if not r.in_service else ("🟢 free" if not r.busy else f"🔵 {occ or 'busy'}")
    c.metric(f"{r.id} ({r.attr or r.kind})", state)

# ------------------------------------------------------------------ pipeline panels
st.subheader("① Learning: evidence → ② Reasoning: fused risk")
rows = []
for p, v in cur["evidence"].items():
    rows.append({"patient": p, "ML (snapshot)": f"{v['ml'][0]} {v['ml'][1]:.2f}",
                 "DL (trajectory)": f"{v['dl'][0]} {v['dl'][1]:.2f}",
                 "fused risk": cur["risk"][p]["level"],
                 "rests on": " ".join(SRC_BADGE[s] for s in cur["risk"][p]["sources"]) or "default (no evidence)",
                 "needs": f"{cur['requirements'][p]['bed_type']} / {cur['requirements'][p]['specialty']}",
                 "priority": cur["requirements"][p]["priority"],
                 "changed": "🔴" if prev and prev["risk"].get(p, {}).get("level") != cur["risk"][p]["level"] else ""})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

c1, c2 = st.columns(2)
with c1:
    with st.expander("Forward-chaining trace (derived facts)"):
        st.code("\n".join(cur["derived"]) or "—", language=None)
    with st.expander("Proof trees"):
        for p, ex in cur["explanations"].items():
            st.code(ex, language=None)
with c2:
    with st.expander("Resolution refutation: RequiresICU(·)", expanded=bool(cur["proofs"])):
        for p, pr in cur["proofs"].items():
            st.code(pr, language=None)
        if not cur["proofs"]:
            st.write("no critical patient")
    st.markdown("**New KB facts from the learners:** " + ", ".join(f"`{f}`" for f in cur["kb_new_facts"]))

st.subheader("③ Search: resource allocation")
a = cur["allocation"]
arow = []
for p, x in a["assignments"].items():
    before = prev["allocation"]["assignments"].get(p) if prev else None
    arow.append({"patient": p, "bed": x["bed"] or "DEFERRED", "doctor": x["doctor"] or "—",
                 "changed": "🔴" if prev and before != x else ""})
for k in cur.get("kept", []):
    arow.append({"patient": k.split()[0], "bed": k, "doctor": "", "changed": ""})
c1, c2 = st.columns([3, 2])
c1.dataframe(pd.DataFrame(arow), hide_index=True, width="stretch")
c1.caption(f"cost = {a['cost']}  ·  {a['stats'].get('algo')}")
c2.dataframe(pd.DataFrame([{"algorithm": k, "expanded": v["expanded"], "generated": v["generated"],
                            "time ms": v["time_ms"]} for k, v in cur["search_comparison"].items()]),
             hide_index=True, width="stretch")

st.subheader("④ Planning: action sequence")
done = [e["msg"] for e in ag.log if e["kind"] == "execute" and e["t"] >= cur["t"]]
st.caption(f"{cur['plan_stats']['algo']} · {cur['plan_stats']['expanded']} states expanded")
plan_rows = [{"#": i + 1, "action": s, "status": "✅ done" if i < len(cur["plan"]) - len(ag.plan) else
              ("▶ next" if i == len(cur["plan"]) - len(ag.plan) else "⏳")} for i, s in enumerate(cur["plan"])]
st.dataframe(pd.DataFrame(plan_rows), hide_index=True, width="stretch")
with st.expander("preconditions / effects"):
    st.code("\n".join(cur["plan_detail"]) or "—", language=None)

st.subheader("⑤ Decision log")
for e in reversed(ag.log[-40:]):
    if e["kind"] == "cycle":
        st.markdown(f"**t={e['t']} · CYCLE {e['cycle']}** — {e['reason']}")
    else:
        st.text(f"t={e['t']:>2}  {e['kind']:<7} {e['msg']}")
