"""Optional Streamlit explorer: ``pip install streamlit pandas && streamlit run explorer/app.py -- --data data/quick``.

(The HTML report already embeds a dependency-free explorer; this app adds image viewing per task.)
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/quick")
args, _ = ap.parse_known_args()
root = Path(args.data)

tasks = pd.DataFrame([json.loads(l) for l in (root / "tasks.jsonl").read_text().splitlines()])
resp_path = root / "results" / "responses.jsonl"
resp = pd.DataFrame([json.loads(l) for l in resp_path.read_text().splitlines()]) if resp_path.exists() else pd.DataFrame()

st.title("VisionProbe task explorer")
c1, c2, c3 = st.columns(3)
pack = c1.selectbox("Domain", ["all"] + sorted(tasks.pack.unique()))
variant = c2.selectbox("Variant", ["all"] + sorted(tasks.variant.unique()))
tpl = c3.selectbox("Template", ["all"] + sorted(tasks.template.unique()))
df = tasks
for col, val in (("pack", pack), ("variant", variant), ("template", tpl)):
    if val != "all":
        df = df[df[col] == val]
st.caption(f"{len(df)} tasks")
tid = st.selectbox("Task", df.id.tolist()[:2000])
if tid:
    t = tasks[tasks.id == tid].iloc[0]
    st.image(str(root / t.image))
    st.write("**Question:**", t.question)
    st.write("**Verified answer:**", t.answer)
    st.json({k: t[k] for k in ("template", "variant", "primary", "secondary", "difficulty_hint", "meta")}, expanded=False)
    if len(resp):
        r = resp[(resp.task_id == tid) & (resp.image_mode == "image")]
        st.dataframe(r[["model", "condition", "repeat", "response"]])
