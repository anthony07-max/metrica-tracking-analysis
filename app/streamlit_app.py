"""Explore the Metrica sample games: physical output and live pitch control for any pass.

Run `bash run_pipeline.sh` first so data/processed/ exists.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pitch_control import players_at_frame, surface  # noqa: E402

PROC = ROOT / "data" / "processed"
st.set_page_config(page_title="Tracking data: physical output and pitch control", layout="wide")
st.title("Football tracking data: physical output and pitch control")
st.caption("Two anonymised professional matches from Metrica Sports' public sample data (25 frames per second).")

if not (PROC / "key_findings.json").exists():
    st.error("Run `bash run_pipeline.sh` first to download and process the data.")
    st.stop()

kf = json.loads((PROC / "key_findings.json").read_text())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Median distance, full match", f"{kf['median_distance_full_match_km']} km")
c2.metric("Second-half pace change", f"{kf['median_h2_vs_h1_pace_change_pct']}%")
c3.metric("Completion into controlled space", f"{kf['completion_into_controlled_space_pct']}%")
c4.metric("Completion into lost space", f"{kf['completion_into_lost_space_pct']}%")

tab1, tab2 = st.tabs(["Physical output", "Pitch control explorer"])

with tab1:
    phys = pd.read_csv(PROC / "player_physical.csv")
    game = st.radio("Game", [1, 2], horizontal=True, key="pg")
    show = phys[(phys["game"] == game) & (~phys["is_gk"])].copy()
    show["distance_km"] = show["distance_m"] / 1000
    st.dataframe(show[["team", "player", "minutes", "distance_km", "distance_per90_m", "hsr_m", "sprint_m",
                       "top_speed_kmh"]].sort_values("hsr_m", ascending=False).round(1),
                 width="stretch", hide_index=True)
    st.image(str(ROOT / "charts" / "01_distance_by_block.png"))

with tab2:
    passes = pd.read_csv(PROC / "passes_pitch_control.csv")
    gks = set(sum(json.loads((PROC / "goalkeepers.json").read_text()).values(), []))
    g = st.radio("Game", [1, 2], horizontal=True, key="cg")
    outcome = st.multiselect("Outcome", ["complete", "intercepted"], ["intercepted"])
    p = passes[(passes["game"] == g) & passes["pass_outcome"].isin(outcome)].reset_index(drop=True)
    if p.empty:
        st.info("No passes match.")
        st.stop()
    labels = [f"frame {r['Start Frame']}  {r['Team']} {r['From']} ({r['pass_outcome']}, target control {r['pitch_control']:.0%})"
              for _, r in p.iterrows()]
    i = st.selectbox("Pass", range(len(p)), format_func=lambda k: labels[k])
    e = p.iloc[i]

    @st.cache_data
    def load_frame(game, frame):
        return pd.read_parquet(PROC / f"tracking_game{game}.parquet").loc[frame]

    row = load_frame(g, int(e["Start Frame"]))
    xs, ys, surf = surface(row, e["Team"], gks, nx=70, ny=45)
    fig = go.Figure(go.Heatmap(x=xs, y=ys, z=surf, colorscale="RdBu", reversescale=True, zmin=0, zmax=1,
                               colorbar=dict(title="Attacking control")))
    for team, colour in (("Home", "red"), ("Away", "blue")):
        pos, _, names = players_at_frame(row, team)
        fig.add_trace(go.Scatter(x=pos[:, 0], y=pos[:, 1], mode="markers", name=team, text=names,
                                 marker=dict(color=colour, size=11, line=dict(color="black", width=1))))
    fig.add_annotation(x=e["End X"], y=e["End Y"], ax=e["Start X"], ay=e["Start Y"], xref="x", yref="y",
                       axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2)
    fig.update_layout(height=560, yaxis=dict(scaleanchor="x"), xaxis=dict(range=[-52.5, 52.5]))
    st.plotly_chart(fig, width="stretch")
    st.caption("Red areas: the passing team would most likely win the ball there. Blue: the opponents would.")
