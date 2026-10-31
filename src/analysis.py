"""Physical output, pitch control at pass targets, and team shape from Metrica tracking data.

Writes charts/ and data/processed/{player_physical.csv, passes_pitch_control.csv,
shape_by_phase.csv, distance_by_block.csv, key_findings.json}.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pitch_control import pitch_control, players_at_frame, surface  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, CHARTS = ROOT / "data" / "processed", ROOT / "charts"
FPS = 25
HSR, SPRINT = 19.8 / 3.6, 25.2 / 3.6   # m/s thresholds commonly used in the industry
TEAMS = ("Home", "Away")


def player_ids(trk, team):
    return sorted({c[:-2] for c in trk.columns if c.startswith(team + "_") and c.endswith("_x")})


def goalkeepers(trk):
    """Keeper = player whose average position in the first half is furthest from halfway."""
    first = trk[trk["Period"] == 1]
    gks = set()
    for team in TEAMS:
        ids = player_ids(trk, team)
        gks.add(max(ids, key=lambda p: abs(first[p + "_x"].mean()) if first[p + "_x"].notna().any() else -1))
    return gks


# ---------------------------------------------------------------- physical
def physical(trk, game, gks):
    rows = []
    for team in TEAMS:
        for p in player_ids(trk, team):
            sp = trk[p + "_speed"]
            on = trk[p + "_x"].notna()
            minutes = on.sum() / FPS / 60
            if minutes < 1:
                continue
            d = sp.fillna(0) / FPS
            rows.append(dict(
                game=game, team=team, player=p, is_gk=p in gks, minutes=round(minutes, 1),
                distance_m=d.sum(), hsr_m=d[sp > HSR].sum(), sprint_m=d[sp > SPRINT].sum(),
                top_speed_kmh=sp.quantile(0.999) * 3.6,  # 99.9th percentile, robust to glitches
                dist_h1=d[trk["Period"] == 1].sum(), dist_h2=d[trk["Period"] == 2].sum(),
                min_h1=(on & (trk["Period"] == 1)).sum() / FPS / 60,
                min_h2=(on & (trk["Period"] == 2)).sum() / FPS / 60,
            ))
    df = pd.DataFrame(rows)
    df["distance_per90_m"] = df["distance_m"] / df["minutes"] * 90
    return df


def distance_by_block(trk, game, gks):
    """Metres per outfield player per minute in 15-minute blocks of each half."""
    out = []
    for team in TEAMS:
        ids = [p for p in player_ids(trk, team) if p not in gks]
        dist = sum((trk[p + "_speed"].fillna(0) / FPS) for p in ids)
        players_on = sum(trk[p + "_x"].notna().astype(int) for p in ids)
        for period in (1, 2):
            m = trk["Period"] == period
            t = trk.loc[m, "Time [s]"] - trk.loc[m, "Time [s]"].min()
            block = (t // 900).clip(upper=2).astype(int)   # 0-15, 15-30, 30+ (incl. stoppage)
            g = pd.DataFrame({"d": dist[m], "n": players_on[m], "b": block}).groupby("b")
            for b, grp in g:
                player_minutes = grp["n"].sum() / FPS / 60
                out.append(dict(game=game, team=team, period=period, block=int(b),
                                m_per_player_min=grp["d"].sum() / player_minutes))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- pitch control
def pass_pitch_control(trk, ev, game, gks):
    passes = ev[ev["pass_outcome"].isin(["complete", "intercepted"])].copy()
    passes = passes.dropna(subset=["End X", "End Y", "Start X", "Start Y"])
    vals = []
    for _, e in passes.iterrows():
        row = trk.loc[int(e["Start Frame"])]
        att = e["Team"]
        dfn = "Away" if att == "Home" else "Home"
        ap, av, _ = players_at_frame(row, att)
        dp, dv, dn = players_at_frame(row, dfn)
        gk = np.array([n in gks for n in dn])
        pc = pitch_control([[e["End X"], e["End Y"]]], [e["Start X"], e["Start Y"]], ap, av, dp, dv, gk)[0]
        vals.append(pc)
    passes["pitch_control"] = vals
    passes["length_m"] = np.hypot(passes["End X"] - passes["Start X"], passes["End Y"] - passes["Start Y"])
    passes["complete"] = (passes["pass_outcome"] == "complete").astype(int)
    passes["game"] = game
    return passes[["game", "Team", "Period", "Start Frame", "From", "To", "Start X", "Start Y",
                   "End X", "End Y", "length_m", "pitch_control", "pass_outcome", "complete"]]


# ---------------------------------------------------------------- team shape
def possession_by_frame(trk, ev):
    owner_events = ev[ev["Type"].isin(["PASS", "SET PIECE", "RECOVERY", "SHOT", "BALL LOST"])].copy()
    owner_events["owner"] = np.where(owner_events["Type"] == "BALL LOST",
                                     owner_events["Team"].map({"Home": "Away", "Away": "Home"}),
                                     owner_events["Team"])
    s = pd.Series(np.nan, index=trk.index, dtype=object)
    s.loc[owner_events["Start Frame"].astype(int).values] = owner_events["owner"].values
    return s.ffill()


def shape(trk, ev, game, gks, step=5):
    poss = possession_by_frame(trk, ev)
    sample = trk.iloc[::step]
    sample = sample[sample["ball_x"].notna()]          # ball in play only
    out = []
    for team in TEAMS:
        ids = [p for p in player_ids(trk, team) if p not in gks]
        xs = sample[[p + "_x" for p in ids]].to_numpy()
        ys = sample[[p + "_y" for p in ids]].to_numpy()
        for i, f in enumerate(sample.index):
            ok = ~np.isnan(xs[i])
            if ok.sum() < 8 or pd.isna(poss.loc[f]):
                continue
            pts = np.column_stack([xs[i][ok], ys[i][ok]])
            out.append(dict(game=game, team=team, frame=f,
                            phase="in possession" if poss.loc[f] == team else "out of possession",
                            length=np.ptp(pts[:, 0]), width=np.ptp(pts[:, 1]),
                            area=ConvexHull(pts).volume))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main
def main():
    CHARTS.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
    phys, blocks, passes, shapes, gk_map, example = [], [], [], [], {}, None
    for g in (1, 2):
        trk = pd.read_parquet(PROC / f"tracking_game{g}.parquet")
        ev = pd.read_csv(PROC / f"events_game{g}.csv")
        gks = goalkeepers(trk)
        gk_map[g] = sorted(gks)
        phys.append(physical(trk, g, gks))
        blocks.append(distance_by_block(trk, g, gks))
        passes.append(pass_pitch_control(trk, ev, g, gks))
        shapes.append(shape(trk, ev, g, gks))
        print(f"game {g} done; keepers {sorted(gks)}")
        if g == 2:
            example = (trk, ev, gks)
    phys, blocks, passes, shapes = (pd.concat(x, ignore_index=True) for x in (phys, blocks, passes, shapes))
    phys.round(2).to_csv(PROC / "player_physical.csv", index=False)
    blocks.round(2).to_csv(PROC / "distance_by_block.csv", index=False)
    passes.round(4).to_csv(PROC / "passes_pitch_control.csv", index=False)
    pd.Series(gk_map).to_json(PROC / "goalkeepers.json")

    kf = {}
    # ---- physical findings
    out = phys[~phys["is_gk"]]
    full = out[(out["min_h1"] > 44) & (out["min_h2"] > 44)].copy()
    full["h2_vs_h1_pct"] = (full["dist_h2"] / full["min_h2"]) / (full["dist_h1"] / full["min_h1"]) * 100 - 100
    kf["outfield_full_match_players"] = int(len(full))
    kf["median_distance_full_match_km"] = round(full["distance_m"].median() / 1000, 2)
    kf["median_h2_vs_h1_pace_change_pct"] = round(full["h2_vs_h1_pct"].median(), 1)
    kf["share_players_slower_in_h2_pct"] = round((full["h2_vs_h1_pct"] < 0).mean() * 100, 1)
    kf["median_hsr_m_full_match"] = round(full["hsr_m"].median(), 0)
    top = out.sort_values("hsr_m", ascending=False).iloc[0]
    kf["top_hsr_player"] = dict(game=int(top["game"]), player=top["player"], hsr_m=round(top["hsr_m"]),
                                distance_km=round(top["distance_m"] / 1000, 2))
    b = blocks.groupby(["period", "block"])["m_per_player_min"].mean()
    kf["m_per_min_first15_h1"] = round(b.loc[(1, 0)], 1)
    kf["m_per_min_last_block_h2"] = round(b.loc[(2, 2)], 1)

    # ---- pitch control findings
    passes["pc_band"] = pd.cut(passes["pitch_control"], [0, 0.2, 0.4, 0.6, 0.8, 1.0001],
                               labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"], include_lowest=True)
    band = passes.groupby("pc_band", observed=True)["complete"].agg(["mean", "size"])
    band.to_csv(PROC / "completion_by_pc_band.csv")
    kf["pass_attempts"] = int(len(passes))
    kf["completion_overall_pct"] = round(passes["complete"].mean() * 100, 1)
    kf["completion_by_pc_band_pct"] = {str(k): round(v * 100, 1) for k, v in band["mean"].items()}
    kf["attempts_by_pc_band"] = {str(k): int(v) for k, v in band["size"].items()}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    y = passes["complete"]
    aucs = {}
    for name, cols in {"length only": ["length_m"], "pitch control only": ["pitch_control"],
                       "pitch control + length": ["pitch_control", "length_m"]}.items():
        prob = cross_val_predict(LogisticRegression(), passes[cols], y, cv=cv, method="predict_proba")[:, 1]
        aucs[name] = round(roc_auc_score(y, prob), 3)
    kf["cv_auc"] = aucs
    risky = passes[passes["pitch_control"] < 0.5]
    kf["passes_into_lost_space"] = int(len(risky))
    kf["completion_into_lost_space_pct"] = round(risky["complete"].mean() * 100, 1)
    kf["completion_into_controlled_space_pct"] = round(passes[passes["pitch_control"] >= 0.5]["complete"].mean() * 100, 1)

    # ---- shape findings
    sh = shapes.groupby(["phase"])[["length", "width", "area"]].median()
    sh_team = shapes.groupby(["game", "team", "phase"])[["length", "width", "area"]].median().round(1)
    sh_team.to_csv(PROC / "shape_by_phase.csv")
    kf["median_area_in_possession_m2"] = round(sh.loc["in possession", "area"])
    kf["median_area_out_of_possession_m2"] = round(sh.loc["out of possession", "area"])
    kf["median_width_in_m"] = round(sh.loc["in possession", "width"], 1)
    kf["median_width_out_m"] = round(sh.loc["out of possession", "width"], 1)
    kf["median_length_in_m"] = round(sh.loc["in possession", "length"], 1)
    kf["median_length_out_m"] = round(sh.loc["out of possession", "length"], 1)
    kf["shape_frames"] = int(len(shapes))
    (PROC / "key_findings.json").write_text(json.dumps(kf, indent=2))
    print(json.dumps(kf, indent=2))

    # ---------------- charts
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = ["H1 0-15", "H1 15-30", "H1 30+", "H2 0-15", "H2 15-30", "H2 30+"]
    for (g, team), grp in blocks.groupby(["game", "team"]):
        grp = grp.sort_values(["period", "block"])
        ax.plot(labels, grp["m_per_player_min"], marker="o", label=f"Game {g} {team}")
    ax.set_ylabel("metres per outfield player per minute")
    ax.set_title("Running output by 15-minute block")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(CHARTS / "01_distance_by_block.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    t = out[out["minutes"] > 80].sort_values("hsr_m").tail(15)
    ax.barh([f"G{g} {p}" for g, p in zip(t["game"], t["player"])], t["hsr_m"], color="#1f77b4", label="19.8-25.2 km/h")
    ax.barh([f"G{g} {p}" for g, p in zip(t["game"], t["player"])], t["sprint_m"], color="#d62728", label=">25.2 km/h")
    ax.set_xlabel("metres above 19.8 km/h (sprint share in red)")
    ax.set_title("Top 15 outfield players by high-speed running (80+ minutes)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(CHARTS / "02_high_speed_running.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(band.index.astype(str), band["mean"] * 100, color="#2ca02c")
    for i, (m, n) in enumerate(zip(band["mean"], band["size"])):
        ax.text(i, m * 100 + 1, f"{m*100:.0f}%\nn={n}", ha="center", fontsize=8)
    ax.set_ylim(0, 110)
    ax.set_xlabel("passer's team pitch control at the target when the pass is played")
    ax.set_ylabel("pass completion %")
    ax.set_title("Passes into space the team controls are completed far more often")
    fig.tight_layout(); fig.savefig(CHARTS / "03_completion_by_pitch_control.png"); plt.close(fig)

    # example surface: a game 2 home pass into contested space
    trk, ev, gks = example
    p2 = passes[(passes["game"] == 2) & (passes["Team"] == "Home") & (passes["length_m"] > 25)]
    ex = p2.iloc[(p2["pitch_control"] - 0.55).abs().argsort().iloc[0]]
    row = trk.loc[int(ex["Start Frame"])]
    xs, ys, surf = surface(row, "Home", gks, nx=100, ny=65)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(surf, extent=(xs[0], xs[-1], ys[0], ys[-1]), origin="lower", cmap="bwr_r", vmin=0, vmax=1, alpha=0.6)
    for team, c in (("Home", "red"), ("Away", "blue")):
        pos, vel, _ = players_at_frame(row, team)
        ax.scatter(pos[:, 0], pos[:, 1], c=c, s=40, edgecolor="k", zorder=3)
        ax.quiver(pos[:, 0], pos[:, 1], vel[:, 0], vel[:, 1], color=c, scale=60, width=0.003, zorder=3)
    ax.annotate("", (ex["End X"], ex["End Y"]), (ex["Start X"], ex["Start Y"]),
                arrowprops=dict(arrowstyle="->", lw=2, color="k"))
    ax.set_title(f"Game 2, Home pass at frame {int(ex['Start Frame'])}: red = Home controls, blue = Away "
                 f"(target {ex['pitch_control']:.0%}, {ex['pass_outcome']})", fontsize=9)
    ax.set_xlim(-52.5, 52.5); ax.set_ylim(-34, 34); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(CHARTS / "04_pitch_control_example.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, lab in zip(axes, ["area", "width"], ["convex hull area (m²)", "width (m)"]):
        for ph, c in (("in possession", "#1f77b4"), ("out of possession", "#ff7f0e")):
            ax.hist(shapes.loc[shapes["phase"] == ph, col], bins=40, alpha=0.6, color=c, label=ph, density=True)
        ax.set_xlabel(lab); ax.set_yticks([])
    axes[0].legend(frameon=False)
    fig.suptitle("Outfield team shape with and without the ball (both games, ball in play)")
    fig.tight_layout(); fig.savefig(CHARTS / "05_shape_in_vs_out_of_possession.png"); plt.close(fig)


if __name__ == "__main__":
    main()
