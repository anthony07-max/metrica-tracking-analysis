"""Turn Metrica's raw CSVs into tidy, metre-based tracking with smoothed velocities.

Outputs (data/processed/):
  tracking_game{g}.parquet  one row per frame (25 Hz), columns <Team>_<n>_{x,y,vx,vy,speed} plus ball_x, ball_y
  events_game{g}.csv        events with coordinates in metres and a 'pass_outcome' label for pass attempts
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIELD = (105.0, 68.0)   # metres, documented by Metrica
FPS = 25
MAX_SPEED = 12.0        # m/s; anything faster is a tracking glitch


def to_metres(x, y):
    return (x - 0.5) * FIELD[0], -(y - 0.5) * FIELD[1]


def read_tracking(game: int, team: str) -> pd.DataFrame:
    path = RAW / f"Sample_Game_{game}_RawTrackingData_{team}_Team.csv"
    jerseys = pd.read_csv(path, skiprows=1, nrows=1, header=None).iloc[0].tolist()
    cols = ["Period", "Frame", "Time [s]"]
    for j in jerseys[3:]:
        if pd.notna(j):
            cols += [f"{team}_{int(j)}_x", f"{team}_{int(j)}_y"]
    cols += ["ball_x", "ball_y"]
    df = pd.read_csv(path, skiprows=3, header=None, names=cols)
    return df.set_index("Frame")


def add_velocities(df: pd.DataFrame, team: str) -> pd.DataFrame:
    players = sorted({c.rsplit("_", 1)[0] for c in df.columns if c.startswith(team + "_")})
    new = {}
    for p in players:
        for period in df["Period"].unique():
            m = df["Period"] == period
            x, y = df.loc[m, p + "_x"], df.loc[m, p + "_y"]
            vx, vy = x.diff() * FPS, y.diff() * FPS
            raw = np.hypot(vx, vy)
            vx[raw > MAX_SPEED] = np.nan
            vy[raw > MAX_SPEED] = np.nan
            # Savitzky-Golay smoothing (window 7 frames, poly 1) on contiguous on-pitch spells
            ok = vx.notna()
            if ok.sum() > 7:
                vx.loc[ok] = savgol_filter(vx[ok].to_numpy(), 7, 1)
                vy.loc[ok] = savgol_filter(vy[ok].to_numpy(), 7, 1)
            new.setdefault(p + "_vx", []).append(vx)
            new.setdefault(p + "_vy", []).append(vy)
    cols = {k: pd.concat(parts).reindex(df.index) for k, parts in new.items()}
    for p in players:
        cols[p + "_speed"] = np.hypot(cols[p + "_vx"], cols[p + "_vy"])
    return pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)


def clean_game(game: int) -> None:
    home, away = read_tracking(game, "Home"), read_tracking(game, "Away")
    for df in (home, away):
        for c in [c for c in df.columns if c.endswith("_x")]:
            df[c], df[c[:-1] + "y"] = to_metres(df[c], df[c[:-1] + "y"])
    away = away.drop(columns=["Period", "Time [s]", "ball_x", "ball_y"])
    trk = home.join(away)
    trk = add_velocities(trk, "Home")
    trk = add_velocities(trk, "Away")
    trk.to_parquet(OUT / f"tracking_game{game}.parquet")

    ev = pd.read_csv(RAW / f"Sample_Game_{game}_RawEventsData.csv")
    ev["Start X"], ev["Start Y"] = to_metres(ev["Start X"], ev["Start Y"])
    ev["End X"], ev["End Y"] = to_metres(ev["End X"], ev["End Y"])
    sub = ev["Subtype"].fillna("")
    is_pass = ev["Type"].eq("PASS")
    # Metrica logs a failed pass as BALL LOST; interception subtypes have a recorded target
    is_failed = ev["Type"].eq("BALL LOST") & sub.str.contains("INTERCEPTION") & ev["End X"].notna()
    ev["pass_outcome"] = np.where(is_pass, "complete", np.where(is_failed, "intercepted", ""))
    ev.to_csv(OUT / f"events_game{game}.csv", index=False)
    print(f"game {game}: {len(trk):,} frames, {is_pass.sum()} completed passes, {is_failed.sum()} intercepted")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for g in (1, 2):
        clean_game(g)
