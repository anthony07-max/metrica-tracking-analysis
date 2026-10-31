"""A from-scratch implementation of Spearman's (2018) physics-based pitch control model,
following the parameter choices in Laurie Shaw's Friends of Tracking tutorial.

For each location on the pitch it estimates the probability that the attacking team would
win control of the ball if it were passed there now, given every player's position and velocity.
"""
import numpy as np

PARAMS = dict(
    max_player_speed=5.0,     # m/s
    reaction_time=0.7,        # s, before a player can change direction
    tti_sigma=0.45,           # uncertainty in time-to-intercept (s)
    lambda_att=4.3,           # control rate (1/s) once at the ball
    lambda_def=4.3,
    lambda_gk=4.3 * 3.0,      # keepers can catch, so they control faster
    ball_speed=15.0,          # m/s, average pass speed
    dt=0.04,
    max_time=10.0,
    tol=0.01,
)


def _time_to_intercept(pos, vel, targets, p):
    """pos, vel: (P, 2); targets: (N, 2) -> (P, N) seconds."""
    r_react = pos + vel * p["reaction_time"]
    dist = np.linalg.norm(targets[None, :, :] - r_react[:, None, :], axis=2)
    return p["reaction_time"] + dist / p["max_player_speed"]


def pitch_control(targets, ball_pos, att_pos, att_vel, def_pos, def_vel, def_gk_mask=None, params=None):
    """Return attacking-team control probability at each target point, shape (N,)."""
    p = params or PARAMS
    targets = np.atleast_2d(np.asarray(targets, float))
    n = len(targets)
    if ball_pos is None or np.any(np.isnan(ball_pos)):
        tau_ball = np.zeros(n)
    else:
        tau_ball = np.linalg.norm(targets - np.asarray(ball_pos)[None, :], axis=1) / p["ball_speed"]
    tti_a = _time_to_intercept(att_pos, att_vel, targets, p)
    tti_d = _time_to_intercept(def_pos, def_vel, targets, p)
    lam_a = np.full((len(att_pos), 1), p["lambda_att"])
    lam_d = np.full((len(def_pos), 1), p["lambda_def"])
    if def_gk_mask is not None:
        lam_d[np.asarray(def_gk_mask)] = p["lambda_gk"]

    k = np.pi / np.sqrt(3.0) / p["tti_sigma"]
    ppcf_a = np.zeros((len(att_pos), n))
    ppcf_d = np.zeros((len(def_pos), n))
    steps = int(p["max_time"] / p["dt"])
    for s in range(1, steps + 1):
        t = tau_ball + s * p["dt"]                     # time after ball would arrive at each target
        remaining = 1.0 - ppcf_a.sum(0) - ppcf_d.sum(0)
        if np.all(remaining < p["tol"]):
            break
        prob_a = 1.0 / (1.0 + np.exp(-k * (t[None, :] - tti_a)))
        prob_d = 1.0 / (1.0 + np.exp(-k * (t[None, :] - tti_d)))
        ppcf_a += np.clip(remaining * prob_a * lam_a, 0, None) * p["dt"]
        ppcf_d += np.clip(remaining * prob_d * lam_d, 0, None) * p["dt"]
    a, d = ppcf_a.sum(0), ppcf_d.sum(0)
    return a / np.clip(a + d, 1e-9, None)


def players_at_frame(row, team):
    """Positions and velocities of on-pitch players of a team in one tracking row."""
    ids = sorted({c[: -2] for c in row.index if c.startswith(team + "_") and c.endswith("_x")})
    pos, vel, names = [], [], []
    for pid in ids:
        x, y = row[pid + "_x"], row[pid + "_y"]
        if np.isnan(x) or np.isnan(y):
            continue
        vx, vy = row.get(pid + "_vx", 0.0), row.get(pid + "_vy", 0.0)
        pos.append((x, y))
        vel.append((0.0 if np.isnan(vx) else vx, 0.0 if np.isnan(vy) else vy))
        names.append(pid)
    return np.array(pos), np.array(vel), names


def surface(row, attacking, gk_ids, nx=50, ny=32, field=(105.0, 68.0)):
    """Pitch control grid for the attacking team at one frame."""
    xs = np.linspace(-field[0] / 2, field[0] / 2, nx)
    ys = np.linspace(-field[1] / 2, field[1] / 2, ny)
    gx, gy = np.meshgrid(xs, ys)
    targets = np.column_stack([gx.ravel(), gy.ravel()])
    defending = "Away" if attacking == "Home" else "Home"
    ap, av, _ = players_at_frame(row, attacking)
    dp, dv, dn = players_at_frame(row, defending)
    gk = np.array([n in gk_ids for n in dn])
    ball = np.array([row["ball_x"], row["ball_y"]])
    pc = pitch_control(targets, ball, ap, av, dp, dv, gk)
    return xs, ys, pc.reshape(ny, nx)
