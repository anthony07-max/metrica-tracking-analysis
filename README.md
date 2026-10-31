# Football tracking data: physical output, pitch control and team shape

What can 25-frames-per-second player tracking tell a club that event data cannot? This project works through two full professional matches from **Metrica Sports' public sample data** (286,162 frames, every player and the ball, synchronised with 2,046 pass attempts). It turns raw coordinates into the three things a performance or recruitment department actually uses:

1. **Physical output**: distance, high-speed running and sprints per player, and how output falls away across a match.
2. **Pitch control**: a from-scratch implementation of Spearman's (2018) physics-based model, which estimates who would win the ball at every point on the pitch, used to test whether passes into "controlled space" really succeed.
3. **Team shape**: how much a team's outfield block stretches and shrinks with and without the ball.

Everything is reproducible from a single script, and a Streamlit app lets you pick any pass and see the live pitch-control surface at the moment it was played.

Author: Anthony Adusei-Poku ([@anthony07-max](https://github.com/anthony07-max))

![Pitch control example](charts/04_pitch_control_example.png)

## Key findings

1. **Players run about 10% less per minute after half-time.** Of the 30 outfield players who played both full halves, 90% covered less ground per minute in the second half (median change -10.2%). The median full-match distance was 10.29 km, with a median 715 m above 19.8 km/h. Across both games, outfield players averaged 121.6 m per minute in the first 15 minutes but 99.9 m per minute from the 75th minute on. The busiest high-speed runner (Game 1, Home #8) covered 1,353 m above 19.8 km/h inside 11.22 km.
2. **Pitch control lines up with pass outcomes.** Passes ending where the passer's team had at least 50% control were completed 96.5% of the time; the 290 passes ending in space the opponents controlled were completed only 23.8% of the time. Completion climbs from 10.7% in the 0-20% control band to 99.4% in the 80-100% band. In 5-fold cross-validation a logistic regression on control alone scores ROC AUC 0.966, against 0.603 for pass length alone. *Read the limitation below before quoting that AUC*: it is flattered by how failed passes are recorded.
3. **Teams shrink by about 30% without the ball.** With the ball in play, the median outfield convex-hull area was 1,073 m² in possession and 744 m² out of possession. Most of that comes from width (47.4 m against 37.3 m) rather than depth (33.7 m against 29.7 m). All four team-games show the same pattern.

![Running output by block](charts/01_distance_by_block.png)
![High-speed running](charts/02_high_speed_running.png)
![Completion by pitch control](charts/03_completion_by_pitch_control.png)
![Shape in and out of possession](charts/05_shape_in_vs_out_of_possession.png)

## Why it matters

Physical data tells a coach who is fading and when to substitute; pitch control tells an analyst whether a pass was a good *decision*, separately from whether it came off; team shape shows whether a pressing plan is really being executed. These are the questions tracking data answers that a goals-and-shots dataset never can.

## Method

- **Cleaning** (`src/clean.py`): Metrica coordinates (0 to 1) are converted to metres on a 105 x 68 m pitch centred on the halfway line. Velocities come from frame-to-frame differences at 25 Hz, with physically impossible jumps (over 12 m/s) removed and a Savitzky-Golay filter applied to smooth tracking noise.
- **Physical metrics** (`src/analysis.py`): distance is the sum of speed x time. High-speed running is distance above 19.8 km/h and sprinting above 25.2 km/h (common industry thresholds). Top speed is the 99.9th percentile, so a single glitchy frame cannot set it. Goalkeepers are identified as the player furthest from halfway in the first half and excluded from outfield figures.
- **Pitch control** (`src/pitch_control.py`): for each target point, every player's time to intercept is estimated from their current position and velocity (0.7 s reaction time, 5 m/s top speed). The ball travels at 15 m/s. Control is then integrated over time with a logistic uncertainty on arrival (sigma 0.45 s) and a control rate of 4.3 per second, three times faster for the defending goalkeeper. Parameters follow Laurie Shaw's Friends of Tracking tutorial; the code is written from scratch and vectorised over target points.
- **Pass outcomes**: completed passes are Metrica `PASS` events; failed passes are `BALL LOST` events whose subtype is an interception and which have an end location. Pitch control is measured at the end location at the frame the pass was played.
- **Team shape**: possession is assigned from the most recent on-ball event, then outfield length, width and convex-hull area are measured on every fifth frame with the ball in play (68,614 team-frames).

## Limitations

- **Two anonymised matches only.** No team, player or competition names, and two games are far too few to generalise about any league.
- **The pass AUC is optimistic.** For intercepted passes the recorded end point is where a defender won the ball, which is by definition close to a defender, so control there is naturally low. A fairer test would use the intended target, which event data does not record. The banded completion rates are the more honest summary.
- **The pitch control model is simple.** It ignores offside, ball flight in the air and individual player speeds, and its parameters were not fitted to these games.
- Distance per minute includes stoppages, so blocks with long breaks in play read lower. Possession assignment from events is approximate around duels and loose balls.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_pipeline.sh            # download (~190 MB), clean, analyse, write charts
streamlit run app/streamlit_app.py
```

## Project structure

```
src/download.py        fetch the two sample games from Metrica's GitHub
src/clean.py           convert to metres, smooth velocities, label pass outcomes
src/pitch_control.py   Spearman-style pitch control model
src/analysis.py        physical metrics, pitch control at pass targets, team shape, charts
app/                   Streamlit app: physical table and a pitch-control explorer for any pass
charts/                saved figures
data/processed/        key_findings.json and summary tables (large tracking files are not committed)
```

## Data source and acknowledgements

Tracking and event data: **Metrica Sports**, [sample-data](https://github.com/metrica-sports/sample-data) (Sample Games 1 and 2, anonymised). Metrica ask that public use acknowledges them as the source, which this project does.

Method references: Spearman, W. (2018). *Beyond Expected Goals*. MIT Sloan Sports Analytics Conference. Shaw, L. *LaurieOnTracking*, Friends of Tracking Data (https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking).
