# flightline

Fault detection and predictive maintenance for a fleet of delivery drones, from the telemetry the autopilot already logs.

An operator running a few dozen airframes a day has two questions:

1. **In flight:** is something going wrong right now, and which part is it?
2. **Between sorties:** which airframe needs which part swapped before it flies again?

flightline answers both from motor commands, ESC temperatures, vibration, battery voltage and current, GPS quality and attitude error. It covers the whole loop: a simulated fleet with realistic wear, five detectors held to the same false-alarm budget, a prognostics layer that turns drift into work orders, a cost model, and a small ops dashboard.

![GPS spoofing replay](reports/figures/gps_spoof_replay.png)

## Results

Six simulated fleets (30 airframes × 40 sorties each, 7,200 sorties). Every model is trained on 15 airframes, tuned on 6 others and scored on the 9 airframes it has never seen. Intervals are 95 % bootstrap intervals that resample whole airframes, since sorties on the same airframe are not independent.

### In-flight detection

99 in-flight faults on test airframes (28 prop damage, 11 ESC desync, 39 GPS spoofing, 21 GPS jamming). Each detector's alarm level is set on the tuning airframes so that about 2 % of normal sorties alarm, then measured on the test airframes.

| Detector | Faults caught | Normal sorties with an alarm | Median time to alarm | Names the subsystem |
|---|---|---|---|---|
| Autopilot limits (PX4/ArduPilot defaults) | 51 % [40, 62] | 2.0 % [1.1, 2.9] | 39 s | 100 % |
| Tuned limits (one level per rule, set on normal sorties) | **77 %** [68, 86] | 6.4 % [4.4, 8.7] | 28 s | 97 % |
| Isolation Forest (window features) | 11 % | 6.9 % | 106 s | n/a |
| Autoencoder (window features) | 72 % [62, 80] | 7.7 % [4.9, 10.9] | **15 s** | n/a |
| **Normal-behaviour model + CUSUM** | 73 % [64, 82] | **3.8 %** [2.3, 5.6] | 39 s | **100 %**, right motor 86 % |

"Normal sorties" means sorties with no in-flight fault and no part within 10 sorties of failing. Every detector except the default limits overshoots its 2 % budget on new airframes; how far is part of the result.

The alarm levels came out different, so the fairer comparison is at the same alarm rate. Moving each detector's threshold along its curve on the test airframes (mean over six fleets):

| Faults caught at the same alarm rate | 2 % | 5 % | 10 % |
|---|---|---|---|
| Normal-behaviour model + CUSUM | **63 %** | **77 %** | **84 %** |
| Tuned limits | 50 % | 64 % | 79 % |
| Autopilot limits | 61 % | 68 % | 71 % |
| Autoencoder | 30 % | 45 % | 76 % |

The x-axis of these curves counts every sortie without an in-flight fault, worn parts included, so it is a little harsher than the table above.

<p>
<img src="reports/figures/operating_curves.png" width="49%">
<img src="reports/figures/delay_by_event.png" width="49%">
</p>

What this says:

- **A tuned rule set is a strong baseline.** Give each limit its own level from a month of normal logs and it catches about as many faults as the model, faster. If I only had a week, that's what I'd ship.
- **The model wins on alarm budget, not raw recall.** At the same alarm rate it catches 13 points more than tuned rules at 2 %, and in this run it raised 28 alarms per 100 flight hours against 47. The lead isn't uniform: it's ahead on four of six fleets at 2 %.
- **It says which motor.** Rules see "vibration high"; the model's residuals point at the right one of four motors 86 % of the time, which is the difference between a work order and a teardown.
- **Prop damage is the hardest case** (57 % for the model, 71 % for tuned rules). A chipped prop adds vibration that overlaps with gusty-day vibration, and the model only sees it once it's above what this airframe normally does in this phase of flight.
- **The autoencoder is the fastest, and the noisiest.** It catches about as many faults, a median 15 s after onset, but with twice the alarms and no idea which part. The Isolation Forest isn't competitive: it scores anything unusual, and wind is the most unusual thing in the data.

**What an alarm does.** At the 2 % level an alarm is an operator alert: hold, look at the replay, decide whether to bring it home. It's not strict enough to trigger an automatic return. On a fleet where 2 % of sorties have a real in-flight fault, about 28 % of the model's alarms would be real (20 % for tuned rules). A strict tier at 0.5 % of normal sorties is in `results/metrics.json` (`recall_strict`): the model catches 18 % of faults there at 0.3 % false alarms, mostly GPS jamming and severe prop damage. That's the set an automatic failsafe could act on.

### Maintenance decisions

28 progressive failures on test airframes (worn motors and ageing packs).

| Policy | Failures prevented | False part removals | Cost per 100 sorties |
|---|---|---|---|
| **Condition-based (this project)** | **26 / 28** | 5 | **$2.2k** [0.8, 4.3] |
| Best fixed replacement interval | 16 / 28 | n/a | $11.3k [7.2, 15.5] |
| Run to failure | 0 / 28 | 0 | $19.4k [14.6, 24.3] |

The fixed interval is picked per fleet on the training airframes from a grid (every 10 to 30 sorties, or never); it came out at motors every 20 sorties and packs never, on every fleet. Against it, the condition-based policy saves $5.7k to $13.2k per 100 sorties.

Worn motors are flagged a median 11 sorties before they would have failed. Packs give much less warning, a median 2 sorties, because resistance climbs fast once a pack starts to go. Every removal is charged at the part's price whether or not the part was bad.

<p>
<img src="reports/figures/motor_health.png" width="49%">
<img src="reports/figures/cost_sensitivity.png" width="49%">
</p>

The ranking holds for any cost of an unplanned failure from $2k to $50k (right). The alert level was tuned at the $15k default and not re-tuned for the sweep.

### Ablations

Three fleets, same splits. Each row takes one piece out.

| Detector variant | Faults caught | Normal sorties with an alarm | Median time to alarm |
|---|---|---|---|
| **Full model** | 77 % [66, 89] | 4.6 % [2.4, 7.1] | 36 s |
| No LightGBM (predict the training median) | 73 % | 8.4 % | 38 s |
| No per-airframe baseline | 81 % | 10.5 % | 38 s |
| Flat baseline (median, no projection) | 81 % | 8.3 % | 36 s |
| Baseline per sortie instead of per phase | 77 % | **2.9 %** | 38 s |
| CUSUM only, no Shewhart check | 73 % | 3.4 % | 46 s |

| Maintenance policy variant | Failures prevented | False removals | Cost per 100 sorties |
|---|---|---|---|
| **Full policy** | 13 / 15 | 1 | $3.5k |
| One alert level per motor position | 13 / 15 | 1 | $3.5k |
| No trend (act only when the level is crossed) | 13 / 15 | 3 | $3.6k |
| No cost tuning (99.5th percentile level) | 13 / 15 | 63 | $6.8k |

Raw recall and alarm rate move together, so read the two columns as a pair. The LightGBM model halves the false alarms and adds four points of recall. The per-airframe baseline and its projection each roughly halve the false alarms at a cost of four points of recall. The Shewhart check costs a point of alarm rate and buys four points of recall and 10 s. On the maintenance side, the one thing that matters is tuning the alert level on cost; pooling the motors and the trend rule are small.

One result goes against a choice I made earlier: a baseline per sortie beat the per-phase one on these fleets. Per-phase was added to fix one airframe with an off-centre CG, before the baseline was projected forward. I haven't switched the default, because picking it from these numbers would be tuning on the test airframes; it's the first thing I'd re-check on a validation split. The generic models' ablations (centred input or raw) are in [`results/ablations.md`](results/ablations.md).

## How it works

### 1. Simulated fleet (`src/flightline/sim`)

Each sortie is an out-and-back delivery: climb, cruise, descend, hover drop, return. A light physics model produces telemetry at 2 Hz:

- thrust from momentum theory, drag from airspeed, payload and gusty wind
- a LiPo pack with an open-circuit voltage curve, internal resistance and an RC branch, so voltage sags under load and recovers
- per-motor efficiency, ESC heating (first-order thermal model), vibration from rotor imbalance, attitude error
- GPS satellites, HDOP and the EKF innovation test ratio

Airframes differ (mass, CG offset, motor batch) and every sortie has new conditions (payload 0 to 2.5 kg, wind up to 10 m/s, ambient roughly 5 to 40 °C), so "unusual" can't be learned from raw values.

| Fault | Rate | Model | Ends in |
|---|---|---|---|
| Motor bearing wear | 25 % of airframes | efficiency falls over 12 to 25 sorties | motor failure in flight |
| Battery ageing | 20 % of airframes | resistance up, capacity down | brownout under load, emerging from the physics |
| Prop damage | 2.0 % of sorties | one rotor loses up to 12 % efficiency and gains a 1×-rev imbalance | loss of control if severe |
| ESC desync | 0.6 % of sorties | ~1 s stalls on one motor, more frequent over time, until the ESC quits after 1 to 4 min | loss of control |
| GPS spoofing | 2.0 % of sorties | position walked off at 3 to 8 cm/s, slow enough to stay inside the EKF gate for a while | navigation failure (test ratio > 1 for 5 s) |
| GPS jamming | 1.2 % of sorties | satellites drop and HDOP climbs over 40 s | navigation failure |

At most one in-flight event per sortie, so labels are unambiguous. After a hard failure the airframe is repaired and starts a new maintenance epoch. Ground truth lives only in the flights table, never in the telemetry.

### 2. Features (`features.py`)

All features are causal (trailing windows inside one flight). The useful ones are physics ratios that cancel load:

- `cmd_diff{j}`: log of motor j's command relative to the mean of the other three. A worn motor needs more command for the same thrust; payload and wind move all four together and cancel.
- `esc_diff{j}`: the same comparison for ESC temperature rise above ambient.
- `r_apparent_mohm`: apparent pack resistance, (OCV(state of charge) − V) / I. Raw voltage depends on current and charge; resistance is what ageing changes.

### 3. Detector: normal-behaviour model + CUSUM (`detectors/nbm.py`)

Borrowed from wind-turbine condition monitoring: predict what each channel *should* read, then watch the residual.

1. **One LightGBM per channel** (16 channels) predicts the channel from operating context: payload, airspeed, climb rate, ambient temperature, total command, flight phase. Trained on early, fault-free sorties of the training airframes.
2. **Per-airframe, per-phase baseline.** Each residual is compared with what this airframe did in the same phase over its last 5 sorties, projected one sortie ahead with a Theil–Sen line. The projection matters: a flat median lags a slowly wearing motor, and the in-flight detector then alarms on wear that the maintenance side already tracks. Only sorties that have landed are used, and the baseline restarts after a repair.
3. **Standardise** with robust (MAD) scales from the tuning airframes. In-sample residuals of a boosted model are too small and make every new airframe look broken.
4. **Two tests per channel.** A one-sided CUSUM accumulates small persistent shifts (slow GPS drag, a warming ESC). A Shewhart check on a ~2 s EWMA catches steps (prop strike, desync). Each is divided by its 99th-percentile value on normal sorties, so all 16 channels get the same false-alarm share and none dominates.
5. **Alarm** when the worst channel stays above threshold for 2 s. That channel names the suspect part.

### 4. Prognostics (`prognostics.py`)

1. **Health indicator per part per sortie:** steady-flight median residual against the first 6 sorties after the last repair. Motor HI = drift in command ratio + drift in ESC temperature ratio. Battery HI = drift in apparent resistance.
2. **Trend:** EWMA across sorties, then a Theil–Sen slope over the last 6.
3. **Decision:** *ground* if the HI is past the alert level; *schedule* if it's past half the level, the lower edge of the 90 % slope interval is above zero, and the projection crosses within 3 sorties.
4. **Alert level:** the four motors share one level (they're the same part; per-position levels are fit on a quarter of the data). Its multiplier is whichever gives the lowest maintenance cost on the tuning airframes, so the level reflects what a missed failure costs against an unneeded swap.

### 5. Evaluation (`evaluate.py`)

- Split by **airframe**, never by row or sortie.
- Scored per **event**. A fault counts as caught only if the alarm fires between onset and the moment the failure ends the flight; an alarm after the crash isn't a detection. An alarm before onset counts against the detector.
- "Normal" for calibration and scoring excludes sorties within 10 of a failure on the same airframe, so a detector isn't tuned on, or penalised for, wear it's right to notice.
- Every detector gets the same budget on the tuning airframes; the realised rate on test airframes is reported, not assumed.
- `tests/test_leakage.py` checks the leakage rules: features don't change when future samples change, flights don't bleed into each other, splits are disjoint, baselines only use earlier sorties.

## What didn't work, and what changed

| Problem | Fix | Effect |
|---|---|---|
| Motor command differences grew with payload | log ratios against the other three motors | load-invariant |
| Battery voltage residuals were mostly load and charge | apparent internal resistance | battery drift became visible |
| An airframe with an off-centre CG alarmed on every sortie | baseline per flight phase | false alarms on that fleet 12.1 % → 2.5 % |
| CUSUM needed ~30 s to react to a prop strike | Shewhart check on a short EWMA | prop-damage delay 31 s → 2 s |
| First scoring counted alarms after a crash as detections, and calibrated on sorties with worn parts | score only before the failure; calibrate on "normal" as defined above | recall fell from 100 % to 72 %; the first number was flattering |
| Compared only against default autopilot limits | added per-rule tuned limits | the model's lead on raw recall disappeared; it now leads on alarm budget |
| Flat baseline lagged slow wear: 58 % of sorties with a worn part alarmed | Theil–Sen projected baseline | 24 %, and normal-sortie alarms 7.0 % → 3.8 % |
| Separate alert level per motor, fixed percentile | one pooled level, multiplier picked by cost | false part removals 59 → 5 |

## Limits

- **The data is simulated.** Public logs with labelled *progressive* faults are rare; datasets like ALFA cover sudden faults on fixed-wing aircraft. The simulator makes the hard parts real (load-dependent signals, airframe spread, changing conditions, slow wear), but the numbers say how the methods behave on this simulator, not on a real fleet. Every fault here leaves a signature the simulator put there.
- I haven't run the ULog loader below on a real fault; it's tested on synthetic topic tables.
- The budget is set on 6 tuning airframes and overshot on new ones (3.8 % against 2 %, from 0.6 % to 6.4 % across fleets). A real deployment would recalibrate on its own first weeks.
- Packs fail within a few sorties here; real packs vary by chemistry and duty cycle.
- After a non-motor crash the airframe's baseline restarts even if a worn motor stays on, which hides some drift. A real maintenance log would say which parts were changed.

## Running it

```bash
pip install -e ".[app,ulog,dev]"

streamlit run app/dashboard.py        # opens on the bundled sample in demo/
python -m flightline.pipeline         # six fleets, about 30 min on 4 cores
python scripts/ablations.py           # three fleets, about 30 min
python scripts/make_figures.py        # rebuild reports/figures
python scripts/make_demo.py           # refresh demo/ from the latest run
pytest
```

The dashboard has four tabs: fleet status (one row per airframe, worst open item), work orders with the evidence behind each, a sortie replay with alarms, and the model comparison. A sidebar toggle overlays the simulator's ground truth.

### Real PX4 logs

`flightline.io.ulog.load_ulog("flight.ulg", airframe_id="X1")` reads a PX4 `.ulg` and maps `battery_status`, `actuator_outputs` or `actuator_motors` (PWM and DShot), `vehicle_gps_position` or `sensor_gps`, `estimator_status`, `sensor_combined` and `esc_status` onto the same 2 Hz schema. Channels a log lacks are left empty and skipped. Real logs don't carry flight phase, payload or ambient temperature; those have to come from the mission plan and a weather feed. The mapping is one table (`TOPIC_MAP`), so ArduPilot DataFlash logs can be added the same way.

## Layout

```
src/flightline/
  sim/            vehicle physics, fault models, fleet simulation
  features.py     causal, load-invariant features and the per-airframe baseline
  detectors/      autopilot and tuned limits, Isolation Forest, autoencoder, NBM + CUSUM
  evaluate.py     airframe split, event-level scoring, airframe bootstrap
  prognostics.py  health indicators, trend, maintenance policy, cost model
  pipeline.py     end-to-end run across fleets
  io/ulog.py      PX4 log loader
scripts/          ablations, figures, demo sample
app/dashboard.py  Streamlit ops dashboard
tests/
```
