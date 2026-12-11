# flightline

Fault detection and predictive maintenance for a fleet of delivery drones, built from flight telemetry.

A drone operator running dozens of airframes a day has two questions:

1. **During a sortie:** is something going wrong right now, and which part is it?
2. **Between sorties:** which airframe needs which part swapped before it flies again, and how soon?

flightline answers both from the logs the autopilot already records (motor commands, ESC temperatures, vibration, battery voltage and current, GPS quality, attitude error). It is a model of the whole pipeline: a simulated fleet with realistic wear, four detectors compared under the same false-alarm budget, a prognostics layer that turns drift into work orders, a cost model, and a small ops dashboard.

![GPS spoofing replay](reports/figures/gps_spoof_replay.png)

## Results

Three simulated fleets (30 airframes × 40 sorties each). Every model is trained on 15 airframes, tuned on 6 others, and scored on 9 airframes it has never seen. Each detector's alarm threshold is set so that about 2 % of healthy sorties raise any alarm on the tuning airframes; that number is then measured, not assumed, on the test airframes.

**In-flight detection** (67 fault events on test airframes, mean over 3 fleets)

| Detector | Faults detected | Healthy sorties with a false alarm | Median time to alarm | Points to the right part |
|---|---|---|---|---|
| **Normal-behaviour model + CUSUM** | **100 %** | 2.8 % | **1.8 s** | 96 % |
| Autoencoder (window features) | 94 % | 3.9 % | 3.9 s | n/a |
| Fixed limits (PX4/ArduPilot-style) | 79 % | 1.7 % | 24 s | 96 % |
| Isolation Forest (window features) | 9 % | 4.6 % | 7 s | n/a |

Where the difference comes from: fixed limits catch only 30 % of prop damage (vibration rises, but rarely past a fixed line) and see GPS spoofing a median 61 s after it starts. The normal-behaviour model catches all prop damage within 2 s and spoofing at 30 s. The autoencoder is a strong baseline on detection, but its false-alarm rate on new airframes ran up to 5.4 % against the 2 % target, and it can't say which part is failing.

**Maintenance decisions** (13 progressive failures on test airframes: 8 worn motors, 5 ageing packs)

| Policy | Failures prevented | False part removals | Cost per 100 sorties |
|---|---|---|---|
| **Condition-based (this project)** | **12 / 13** | 5 | **$2.2k** |
| Best fixed replacement interval | 8 / 13 | n/a | $14.9k |
| Run to failure | 0 / 13 | 0 | $18.1k |

Worn motors are flagged a median 9 sorties before they would have failed. Battery packs give much less warning (about 2 sorties), because internal resistance climbs fast once a pack starts to go. The one miss is a pack that failed at sortie 11, before its health indicator had a baseline.

<p>
<img src="reports/figures/operating_curves.png" width="49%">
<img src="reports/figures/motor_health.png" width="49%">
</p>

The cost ranking holds whatever an unplanned failure is assumed to cost, from $2k to $50k (figure below). The alert level was tuned at the $15k default and left there for this sweep, so the condition-based line is if anything pessimistic away from $15k.

<img src="reports/figures/cost_sensitivity.png" width="60%">

## How it works

### 1. Simulated fleet (`src/flightline/sim`)

Each sortie is an out-and-back delivery: climb, cruise, descend, hover drop, return. A light physics model produces the telemetry at 2 Hz:

- thrust from momentum theory, drag from airspeed, payload and wind with gusts
- a LiPo pack with an open-circuit voltage curve, internal resistance and an RC branch, so voltage sags under load and recovers
- per-motor efficiency, ESC heating (first-order thermal model), vibration from rotor imbalance, attitude error
- GPS satellites, HDOP and the EKF innovation test ratio

Airframes differ slightly (mass, CG offset, motor batch), and conditions change every sortie (payload 0 to 2.5 kg, wind up to 10 m/s, ambient temperature roughly 5 to 40 °C), so "unusual" can't be learned from raw values alone.

Faults:

| Kind | Fault | Ends in |
|---|---|---|
| progressive | motor bearing wear (grows over 12 to 25 sorties) | motor failure in flight |
| progressive | battery ageing (resistance up, capacity down) | brownout under load, emerging from the physics |
| sudden | prop damage, ESC desync | loss of control if severe |
| sudden | GPS spoofing (slow position drag), GPS jamming | navigation failure |

After any hard failure the airframe is repaired and its maintenance epoch increments. Ground truth lives only in the flights table, never in the telemetry columns.

### 2. Features (`features.py`)

All features are causal (trailing windows inside one flight). The useful ones are physics ratios that cancel out load:

- `cmd_diff{j}`: log of motor j's command relative to the mean of the other three. A worn motor needs more command for the same thrust; payload and wind move all four together and cancel.
- `esc_diff{j}`: the same comparison for ESC temperature rise above ambient.
- `r_apparent_mohm`: apparent pack resistance, (OCV(state of charge) − V) / I. Raw voltage depends on current and charge; resistance is what ageing actually changes.

### 3. Detector: normal-behaviour model + CUSUM (`detectors/nbm.py`)

The idea comes from aircraft fault detection and wind-turbine monitoring: predict what each channel *should* read, then watch the residual.

1. **One LightGBM per channel** (16 channels) predicts the channel from the operating context: payload, airspeed, climb rate, ambient temperature, total motor command, flight phase. Trained only on early, incident-free sorties of the training airframes.
2. **Per-airframe, per-phase baseline.** Each residual is measured against the median residual of the same airframe's previous 5 sorties in the same flight phase. This removes airframe-to-airframe differences, and only uses sorties that have already landed. After a repair the baseline starts over.
3. **Standardise** with residual scales measured on the tuning airframes (in-sample residuals of a boosted model are too small and make every new airframe look broken).
4. **Two tests per channel.** A one-sided CUSUM accumulates small persistent shifts (slow GPS drag, a warming ESC). A Shewhart check on a short EWMA (about 2 s) catches large steps immediately (prop strike, desync). Each is divided by its 99th-percentile healthy value, so all 16 channels have the same false-alarm chance and none dominates.
5. **Alarm** when the maximum over channels stays above threshold for 2 s. The channel that fired names the suspect part.

### 4. Prognostics (`prognostics.py`)

1. **Health indicator per part per sortie:** the steady-flight median residual compared with the first 6 sorties after the last repair. Motor HI = upward drift in command ratio + upward drift in ESC temperature ratio. Battery HI = drift in apparent resistance.
2. **Trend:** EWMA across sorties, then a Theil–Sen slope over the last 6 sorties (robust to a single odd sortie).
3. **Decision:** *ground* if the HI is above the alert level; *schedule* if it is past half the level, the lower edge of the 90 % slope interval is above zero, and the projection crosses the level within 3 sorties.
4. **Alert level:** the four motors share one level (they are the same part; one level per position would be fit on a quarter of the data). Its multiplier is the one with the lowest maintenance cost on the tuning airframes, so the level reflects what a missed failure costs compared with an unneeded swap, not just a percentile.

### 5. Evaluation (`evaluate.py`)

- Split by **airframe**, never by row or sortie, so no test vehicle is seen during training or tuning.
- Metrics are per **event**, not per sample: an event counts as detected if an alarm fires between onset and the end of the log; an alarm before onset is a false alarm. Reported with delay, lead time before failure, and component isolation accuracy.
- Every detector gets the same false-alarm budget, chosen on the tuning airframes; the realised rate is reported separately.
- Bootstrap confidence intervals per seed (in `results/metrics.json`), and three independent fleets.
- `tests/test_leakage.py` checks the leakage rules directly: features don't change when future samples change, flights don't bleed into each other, splits are disjoint, baselines only use earlier sorties.

## What didn't work, and what changed

| Problem | Fix | Effect |
|---|---|---|
| Motor command differences grew with payload | log ratios against the other three motors | load-invariant |
| Battery voltage residuals were mostly load and charge | apparent internal resistance | battery drift became visible |
| One airframe with an off-centre CG alarmed on every sortie | baseline per flight phase instead of per sortie | false alarms on that fleet 12.1 % → 2.5 % |
| CUSUM needed ~30 s to react to a prop strike | add a Shewhart check on a short EWMA | prop-damage delay 31 s → 2 s |
| Separate alert level per motor, fixed percentile | one pooled level, multiplier picked by cost | false part removals 59 → 5 over 3 fleets |

## Limits

- **The data is simulated.** Public flight logs with labelled, *progressive* faults (the kind predictive maintenance needs) are rare; datasets like ALFA cover sudden faults on fixed-wing aircraft. The simulator is built so that the hard parts are real (load-dependent signals, airframe spread, condition changes, slow wear) but the numbers above say how the method behaves on this simulator, not on a real fleet.
- The 2 % false-alarm budget is set on 6 tuning airframes and came out at 2.4 to 3.3 % on test airframes. A real deployment would recalibrate on its own first weeks of flights.
- Battery failures develop in a few sorties here; real packs vary a lot by chemistry and duty cycle.
- After a non-motor crash, the airframe's baseline restarts even if a worn motor stays on, which hides some of that motor's drift. A real maintenance log would say which parts were changed.

## Running it

```bash
pip install -e ".[app,ulog,dev]"

streamlit run app/dashboard.py              # opens on the bundled sample in demo/
python -m flightline.pipeline               # full 3-fleet run, about 10 min on a laptop
python scripts/make_figures.py              # rebuild reports/figures
python scripts/make_demo.py                 # refresh demo/ from the latest run
pytest                                      # 27 tests
```

The dashboard has four tabs: fleet status (one row per airframe, worst open item), maintenance work orders with the evidence behind each, a sortie replay with both detectors' alarms, and the model comparison. A sidebar toggle overlays the simulator's ground truth for checking alerts against what actually happened.

### Real PX4 logs

`flightline.io.ulog.load_ulog("flight.ulg")` reads a PX4 `.ulg` file and maps the standard topics (`battery_status`, `actuator_outputs`, `vehicle_gps_position`, `estimator_status`, `sensor_combined`, `esc_status`) onto the same 2 Hz schema, so the detectors can score real flights. Channels a log doesn't have are left empty and skipped. The topic mapping is one table (`TOPIC_MAP`), so ArduPilot DataFlash logs can be added the same way. It is tested on synthetic topic tables; I haven't validated it against a labelled real fault.

## Layout

```
src/flightline/
  sim/            vehicle physics, fault models, fleet simulation
  features.py     causal, load-invariant features
  detectors/      fixed limits, Isolation Forest, autoencoder, NBM + CUSUM
  evaluate.py     airframe split, event-level metrics, bootstrap
  prognostics.py  health indicators, trend, maintenance policy, cost model
  pipeline.py     end-to-end run across seeds
  io/ulog.py      PX4 log loader
app/dashboard.py  Streamlit ops dashboard
scripts/          figures and demo sample
tests/            simulator, leakage, detection, prognostics, loader, dashboard
```
