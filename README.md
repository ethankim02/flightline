# flightline

Fault detection and predictive maintenance for a fleet of delivery drones, from the telemetry the autopilot already logs.

An operator running a few dozen airframes a day has two questions:

1. **In flight:** is something going wrong right now, and which part is it?
2. **Between sorties:** which airframe needs which part swapped before it flies again?

flightline answers both from motor commands, ESC temperatures, vibration, battery voltage and current, GPS quality and attitude error. It covers the whole loop: a simulated fleet with realistic wear, six detectors held to the same alarm budget, a maintenance policy that turns slow drift into work orders, a cost model, and a small ops dashboard.

The short version of the results: **for in-flight alarms, a set of autopilot-style rules with per-rule levels beat every learned model I tried**, including the one this project was built around. The learned model earns its place on the maintenance side, where it prevents 22 of 27 wear failures at about a third of the cost of a fixed replacement schedule.

![Detection at equal alarm rates](reports/figures/operating_curves.png)

## Results

Each fleet is 30 airframes × 40 sorties. Models are trained on 15 airframes, their alarm levels are set on 6 others, and they are scored on the 9 they have never seen. Intervals are 95 % bootstrap intervals that resample whole airframes, since sorties on one airframe are not independent.

**Development and holdout.** Every setting in this repo (detector parameters, alarm levels, which variants to keep) was chosen on six development fleets, seeds 7, 11, 23, 42, 101 and 2024. The numbers below come from six new fleets, seeds 1001 to 1006, which were simulated once, after the configuration was frozen in commit `b7b7c59`. The development numbers are in [`results/dev/metrics.json`](results/dev/metrics.json); they tell the same story, with every detector a few points better.

All tables are printed by `python scripts/report_tables.py` from `results/metrics.json`.

### In-flight detection

89 in-flight faults on the test airframes: 27 prop damage, 12 ESC desync, 29 GPS spoofing, 21 GPS jamming. A fault counts as caught only if an alarm fires between its onset and the moment it ends the flight.

A **normal sortie** has no fault of any kind and no part within 10 sorties of failing. That is the same definition used to set the alarm levels, so the second column is measured on the same kind of sortie the budget was set on.

#### At equal alarm rates

The fair comparison sets every detector's level so that the same share of normal test sorties alarm, then counts faults caught. Each seed gives a step function (one step per normal sortie), so these are operating points a detector can actually reach, averaged over the six fleets. The interval is shown for the 2 % column.

| Faults caught when this share of normal sorties alarm | 0.5 % | 2 % | 5 % | 10 % |
|---|---|---|---|---|
| **Tuned limits** | **93 %** | **93 %** [84, 98] | **94 %** | **94 %** |
| Autoencoder (window features) | 62 % | 79 % [67, 88] | 88 % | 92 % |
| Default limits (PX4 / ArduPilot values) | 70 % | 73 % [62, 83] | 73 % | 80 % |
| Normal-behaviour model + CUSUM | 49 % | 70 % [54, 81] | 80 % | 85 % |
| Isolation Forest (window features) | 7 % | 9 % [4, 17] | 11 % | 12 % |

The tuned limits are the same nine autopilot checks (vibration, HDOP, EKF test ratio, attitude error, motor saturation, ESC temperature, cell voltage), each divided by its median per-sortie peak on normal calibration sorties so that they share one scale. That one step takes the rules from 73 % to 93 %. At the 2 % rate they are first or tied for first on all six fleets.

#### At the levels set on the calibration airframes

Equal-rate numbers move the threshold on the test airframes, which a real operator can't do. This is what happens when each level is set to give 2 % alarms on the calibration airframes and then left alone:

| Detector | Faults caught | Normal sorties with an alarm | Median time to alarm | Names the subsystem |
|---|---|---|---|---|
| Default limits, as shipped (alarm at 1.0, no calibration) | 74 % [65, 84] | 5.9 % [4.4, 7.4] | 33 s | 97 % |
| Default limits, rescaled (one shared level, 1.0 to 1.35) | 61 % [52, 71] | 0.5 % [0.1, 0.9] | 38 s | 98 % |
| Tuned limits | 58 % [45, 71] | 0.2 % [0.0, 0.5] | 35 s | 100 % |
| Isolation Forest | 11 % [6, 17] | 2.2 % [1.2, 3.5] | 93 s | n/a |
| Autoencoder | 55 % [42, 69] | 0.8 % [0.3, 1.5] | 37 s | n/a |
| **Normal-behaviour model + CUSUM** | **64 %** [51, 76] | 2.2 % [1.3, 3.0] | 30 s | 98 %, right motor 88 % |

The rules and the autoencoder land far below their 2 % budget and give up recall for it; the model and the Isolation Forest land close to it. The cause is in the calibration data. An operator can only exclude sorties with a logged incident, so the "normal" calibration sorties include faults nobody noticed: GPS spoofing that never pushed the EKF over its limit, a nicked prop that didn't crash. With about 150 calibration sorties, the 2 % level is set by the top three, and those are often exactly these unlogged faults. In one development fleet, four of the five highest-scoring calibration sorties for the tuned rules were unlogged GPS spoofing or jamming. The rules react to GPS faults most sharply, so their level is pushed up the most, and on two holdout fleets they caught 25 % and 45 % at their calibrated level against 90 % and 100 % at an equal rate. The autoencoder had the same failure on one fleet (6 % against 59 %).

So the levels don't carry over well from six calibration airframes, for any method. The fix I'd make in practice is cheap: before freezing a level, have someone look at the handful of calibration sorties that set it. That's a review of three or four replays, not a labelling project. I haven't built it, because I'd be designing it after seeing the holdout.

<p>
<img src="reports/figures/delay_by_event.png" width="49%">
<img src="reports/figures/gps_spoof_replay.png" width="49%">
</p>

| Caught at the calibrated level | n | Tuned limits | Autoencoder | NBM + CUSUM |
|---|---|---|---|---|
| Prop damage | 27 | **78 %** | 26 % | 41 % |
| ESC desync | 12 | 58 % | **100 %** | 75 % |
| GPS spoofing | 29 | 48 % | **69 %** | 66 % |
| GPS jamming | 21 | 48 % | 48 % | **86 %** |

What this says:

- **Ship the tuned rules first.** They rank faults best, they are explainable line by line, and they need a month of normal logs, not a model. Prop damage, the most common in-flight fault, is where they are strongest: a nicked prop is a vibration spike, and a vibration limit is the right tool for it.
- **The normal-behaviour model is not the better alarm.** It has the highest recall of the detectors that keep to the budget at their calibrated levels, but at equal rates it is behind the rules and the autoencoder. Two things it does that they don't: it names the right one of four motors 88 % of the time, and it alarms less on sorties flown with a worn part (29 % of them against 35 % for the rules and 62 % for the autoencoder), because its per-airframe baseline follows slow wear and leaves that to the maintenance side.
- **That design has a cost.** Because the baseline follows wear, when the model does alarm on a worn part that fails in flight, it is a median 2 s ahead; the rules, when they alarm, are about 4 minutes ahead. Each warns on a bit over half of these failures. It's the maintenance policy that is supposed to catch those, and it does for 22 of 27; five worn parts reached failure with neither the policy nor the model's in-flight alarm catching them in time.
- **I tried combining them.** Taking the larger of the rules' and the model's normalised scores caught 90 % at 2 % on three development fleets, against 94 % for the rules alone: the faults the model catches, the rules mostly catch too, and sharing the budget costs the rules more than the model adds. It's in the ablations, not the main table.
- **The Isolation Forest isn't competitive.** It scores anything unusual, and wind is the most unusual thing in the data.

**What an alarm does.** At these rates an alarm is an operator alert: hold, look at the replay, decide whether to bring the aircraft home. If 2 % of sorties had a real in-flight fault, a bit over a third of the model's alarms at its calibrated level would be real (86 % for the tuned rules, which alarm far less often). An automatic return would need a stricter tier; at 0.5 % on the calibration airframes the model keeps 20 % of faults (`recall_strict` in `results/metrics.json`).

### Maintenance decisions

27 wear failures on the test airframes (worn motors and ageing packs). The health indicators come from the normal-behaviour model's residuals.

| Policy | Failures prevented | Parts swapped that would not have failed | Cost per 100 sorties |
|---|---|---|---|
| **Condition-based (this project)** | **22 / 27** | **8** | **$4.3k** [1.5, 7.2] |
| Best fixed replacement interval | 15 / 27 | 66 of 81 swaps | $12.2k [8.2, 16.4] |
| Run to failure | 0 / 27 | 0 | $18.8k [12.5, 25.0] |

The fixed interval is picked per fleet on the training airframes from a grid (every 10 to 30 sorties, or never). It came out at motors every 20 or 25 sorties, and packs never on five fleets and every 10 sorties on one. A fixed interval prevents failures by swapping a lot of good parts: 66 of its 81 swaps were parts that would not have failed. Against it the condition-based policy saves $5.1k to $11.3k per 100 sorties (95 % interval).

Worn motors are flagged a median 12 sorties before they would have failed. Packs give much less warning, a median 3 sorties, because resistance climbs fast once a pack starts to go. Every removal is charged at the part's price whether or not the part was bad.

<p>
<img src="reports/figures/motor_health.png" width="49%">
<img src="reports/figures/cost_sensitivity.png" width="49%">
</p>

The ranking holds for any cost of an unplanned failure from $2k to $50k (right). The alert level was tuned at the $15k default and not re-tuned for the sweep.

### Ablations

Three development fleets (seeds 7, 11, 23), same splits. Each row takes one piece out. "Recall at 2 %" sets every row to the same alarm rate on normal test sorties, so it compares ranking; the worn-part column is the share of sorties flown on a part within 10 sorties of failing that raised an in-flight alarm. Full table with intervals: [`results/ablations.md`](results/ablations.md).

| Variant | Faults caught at its calibrated level | Normal sorties with an alarm | Recall at 2 % | Alarms on worn-part sorties |
|---|---|---|---|---|
| **Normal-behaviour model, full** | 77 % | 1.7 % | 81 % | 29 % |
| no LightGBM (predict a constant) | 73 % | 3.5 % | 75 % | 50 % |
| no per-airframe baseline | 81 % | 3.9 % | 86 % | 75 % |
| flat baseline (median, no projection) | 81 % | 0.9 % | **88 %** | 73 % |
| baseline per sortie instead of per phase | 77 % | 1.3 % | 82 % | **15 %** |
| CUSUM only, no Shewhart check | 73 % | 1.7 % | 77 % | 18 % |
| **Tuned limits, as in the main table** | 71 % | 0.0 % | **92 %** | 33 % |
| tuned limits, budget split evenly across rules | 77 % | 1.8 % | 79 % | 57 % |
| tuned limits + model, larger of the two scores | 79 % | 0.9 % | 88 % | 37 % |

| Maintenance policy variant | Failures prevented | False removals | Cost per 100 sorties |
|---|---|---|---|
| **Full policy** | 13 / 15 | 1 | $3.5k |
| One alert level per motor position | 13 / 15 | 1 | $3.5k |
| No trend (act only when the level is crossed) | 13 / 15 | 3 | $3.6k |
| No cost tuning (99.5th percentile level) | 13 / 15 | 63 | $6.8k |

What the detector rows show is a trade, not a free win:

- **The per-airframe baseline and its projection cost in-flight recall on purpose.** Without them the model catches 5 to 7 points more at 2 %, but it also alarms on three quarters of the sorties flown on a part that is wearing out. Those alarms are true in a sense, but the operator can't act on them mid-flight, and the maintenance policy already has them. The baseline hands slow wear to the maintenance side; the cost is the 2 s warning on end-of-life failures noted above.
- **LightGBM is worth having**: 6 points of recall and the worn-part alarms drop from 50 % to 29 %.
- **The Shewhart check** buys 4 points and 10 s, at the price of more alarms on worn parts.
- **A baseline per sortie looks slightly better than per phase on both counts** on these fleets. Per-phase was added early to fix one airframe with an off-centre CG, before the baseline was projected. I only reran this ablation after the configuration was frozen and the holdout had been run, so I've left the default alone; switching it now would need a fresh holdout to report honestly.
- **Combining rules and model** doesn't beat the rules alone, and **splitting the rules' budget evenly** costs 13 points.

On the maintenance side the one thing that matters is tuning the alert level on cost; pooling the motors and the trend rule are small. The ablations of the generic models (Isolation Forest without centring, autoencoder with centring) are in the full table; both are worse than the versions in the main table.

### Real flights (CrazyPAD)

The fleet results above are simulated. To check the signal the model leans on against real hardware, `scripts/crazypad.py` runs it on [CrazyPAD](https://github.com/AerialRoboticsUUST/CrazyPAD) (Masalimov et al., *Data* 2024, MIT licence). The dataset holds <!--n:real.flights-->222<!--/n--> short scripted flights of two Crazyflie 2.1 quadrotors (E8, E9) with normal propellers and with known defects. The signal is the motor command ratio: one motor's log command against the mean of the other three, which does not change with load. Each flight is scored against the airframe's normal flights, leaving that flight out. A flight alarms when a motor runs more than 4 normal-flight spreads above its reference. The level was fixed in advance; nothing is trained on the defect flights.

<!-- table:real -->
| Condition (CrazyPAD, real flights) | Flights | Alarmed at 4 spreads | Separation from normal flights (AUC) |
|---|---|---|---|
| Normal propellers | 12 | 0 | |
| Propeller cut shorter | 171 | 53 | 0.88 |
| Mass taped next to a motor | 12 | 6 | 0.91 |
| Mass hung on a 63 cm string | 12 | 0 | 0.62 |
| Tape stuck on a blade | 15 | 0 | 0.33 |
<!-- /table -->

- **No false alarms, and the right motor named.** None of the <!--n:real.normal-->12<!--/n--> normal flights alarm; the largest normal deviation is <!--n:real.normal_zmax-->2.5<!--/n--> spreads. Of the alarmed cut-propeller flights, <!--n:real.named-->52 of 53<!--/n--> name the motor that was actually cut.
- **The ratio grows with the damage, more clearly on one airframe.** On motor 3, rank correlation with millimetres removed is <!--n:real.rho_E8-->0.94<!--/n--> on E8 and <!--n:real.rho_E9-->0.60<!--/n--> on E9. E8 alarms on every flight from <!--n:real.smallest_E8-->3.5 mm<!--/n--> of cut upward. E9 never reaches that point (smallest cut always caught: <!--n:real.smallest_E9-->none<!--/n-->):

<!-- table:real-cuts -->
| mm removed from motor 3's propeller | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5 | 5.5 | 6 | 6.5 | 7 | 7.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E8 | 0/3 | 0/6 | 0/3 | 0/6 | 0/3 | 3/6 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E9 |  | 0/6 | 0/3 | 0/3 | 0/3 | 3/6 | 1/3 | 0/6 |  |  |  |  |  |  |  |  |
<!-- /table -->

- **Where it misses, and why.** When motors 1 and 2 are both cut, they pull each other's reference along. The one-sided rule alarms on only <!--n:real.pair_alarms-->15<!--/n--> of those <!--n:real.pair_flights-->81<!--/n--> flights, because the intact motors now run *below* their reference. A two-sided version catches <!--n:real.pair_alarms_two_sided-->77<!--/n--> of them, and <!--n:real.two_sided_cut_alarms-->115<!--/n--> cut flights in all, still with <!--n:real.two_sided_normal_alarms-->0<!--/n--> normal alarms. Tape and a hanging mass do not shift the steady-flight command balance, so this signal cannot see them.
- **The simulator borrows from these flights.** The within-airframe spread of the ratio on normal flights (<!--n:real.sd_range-->2.3 to 3.3 %<!--/n-->) sets the per-sortie spread of the motor split in the simulator.

These are 26-second indoor flights on 27 g airframes, so they test the signal, not the fleet pipeline: there is no wear over time, no payload and no wind. Per-flight scores are in `results/real/crazypad_flights.csv`.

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

### 3. Rule baselines (`detectors/threshold.py`)

Nine checks with PX4 / ArduPilot default levels; the score is the worst value-to-limit ratio.

- **As shipped:** alarm when any ratio passes 1. No calibration, so it is the one row whose alarm rate isn't set by the budget.
- **Rescaled:** the same score with one shared alarm level set on the calibration airframes, like every other detector. The level lands between 1.0 and 1.35, so this is no longer what the autopilot ships.
- **Tuned:** each ratio is first divided by its median per-sortie peak on normal calibration sorties, then one shared level is set. On the development fleets, the median and the 90th percentile gave the same recall; the 99th percentile was worse, and so was giving each rule an equal share of the budget, which spends as much of it on a rule that never fires as on one that fires every sortie.

### 4. Detector: normal-behaviour model + CUSUM (`detectors/nbm.py`)

Borrowed from wind-turbine condition monitoring: predict what each channel *should* read, then watch the residual.

1. **One LightGBM per channel** (16 channels) predicts the channel from operating context: payload, airspeed, climb rate, ambient temperature, total command, flight phase. Trained on early, fault-free sorties of the training airframes.
2. **Per-airframe, per-phase baseline.** Each residual is compared with what this airframe did in the same phase over its last 5 sorties, projected one sortie ahead with a Theil–Sen line. The projection matters: a flat median lags a slowly wearing motor, and the in-flight detector then alarms on wear that the maintenance side already tracks. Only sorties that have landed are used, and the baseline restarts after a repair.
3. **Standardise** with robust (MAD) scales from the tuning airframes. In-sample residuals of a boosted model are too small and make every new airframe look broken.
4. **Two tests per channel.** A one-sided CUSUM accumulates small persistent shifts (slow GPS drag, a warming ESC). A Shewhart check on a ~2 s EWMA catches steps (prop strike, desync). Each is divided by its 99th-percentile value on normal sorties, so all 16 channels get the same false-alarm share and none dominates.
5. **Alarm** when the worst channel stays above threshold for 2 s. That channel names the suspect part.

### 5. Prognostics (`prognostics.py`)

1. **Health indicator per part per sortie:** steady-flight median residual against the first 6 sorties after the last repair. Motor HI = drift in command ratio + drift in ESC temperature ratio. Battery HI = drift in apparent resistance.
2. **Trend:** EWMA across sorties, then a Theil–Sen slope over the last 6.
3. **Decision:** *ground* if the HI is past the alert level; *schedule* if it's past half the level, the lower edge of the 90 % slope interval is above zero, and the projection crosses within 3 sorties.
4. **Alert level:** the four motors share one level (they're the same part; per-position levels are fit on a quarter of the data). Its multiplier is whichever gives the lowest maintenance cost on the tuning airframes, so the level reflects what a missed failure costs against an unneeded swap.

### 6. Evaluation (`evaluate.py`)

- Split by **airframe**, never by row or sortie.
- Scored per **event**. A fault counts as caught only if the alarm fires between onset and the moment the failure ends the flight; an alarm after the crash isn't a detection. An alarm before onset counts against the detector.
- "Normal" excludes sorties within 10 of a failure on the same airframe, so a detector isn't tuned on, or penalised for, wear it's right to notice. For **calibration** that's all an operator can know, so unlogged faults stay in. For **scoring**, normal also means no fault of any kind. `results/metrics.json` also reports the rate on every no-fault sortie and on healthy parts only.
- Every detector gets the same budget on the calibration airframes; the realised rate on test airframes is reported, not assumed. Recall at equal rates is reported separately and labelled as moving the threshold on the test set.
- Settings are chosen on development fleets only; the holdout fleets are run once (see Results).
- `tests/test_leakage.py` checks the leakage rules: features don't change when future samples change, flights don't bleed into each other, splits are disjoint, baselines only use earlier sorties.

## What didn't work, and what changed

| Problem | Fix | Effect |
|---|---|---|
| Motor command differences grew with payload | log ratios against the other three motors | load-invariant |
| Battery voltage residuals were mostly load and charge | apparent internal resistance | battery drift became visible |
| An airframe with an off-centre CG alarmed on every sortie | baseline per flight phase | false alarms on that fleet 12.1 % → 2.5 % |
| CUSUM needed ~30 s to react to a prop strike | Shewhart check on a short EWMA | prop-damage delay 31 s → 2 s |
| First scoring counted alarms after a crash as detections | score only before the failure | recall fell from 100 % to 72 %; the first number was flattering |
| Compared only against default autopilot limits | added per-rule tuned limits | the model went from "best" to "second on alarms, first on maintenance" |
| Tuned limits split the budget evenly across rules | scale each rule by its median normal peak | rules at 2 % alarms 83 % → 94 % (dev) |
| Alarm rate was counted on every no-fault sortie, but the level was set on sorties without worn parts | count both on the same definition, report the others separately | the model's apparent lead at equal rates disappeared |
| Every number came from the fleets the settings were tuned on | froze the configuration, ran six new fleets once | same ranking at equal rates; at the calibrated levels the rules, the model and the autoencoder lost 9 to 17 points |
| Flat baseline lagged slow wear | Theil–Sen projected baseline | alarms on worn-part sorties 58 % → 24 % (dev) |
| Separate alert level per motor, fixed percentile | one pooled level, multiplier picked by cost | false part removals 59 → 5 (dev) |
| Isolation Forest and autoencoder on centred features | autoencoder on raw window features | autoencoder 48 % → 72 % recall (dev) |

## Limits

- **The fleet data is simulated.** The real-flight check above tests only the motor-ratio signal, on short indoor flights. Public logs with labelled *progressive* faults are rare; datasets like ALFA cover sudden faults on fixed-wing aircraft. The simulator makes the hard parts real (load-dependent signals, airframe spread, changing conditions, slow wear, faults nobody logs), but the numbers say how the methods behave on this simulator, not on a real fleet. Every fault here leaves a signature the simulator put there, and the rules win partly because the simulated GPS and vibration faults show up in exactly the channels the rules watch.
- Six calibration airframes are too few to set a 2 % level reliably (see above). A real deployment would recalibrate on its own first weeks and review the sorties that set the level.
- The autoencoder doesn't converge within its iteration cap on some fleets; on one holdout fleet that cost it almost all its recall at the calibrated level.
- I haven't run the ULog loader below on a real fault; it's tested on synthetic topic tables.
- Packs fail within a few sorties here; real packs vary by chemistry and duty cycle.
- After a non-motor crash the airframe's baseline restarts even if a worn motor stays on, which hides some drift. A real maintenance log would say which parts were changed.

## Running it

```bash
pip install -e ".[app,ulog,dev]"

streamlit run app/dashboard.py        # opens on the bundled sample in demo/
python -m flightline.pipeline         # six holdout fleets, about 30 min on 4 cores
python -m flightline.pipeline --dev   # the six development fleets
python scripts/ablations.py           # three development fleets, one piece removed at a time
python scripts/report_tables.py       # the README tables, from results/metrics.json
python scripts/make_figures.py        # rebuild reports/figures
python scripts/make_demo.py           # refresh demo/ from the latest run
pytest
```

Run the long jobs one at a time. LightGBM and the autoencoder each use every core, and two of them at once slowed one step from 48 s to 20 minutes.

The dashboard has four tabs: fleet status (one row per airframe, worst open item), work orders with the evidence behind each, a sortie replay with the model's and the tuned rules' alarms, and the model comparison. A sidebar toggle overlays the simulator's ground truth.

### Real PX4 logs

`flightline.io.ulog.load_ulog("flight.ulg", airframe_id="X1")` reads a PX4 `.ulg` and maps `battery_status`, `actuator_outputs` or `actuator_motors` (PWM and DShot), `vehicle_gps_position` or `sensor_gps`, `estimator_status`, `sensor_combined` and `esc_status` onto the same 2 Hz schema. Channels a log lacks are left empty and skipped. Real logs don't carry flight phase, payload or ambient temperature; those have to come from the mission plan and a weather feed. The mapping is one table (`TOPIC_MAP`), so ArduPilot DataFlash logs can be added the same way.

## Layout

```
src/flightline/
  sim/            vehicle physics, fault models, fleet simulation
  features.py     causal, load-invariant features and the per-airframe baseline
  detectors/      default and tuned limits, Isolation Forest, autoencoder, NBM + CUSUM, rules + NBM
  evaluate.py     airframe split, event-level scoring, airframe bootstrap
  prognostics.py  health indicators, trend, maintenance policy, cost model
  pipeline.py     end-to-end run, development or holdout fleets
  io/ulog.py      PX4 log loader
scripts/          ablations, figures, demo sample
app/dashboard.py  Streamlit ops dashboard
tests/
```
