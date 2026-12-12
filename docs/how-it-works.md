# How it works

The details behind the [README](../README.md): the simulator, the features, the detectors, the calibration and the evaluation.

## Simulated fleet (`sim/`)

Each sortie is an out-and-back delivery (climb, cruise, descend, hover drop, return) logged at 2 Hz, the rate a fleet's telemetry link sends home, not the autopilot's own fault-detection rate. A light physics model gives thrust from momentum theory, drag, gusty wind, a LiPo pack with internal resistance and an RC branch, per-motor efficiency, ESC heating, vibration, attitude error, GPS satellites, HDOP, the EKF innovation test ratio and the receiver's jamming indicator. Airframes differ (mass, CG offset, motor batch), and every sortie has its own payload (0 to 2.5 kg), wind (up to 10 m/s) and temperature. Where the payload sits and how the props went back on change from sortie to sortie too, and that spread is sized from the real flights: on CrazyPAD a healthy airframe's command ratio moves by <!--n:real.sd_range-->2.3 to 3.3 %<!--/n--> from flight to flight. The first version of the simulator moved it by 0.07 %, which made every command-based detector look far better than it could be; it now moves by about 2.4 % (`tests/test_simulator.py` holds it between 1.5 and 4 %). A 30 g toy with brushed motors and press-fit props is probably noisier than a brushless delivery airframe with bolted props, so this errs on the pessimistic side for the command-based detectors.

| Fault | Rate set in the simulator | What happens |
|---|---|---|
| Motor bearing wear | onset by motor age, Weibull (shape 3, scale 95 sorties) | efficiency falls over 12 to 23 sorties, then the motor fails in flight |
| Pack ageing | onset by pack cycles, Weibull (shape 3, scale 85) | resistance up, capacity down, until the pack browns out under load |
| Prop damage | 2 % of sorties | one rotor loses efficiency and gains a 1×-rev imbalance; a bad chip ends with the blade letting go |
| ESC desync | 0.6 % | ~1 s stalls on one motor, more often over time, until the ESC quits |
| GPS spoofing | 2 % | position walked off at 2.5 to 8 cm/s, slow enough to stay inside the EKF gate for a while |
| GPS jamming | 1.2 % | satellites drop and HDOP climbs; a deep one loses the fix (under 4 satellites for 5 s) |

These rates are **enriched**: the four rates add up to 5.8 % of sorties, against well under 0.1 % in a real fleet, so that 30 airframes see enough of each to measure. Precision is therefore also reported at realistic prevalences. Fewer happen than are set: an onset is drawn between 90 and 600 s into the sortie and dropped if the sortie has already landed, and a sortie keeps only its first event. On the holdout's <!--n:sim.test_sorties-->2,160<!--/n--> test sorties <!--n:sim.all_events_share-->3.9 %<!--/n--> have an in-flight fault (the README's by-fault table gives each kind), and they lean towards longer sorties. Parts in service when the record starts have a random age; a failed part is replaced with a new one. Ground truth lives only in the flights table, never in the telemetry.

## Features (`features.py`)

All causal (trailing windows inside one flight). The useful ones are ratios that cancel load: each motor's command and ESC temperature rise against the other three (`cmd_diff`, `esc_diff`; the same `cmd_diff` scored on the real flights in the README), and the pack's apparent internal resistance, (OCV(state of charge) − V) / I, which is what ageing changes.

## Detectors (`detectors/`)

- **Fixed limits**: nine autopilot-style checks (vibration, HDOP, EKF test ratio, attitude error, motor saturation, ESC temperature, cell voltage, ...), each with its source in the code; several are typical values rather than a published default. *As set* alarms when any check passes its limit; *rescaled* sets one shared level on the calibration airframes.
- **Tuned limits**: each check divided by its median per-sortie peak on normal calibration sorties, then one shared level. The GPS test ratio may never be set above 1.0, the EKF's own reject gate.
- **Isolation Forest** and **autoencoder** on window features.
- **Normal-behaviour model + CUSUM** (from wind-turbine condition monitoring): one LightGBM per channel predicts what the channel should read from payload, airspeed, climb rate, temperature, total command and phase; each residual is compared with what this airframe did over its last sorties (Theil–Sen projection, so slow wear isn't flagged in flight); robust scaling; a one-sided CUSUM for slow shifts and a Shewhart check on a short EWMA for steps. The worst channel names the subsystem. When that is the propulsion group (vibration or attitude), the motor is the one whose command ratio has stepped up most within the flight: its last 20 s against its mean up to a minute earlier. On development fleet 7 the airframe-baseline channel scores named 1 of 5 such motors right, the within-flight step 5 of 5.

## Calibration with a replay review (`pipeline.py`)

Every detector's level is set for a 2 % alarm budget on six calibration airframes. Before the level is frozen, the ten highest-scoring "normal" calibration sorties are replayed and any with an in-flight event is dropped, then the level is set again. That's what a reviewer would do with ten replays; it doesn't need labels for the other sorties.

## Maintenance (`prognostics.py`)

Motor health is the drift of the command and ESC-temperature ratios since the motor was fitted, smoothed with an EWMA and trended with Theil–Sen; a motor is pulled when it crosses an alert level. The level starts at a high percentile of the indicator on normal calibration sorties and is then tuned on cost on the same calibration airframes; the age schedules and the charger level are tuned on the training airframes. Packs are retired on the charger's internal-resistance reading, which a charger measures anyway. Every policy is scored by one rule (`score_removals`): a part removed between its installation and its failure flight prevents that failure, and every removal is charged whether the part was bad or not. The replay is open loop: after a removal the telemetry still shows the old part, because the fleet was simulated once without any policy. Flags on a part that's already out are ignored, a new motor's indicator waits out its reference window, and a pulled part can't change what happens to the rest of the airframe. A closed-loop simulation, where the policy's swaps feed back into the flights, would be the stricter test.

## Evaluation (`evaluate.py`)

- Split by airframe (15 train, 6 calibration, 9 test per fleet), never by sortie. Intervals are bootstrap intervals over airframes.
- A fault counts as caught only if an alarm fires between onset and the moment it ends the flight. An end-of-life failure counts as warned only with at least 10 s of lead.
- A **normal sortie** has no fault of any kind and isn't among the 10 sorties before a logged incident on its airframe: a part failing (a motor failure or a pack brownout), or a fault that ended a flight. An operator's post-incident review would set those aside too.
- Settings were chosen on six development fleets (seeds 7, 11, 23, 42, 101, 2024). An earlier holdout (1001 to 1006) was retired when the simulator changed, because I had already seen it.
- The current holdout (2001 to 2006) has been scored twice. The first run, with an older rule for naming the motor, named it in 2 of 28 propeller and ESC faults. I then changed that rule on development fleet 7 and reran the holdout. Detection, delays and costs are the same in both runs; the motor-naming figure is not a clean holdout number.
- Detection and cost differences between two methods are paired: the same resampled airframes score both, so fleet-to-fleet variation cancels.

How the development and holdout fleets compare at the same 2 % alarm rate:

<!-- table:dev-vs-holdout -->
| Detector | Caught at 2 % alarms, development | Caught at 2 % alarms, holdout |
|---|---|---|
| Fixed limits (either row) | 65 % | 68 % |
| Tuned limits | 90 % | 73 % |
| Isolation Forest | 3 % | 9 % |
| Autoencoder | 61 % | 57 % |
| NBM + CUSUM | 91 % | 86 % |
<!-- /table -->

- `tests/test_leakage.py` checks that features don't see the future, flights don't bleed into each other and splits are disjoint; `tests/test_readme.py` checks that every table and quoted number in this README matches `results/`.
