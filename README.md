# flightline

Finding failing propellers, motors and batteries on delivery drones from the telemetry the autopilot already logs, and turning that into in-flight alerts and maintenance work orders.

Two kinds of evidence, kept apart on purpose:

- **Real flights.** <!--n:real.flights-->222<!--/n--> flights of two Crazyflie quadrotors from the public CrazyPAD dataset, with propellers cut shorter, taped or weighted. The question is narrow: does a weak rotor show up in the motor commands, on real hardware, without any labelled faults to learn from? On one airframe it does, cleanly; on the other it is much weaker, and some defects don't show up at all.
- **A simulated fleet.** No public dataset follows dozens of airframes over months of sorties with parts wearing out and a maintenance log, so the fleet-scale questions (which detector to alarm on, when to pull a part, what it costs) are answered on a simulator. Those numbers say how the methods compare on the simulator, not what a real fleet would see.

![Real flights: motor command against propeller damage](reports/figures/crazypad_cuts.png)

## Real flights: damaged propellers (CrazyPAD)

[CrazyPAD](https://github.com/AerialRoboticsUUST/CrazyPAD) (Masalimov et al., *Data* 2024, [doi:10.3390/data9060079](https://doi.org/10.3390/data9060079), MIT licence) has short scripted flights (take off, fly 2 m, land; 26 s at 100 Hz) on two Crazyflie 2.1 airframes, E8 and E9. <!--n:real.normal-->12<!--/n--> are flown with normal propellers; the rest with one of the defects below. The reader for the logs (`io/crazyflie.py`) is written from the format description, and three files in the dataset's motor folder that hold controller variables instead are skipped.

**Method.** The feature is the one the fleet pipeline is built on: each motor's command against the mean of the other three, on a log scale (`cmd_diff`). A weak rotor needs more command for the same thrust, and anything that loads all four motors (mass, wind, battery voltage) cancels. Per flight I take the median over the steady part (above 0.4 m, vertical speed under 0.1 m/s). Each airframe's reference is the mean of its own normal flights, and the spread is the pooled standard deviation of normal flights around their airframe's mean, <!--n:real.sd_range-->2.3 to 3.3 %<!--/n--> of command depending on the motor. Normal flights are scored leave-one-out. A flight alarms when a motor sits more than 4 spreads above its reference, a level fixed before scoring any defect flight; the motor furthest above is the suspect.

<!-- table:real -->
| Condition (CrazyPAD, real flights) | Flights | Alarmed at 4 spreads | Separation from normal flights (AUC) |
|---|---|---|---|
| Normal propellers | 12 | 0 | |
| Propeller cut shorter | 171 | 53 | 0.88 |
| Mass taped next to a motor | 12 | 6 | 0.91 |
| Mass hung on a 63 cm string | 12 | 0 | 0.62 |
| Tape stuck on a blade | 15 | 0 | 0.33 |
<!-- /table -->

- **No false alarms, but only 12 normal flights to show it.** The highest normal score is <!--n:real.normal_zmax-->2.5<!--/n--> spreads. Twelve flights can't pin down a false-alarm rate; they can only say the level isn't obviously too low.
- **A cut propeller pushes its motor's command up, in proportion to the cut.** On E8, every flight with 3.5 mm or more removed alarms, and the motor 3 ratio rises <!--n:real.slope_E8-->4.1 %<!--/n--> per mm removed (Spearman ρ = <!--n:real.rho_E8-->0.94<!--/n-->). The cuts were made one after another on the same propeller, so the size of the cut and the order of the sessions go up together; the data can't separate the two. On E9 the same cuts move it far less (<!--n:real.slope_E9-->1.8 %<!--/n--> per mm, ρ = <!--n:real.rho_E9-->0.60<!--/n-->), and the 4 mm cut it should catch most easily doesn't alarm at all: two folders with the same nominal cut give different ratios, which points at session-to-session drift or a labelling slip I can't resolve from the data.
- **The suspect is the right motor in <!--n:real.named-->52 of 53<!--/n--> cut-propeller alarms.** That is less varied than it sounds: 33 of the 53 are E8's motor 3 and 15 come from E9's two-motor series below. The one miss is an E9 flight with 0.5 mm off motor 2's propeller that alarms on motor 3, which is better read as a false alarm.
- **The table pools how the cut was made.** "mm removed" adds up the cuts on both blades, so at 3 mm on E8 a single 3 mm cut alarms in 3 of 3 flights and two 1.5 mm cuts in 0 of 3.
- **What it can't see.** Tape on a blade and a mass swinging on a string change the command ratio by less than normal flights differ from each other. A mass taped next to a motor is caught in half the flights: weight W3 next to motor 3 and weight W1 next to motors 3 and 4, not W1 next to one motor.
- **The attitude and vibration channels separate less well.** Separating cut-propeller flights from normal ones, the roll-angle spread scores an AUC of <!--n:real.auc_roll_sd_deg-->0.77<!--/n--> and vertical acceleration <!--n:real.auc_acc_z_sd_g-->0.63<!--/n-->, against <!--n:real.auc_z_max-->0.88<!--/n--> for the command ratio. These logs are the 100 Hz state estimate, which filters out the rotor-frequency vibration (hundreds of Hz) a cut blade makes, so this is not a fair test of vibration monitoring; a raw high-rate IMU log would be.

<!-- table:real-cuts -->
| mm removed from motor 3's propeller | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5 | 5.5 | 6 | 6.5 | 7 | 7.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E8 | 0/3 | 0/6 | 0/3 | 0/6 | 0/3 | 3/6 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E9 |  | 0/6 | 0/3 | 0/3 | 0/3 | 3/6 | 1/3 | 0/6 |  |  |  |  |  |  |  |  |
<!-- /table -->

E9's series with *both* motor 1 and motor 2 cut (<!--n:real.pair_flights-->81<!--/n--> flights) is mostly missed by the one-sided test (<!--n:real.pair_alarms-->15<!--/n--> alarms), because two weak rotors push the other two motors' ratios *down* more than they push their own up. A two-sided test (|z| > 4) catches <!--n:real.pair_alarms_two_sided-->77<!--/n--> of them with still <!--n:real.two_sided_normal_alarms-->0<!--/n--> normal alarms, but I added it after seeing this, the series is caught even at 1 mm, and every one of those catches is through motor 4, which would name the wrong motor. All of it was flown as one progression with no normal flights from the same session, so I can't separate the cut from a shift between sessions. I've kept the one-sided test as the result.

**What this does and doesn't show.** It is two small airframes, one scripted manoeuvre and a dozen normal flights. It shows that the load-invariant command ratio carries a real, dose-dependent signal for a weak rotor, and that it has to be referenced per airframe (E8's and E9's normal ratios differ by more than the smaller cuts). It doesn't show a false-alarm rate, or that the simulator's wear model is right: a cut blade is a step change, not slow bearing wear.

To rebuild: clone CrazyPAD at commit `5448265`, then `python scripts/crazypad.py --data <clone>/data`. The per-flight table is kept in [`results/real`](results/real) (with the dataset's licence), so `python scripts/crazypad.py --from-csv` reproduces the numbers without the 200 MB of logs.

## Simulated fleet: which alarm, and when to pull a part

Each fleet is 30 airframes flying 40 sorties each. Models train on 15 airframes, alarm levels are set on 6 others, and everything is scored on the 9 left over. Intervals are 95 % bootstrap intervals that resample whole airframes; a difference between two methods is resampled in pairs, on the same airframes. Every setting was chosen on six development fleets, and the tables below are from six holdout fleets (seeds 2001 to 2006) with <!--n:sim.events-->84<!--/n--> in-flight faults on their test airframes. The holdout has been scored twice: I changed how the model names the motor after the first run (details in [how it works](docs/how-it-works.md#evaluation-evaluatepy)), so that one figure isn't a clean holdout number.

![Faults caught against the share of normal sorties that alarm](reports/figures/operating_curves.png)

### In-flight alarms at the same alarm rate

The fair comparison gives every detector the same share of normal sorties to alarm on, then counts faults caught between onset and the moment the fault ends the flight.

<!-- table:equal-rate -->
| Faults caught when this share of normal sorties alarms | 0.5 % | 2 % | 5 % | 10 % |
|---|---|---|---|---|
| NBM + CUSUM | 65 % | 86 % [70, 92] | 90 % | 92 % |
| Tuned limits | 44 % | 73 % [55, 91] | 92 % | 93 % |
| Fixed limits (either row) | 65 % | 68 % [54, 79] | 70 % | 73 % |
| Autoencoder | 54 % | 57 % [48, 77] | 73 % | 86 % |
| Isolation Forest | 5 % | 9 % [2, 16] | 9 % | 11 % |
<!-- /table -->

- **The normal-behaviour model has the highest catch rate at 2 % on this holdout** (at 0.5 % it ties the fixed limits), <!--n:sim.nbm_eq2-->86 %<!--/n--> at 2 %. It predicts each channel from the flight's context with one LightGBM per channel, then runs a CUSUM on what's left against the airframe's own recent sorties.
- **Its lead over the tuned rules isn't settled.** Paired on the same airframes, it catches <!--n:sim.pair_tuned_eq2-->+13 points [-7, +28]<!--/n--> more at 2 %; the interval includes zero. On the development fleets the two were level (<!--n:sim.pair_tuned_eq2_dev-->+1 points [-6, +13]<!--/n-->), and at 5 % the rules catch as much. Against the autoencoder it is ahead by <!--n:sim.pair_ae_eq2-->+29 points [+1, +38]<!--/n--> at 2 %, an interval that only just clears zero, and the 0.5, 5 and 10 % intervals don't.
- **Why the tuned rules read <!--n:sim.tuned_recall_cal-->80 %<!--/n--> in the next table but <!--n:sim.tuned_eq5-->92 %<!--/n--> at 5 % here.** This table moves the threshold in each fleet separately and averages the six fleets; the next one keeps one level, so a fleet where the rules barely alarm also catches less, and recall there is pooled over all faults.
- **Read the 0.5 % column loosely.** A fleet has about <!--n:sim.normal_per_fleet-->253<!--/n--> normal test sorties, so 0.5 % allows one alarm per fleet, and the column is set by one sortie in each.

### At the levels set on the calibration airframes

An operator can't move the threshold on airframes it hasn't seen. Here each level is set for 2 % on the calibration airframes and left alone. A normal sortie has no fault and isn't among the 10 sorties before a logged incident on its airframe (a part failing, or a fault that ended a flight), but it can still fly on a worn part, so two more columns split the normal sorties into those with every part healthy and those with a worn part.

<!-- table:detection -->
| Detector | Faults caught | Normal sorties with an alarm | Alarm rate, all parts healthy | Alarm rate, a part worn | Median time to alarm | Right motor named |
|---|---|---|---|---|---|---|
| Fixed limits, as set | 74 % [63, 85] | 15.0 % [12.4, 17.8] | 13.8 % | 27 % | 34 s | n/a |
| Fixed limits, rescaled | 62 % [51, 72] | 3.7 % [2.4, 5.2] | 2.8 % | 13 % | 37 s | n/a |
| Tuned limits | 80 % [68, 89] | 5.7 % [3.0, 8.6] | 1.2 % | 51 % | 18 s | n/a |
| Isolation Forest | 6 % [1, 12] | 3.1 % [1.6, 4.8] | 1.4 % | 21 % | 109 s | n/a |
| Autoencoder | 71 % [60, 82] | 5.0 % [2.5, 7.9] | 0.9 % | 47 % | 20 s | n/a |
| NBM + CUSUM | 87 % [80, 94] | 5.4 % [4.0, 7.2] | 4.3 % | 16 % | 5 s | 23 of 28 |
<!-- /table -->

- **No level holds its budget.** The model alarms on <!--n:sim.nbm_fa-->5.4 %<!--/n--> of normal holdout sorties against the 2 % it was set for, and runs over budget in <!--n:sim.nbm_over_budget-->5 of 6<!--/n--> holdout fleets (<!--n:sim.nbm_over_budget_dev-->4 of 6<!--/n--> development fleets), so this is a bias, not one unlucky draw. It isn't specific to the model: the autoencoder and Isolation Forest, which only fit their level on the calibration airframes, overshoot too. Part of it is one fleet: in fleet <!--n:sim.worst_fleet-->2002<!--/n--> four of the five calibrated detectors alarm on <!--n:sim.worst_fleet_range-->10 to 14 %<!--/n--> of normal sorties, though without it the model is still over in <!--n:sim.nbm_over_budget_without_worst-->4 of 5<!--/n-->. The replay review is part of it: on the development fleets, calibrating without it puts the model at <!--n:abl.noreview_fa-->1.1 %<!--/n--> and the rules at <!--n:abl.tuned_noreview_fa-->1.1 %<!--/n--> of normal sorties, against <!--n:abl.full_fa-->2.7 %<!--/n--> and <!--n:abl.tuned_fa-->2.3 %<!--/n--> with it, because dropping the faulty sorties at the top of the calibration set lowers the level. Six airframes are also a small sample to set a 2 % level from; the next experiment, on the development fleets, is to set the level from an upper bound of the calibration rate rather than its point estimate, and to see what is different about 2002's calibration airframes.
- **The two leaders alarm on different sorties.** On normal sorties where every part is healthy, the model alarms on <!--n:sim.nbm_healthy-->4.3 %<!--/n--> and the tuned rules on <!--n:sim.tuned_healthy-->1.2 %<!--/n-->. On normal sorties flown on a worn part (<!--n:sim.worn_sorties-->135<!--/n--> of them) it's the other way round: <!--n:sim.tuned_worn-->51 %<!--/n--> <!--n:sim.tuned_worn_ci-->[33, 64]<!--/n--> for the rules, <!--n:sim.nbm_worn-->16 %<!--/n--> <!--n:sim.nbm_worn_ci-->[7, 26]<!--/n--> for the model, whose baseline follows the airframe's recent sorties. The sorties left out of the normal ones say the same: in the 10 before a motor fails or a pack browns out (<!--n:sim.pre_part_sorties-->231<!--/n-->), the rules alarm on <!--n:sim.tuned_pre_part-->34 %<!--/n--> and the model on <!--n:sim.nbm_pre_part-->20 %<!--/n-->; before a fault that ended a flight (<!--n:sim.pre_other_sorties-->303<!--/n-->), on <!--n:sim.tuned_pre_other-->3 %<!--/n--> and <!--n:sim.nbm_pre_other-->4 %<!--/n-->. A sortie before both kinds is counted with the part failures. A fleet that treats a worn-part alarm as a maintenance prompt would find the rules' alarms more useful than the precision figure below suggests.
- **What that means in the hangar.** At a realistic fault rate of 1 in 1,000 sorties, <!--n:sim.nbm_prec_0001-->1.6 %<!--/n--> of the model's alarms are real (precision table below). That's why the alarm here is a prompt to look at the replay, not an automatic land-now.
- **It names the right motor in <!--n:sim.nbm_motor-->23 of 28<!--/n--> of the propeller and ESC faults it catches** (<!--n:sim.nbm_motor_events-->36<!--/n--> in all), with a median of <!--n:sim.nbm_delay-->5 s<!--/n--> from onset to alarm. Vibration usually crosses first and only says "propulsion"; the motor comes from how far each motor's command ratio has moved since earlier in the same flight.

<p>
<img src="reports/figures/delay_by_event.png" width="49%">
<img src="reports/figures/gps_spoof_replay.png" width="49%">
</p>

<!-- table:by-event -->
| In-flight fault | Test sorties (share) | Fault ended the flight | Fixed limits | Tuned limits | Autoencoder | NBM + CUSUM |
|---|---|---|---|---|---|---|
| prop damage | 24 (1.1 %) | 3 | 46 %, 13 s | 79 %, 2 s | 46 %, 7 s | 92 %, 2 s |
| esc desync | 12 (0.6 %) | 5 | 50 %, 79 s | 42 %, 109 s | 92 %, 18 s | 50 %, 88 s |
| gps spoof | 33 (1.5 %) | 28 | 91 %, 40 s | 94 %, 24 s | 70 %, 41 s | 91 %, 29 s |
| gps jam | 15 (0.7 %) | 6 | 100 %, 29 s | 80 %, 17 s | 100 %, 9 s | 100 %, 4 s |
<!-- /table -->

<!-- table:precision -->
| Share of sorties with an in-flight fault | 0.1 % | 0.5 % | 2 % |
|---|---|---|---|
| Fixed limits, as set | 0.5 % | 2.4 % | 9.1 % |
| Tuned limits | 1.4 % | 6.6 % | 22.3 % |
| Autoencoder | 1.4 % | 6.7 % | 22.5 % |
| NBM + CUSUM | 1.6 % | 7.5 % | 24.7 % |
<!-- /table -->

- **ESC desync is where the autoencoder wins** (<!--n:sim.ae_desync-->92 %<!--/n--> against <!--n:sim.nbm_desync-->50 %<!--/n-->): a one-second stall is gone before a CUSUM builds up, while a window feature sees it at once.

### Parts at the end of their life

<!-- table:end-of-life -->
| Detector | Motor failures warned | Pack brownouts warned |
|---|---|---|
| Fixed limits, as set | 14 of 14, 297 s ahead | 12 of 12, 169 s ahead |
| Fixed limits, rescaled | 10 of 14, 368 s ahead | 12 of 12, 146 s ahead |
| Tuned limits | 10 of 14, 368 s ahead | 2 of 12, 388 s ahead |
| Isolation Forest | 11 of 14, 342 s ahead | 3 of 12, 282 s ahead |
| Autoencoder | 13 of 14, 342 s ahead (1 more under 10 s) | 4 of 12, 272 s ahead |
| NBM + CUSUM | 6 of 14, 368 s ahead (8 more under 10 s) | 2 of 12, 124 s ahead |
<!-- /table -->

The model warns on only <!--n:sim.nbm_eol_motor-->6 of 14<!--/n--> motors before they fail in flight, and alarms on <!--n:sim.nbm_eol_late-->8<!--/n--> more with under 10 s to spare. That's by design: its baseline follows the airframe's recent sorties, so slow wear isn't an in-flight alarm. Catching wear is the maintenance policy's job.

### Maintenance

<!-- table:maintenance -->
| Policy | Motor failures prevented | Pack failures prevented | Parts removed (no use) | Cost per 100 sorties |
|---|---|---|---|---|
| Health indicators for motors and packs | 12 of 14 | 6 of 12 | 68 (36) | $7.4k [3.8, 11.6] |
| Health indicators for motors, charger reading for packs | 12 of 14 | 10 of 12 | 62 (28) | $4.4k [2.2, 7.2] |
| Motors by age, packs by charger reading | 10 of 14 | 10 of 12 | 224 (199) | $9.2k [6.1, 13.3] |
| Motors by age, packs by cycle count | 10 of 14 | 12 of 12 | 264 (237) | $9.1k [7.0, 11.8] |
| Run to failure | 0 of 14 | 0 of 12 | 0 (0) | $18.1k [12.5, 25.0] |
<!-- /table -->

Pulling motors on their health indicator and retiring packs on the charger's resistance reading costs <!--n:sim.cost_best-->$4.4k<!--/n--> per 100 sorties, against <!--n:sim.cost_age-->$9.2k<!--/n--> for replacing motors by age and <!--n:sim.cost_rtf-->$18.1k<!--/n--> for flying to failure. Paired on the same airframes, it saves <!--n:sim.cost_saving_age-->$4.8k [2.2, 7.5]<!--/n--> per 100 sorties over the age schedule and <!--n:sim.cost_saving_rtf-->$13.6k [8.9, 19.1]<!--/n--> over running to failure. It does that with <!--n:sim.removals_best-->62<!--/n--> part removals where the age schedule needs <!--n:sim.removals_age-->224<!--/n-->. Costs are illustrative ($15,000 per in-flight failure, $450 per planned motor swap, $700 per pack) and set in `prognostics.CostModel`. The ranking doesn't depend on the $15,000: the health-indicator policy is cheapest at every failure price from $2,000 to $50,000.

<p>
<img src="reports/figures/motor_health.png" width="49%">
<img src="reports/figures/cost_sensitivity.png" width="49%">
</p>

### Ablations

On three development fleets, removing one piece at a time ([full tables](docs/ablations.md)):

- **The airframe's own baseline is what makes the model work.** Without it the model catches <!--n:abl.nobase_eq2-->77 %<!--/n--> at 2 % instead of <!--n:abl.full_eq2-->93 %<!--/n-->, and alarms on <!--n:abl.nobase_worn-->57 %<!--/n--> of sorties on a worn part instead of <!--n:abl.full_worn-->11 %<!--/n-->.
- **LightGBM adds little to the catch rate** (<!--n:abl.nolgb_eq2-->93 %<!--/n--> with a constant expected value); it lowers worn-part alarms from <!--n:abl.nolgb_worn-->19 %<!--/n--> to <!--n:abl.full_worn-->11 %<!--/n-->.
- **The maintenance policy's extra parts don't earn their keep yet.** A plain level crossing (<!--n:abl.policy_notrend_cost-->$7.9k<!--/n-->) costs no more than the full policy (<!--n:abl.policy_full_cost-->$8.3k<!--/n-->); with 15 failures on three fleets the comparison can't separate them.

## How it works

A light physics simulator (`sim/`) flies each airframe's sorties at 2 Hz with wear, prop damage, ESC desync, GPS spoofing and jamming. Features are causal and load-invariant (`features.py`). Five detectors share one calibration with a ten-sortie replay review (`pipeline.py`), and maintenance policies are scored by one rule (`prognostics.py`). The simulator, fault rates, detectors and evaluation are described in [docs/how-it-works.md](docs/how-it-works.md).

## Limits

- The fleet numbers are from a simulator. Every fault leaves a signature the simulator put there; the rules do well partly because the simulated GPS and vibration faults show up in exactly the channels the rules watch.
- The real-flight check is two nano-quadrotors and twelve normal flights. It supports the feature, not a false-alarm rate, and its defects are steps (a cut blade), not slow wear.
- Every detector overshoots its alarm budget on new airframes (above). A real deployment would recalibrate on its own first weeks.
- `io/ulog.py` maps PX4 logs onto the same schema and is tested on a real (ground) CubeOrange log, but I haven't run the pipeline on a real flight with a fault.

## Running it

```bash
pip install -e ".[app,ulog,dev]"       # or pip install -r requirements.lock for the exact versions
streamlit run app/dashboard.py         # opens on the bundled sample in demo/
python -m flightline.pipeline --dev    # six development fleets
python -m flightline.pipeline          # six holdout fleets
python scripts/ablations.py            # three development fleets, one piece removed at a time
python scripts/crazypad.py --from-csv  # real-flight numbers from the saved table
python scripts/report_tables.py --write
pytest
```

Run the long jobs one at a time: LightGBM and the autoencoder each use every core, and two at once slowed one step from 48 s to 20 minutes.

## Layout

```
src/flightline/
  sim/            vehicle physics, fault models, fleet simulation
  features.py     causal, load-invariant features
  detectors/      fixed and tuned limits, Isolation Forest, autoencoder, NBM + CUSUM
  evaluate.py     airframe split, event scoring, bootstrap
  prognostics.py  health indicators, maintenance policies, cost model
  pipeline.py     end-to-end run on development or holdout fleets
  real/           the real-flight check (CrazyPAD)
  io/             PX4 ULog and Crazyflie log readers
scripts/          ablations, figures, report tables, demo sample
app/dashboard.py  Streamlit ops dashboard
results/          metrics the README and docs/ are generated from
docs/             how it works, ablations
```
