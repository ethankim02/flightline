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
- **A cut propeller pushes its motor's command up, in proportion to the cut.** On E8, every flight with 3.5 mm or more removed alarms, and the motor 3 ratio rises <!--n:real.slope_E8-->4.1 %<!--/n--> per mm removed (Spearman ρ = <!--n:real.rho_E8-->0.94<!--/n-->). On E9 the same cuts move it far less (<!--n:real.slope_E9-->1.8 %<!--/n--> per mm, ρ = <!--n:real.rho_E9-->0.60<!--/n-->), and the 4 mm cut it should catch most easily doesn't alarm at all: two folders with the same nominal cut give different ratios, which points at session-to-session drift or a labelling slip I can't resolve from the data.
- **The suspect is the right motor in <!--n:real.named-->52 of 53<!--/n--> alarms.**
- **What it can't see.** Tape on a blade and a mass swinging on a string change the command ratio by less than normal flights differ from each other. A mass taped next to a motor is caught in half the flights: weight W3 next to motor 3 and weight W1 next to motors 3 and 4, not W1 next to one motor.
- **The attitude and vibration channels separate less well.** Separating cut-propeller flights from normal ones, the roll-angle spread scores an AUC of <!--n:real.auc_roll_sd_deg-->0.77<!--/n--> and vertical acceleration <!--n:real.auc_acc_z_sd_g-->0.63<!--/n-->, against <!--n:real.auc_z_max-->0.88<!--/n--> for the command ratio. These logs are the 100 Hz state estimate, which filters out the rotor-frequency vibration (hundreds of Hz) a cut blade makes, so this is not a fair test of vibration monitoring; a raw high-rate IMU log would be.

<!-- table:real-cuts -->
| mm removed from motor 3's propeller | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5 | 5.5 | 6 | 6.5 | 7 | 7.5 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E8 | 0/3 | 0/6 | 0/3 | 0/6 | 0/3 | 3/6 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E9 |  | 0/6 | 0/3 | 0/3 | 0/3 | 3/6 | 1/3 | 0/6 |  |  |  |  |  |  |  |  |
<!-- /table -->

E9's series with *both* motor 1 and motor 2 cut (<!--n:real.pair_flights-->81<!--/n--> flights) is mostly missed by the one-sided test (<!--n:real.pair_alarms-->15<!--/n--> alarms), because two weak rotors push the other two motors' ratios *down* more than they push their own up. A two-sided test (|z| > 4) catches <!--n:real.pair_alarms_two_sided-->77<!--/n--> of them with still <!--n:real.two_sided_normal_alarms-->0<!--/n--> normal alarms, but I added it after seeing this, and the series is caught even at 1 mm, mostly through motor 4. All of it was flown as one progression with no normal flights from the same session, so I can't separate the cut from a shift between sessions. I've kept the one-sided test as the result.

**What this does and doesn't show.** It is two small airframes, one scripted manoeuvre and a dozen normal flights. It shows that the load-invariant command ratio carries a real, dose-dependent signal for a weak rotor, and that it has to be referenced per airframe (E8's and E9's normal ratios differ by more than the smaller cuts). It doesn't show a false-alarm rate, or that the simulator's wear model is right: a cut blade is a step change, not slow bearing wear.

To rebuild: clone CrazyPAD at commit `5448265`, then `python scripts/crazypad.py --data <clone>/data`. The per-flight table is kept in [`results/real`](results/real) (with the dataset's licence), so `python scripts/crazypad.py --from-csv` reproduces the numbers without the 200 MB of logs.

## Simulated fleet: which alarm, and when to pull a part

Each fleet is 30 airframes flying 40 sorties each. Models train on 15 airframes, alarm levels are set on 6 others, and everything is scored on the 9 left over. Intervals are 95 % bootstrap intervals that resample whole airframes. Every setting was chosen on six development fleets; the six holdout fleets (seeds 2001 to 2006) were simulated once, after that, and the tables below are from them. The holdout has <!--n:sim.events-->84<!--/n--> in-flight faults on its test airframes.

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

- **The normal-behaviour model is the strongest alarm on the holdout**, <!--n:sim.nbm_eq2-->86 %<!--/n--> at 2 % (<!--n:sim.nbm_eq2_dev-->91 %<!--/n--> on the development fleets). It predicts each channel from the flight's context with one LightGBM per channel, then runs a CUSUM on what's left against the airframe's own recent sorties.
- **The tuned rules were level with it in development and fell back on the holdout**, from <!--n:sim.tuned_eq2_dev-->90 %<!--/n--> to <!--n:sim.tuned_eq2-->73 %<!--/n-->, with the widest interval in the table. At 0.5 % they catch <!--n:sim.tuned_eq05-->44 %<!--/n-->, against <!--n:sim.nbm_eq05-->65 %<!--/n--> for the model.

<!-- table:dev-vs-holdout -->
| Detector | Caught at 2 % alarms, development | Caught at 2 % alarms, holdout |
|---|---|---|
| Fixed limits (either row) | 65 % | 68 % |
| Tuned limits | 90 % | 73 % |
| Isolation Forest | 3 % | 9 % |
| Autoencoder | 61 % | 57 % |
| NBM + CUSUM | 91 % | 86 % |
<!-- /table -->

### At the levels set on the calibration airframes

An operator can't move the threshold on airframes it hasn't seen. Here each level is set for 2 % on the calibration airframes and left alone.

<!-- table:detection -->
| Detector | Faults caught | Normal sorties with an alarm | Median time to alarm | Right motor named |
|---|---|---|---|---|
| Fixed limits, as set | 74 % [63, 85] | 15.0 % [12.4, 17.8] | 34 s | n/a |
| Fixed limits, rescaled | 62 % [51, 72] | 3.7 % [2.4, 5.2] | 37 s | n/a |
| Tuned limits | 80 % [68, 89] | 5.7 % [3.0, 8.6] | 18 s | n/a |
| Isolation Forest | 6 % [1, 12] | 3.1 % [1.6, 4.8] | 109 s | n/a |
| Autoencoder | 71 % [60, 82] | 5.0 % [2.5, 7.9] | 20 s | n/a |
| NBM + CUSUM | 87 % [80, 94] | 5.4 % [4.0, 7.2] | 5 s | 23 of 28 |
<!-- /table -->

- **No level holds its budget.** The model alarms on <!--n:sim.nbm_fa-->5.4 %<!--/n--> of normal holdout sorties and the tuned rules on <!--n:sim.tuned_fa-->5.7 %<!--/n-->, against the 2 % they were set for. Six calibration airframes give a few hundred normal sorties, so a 2 % level rests on the top handful, and the replay review of the top ten removes the faults hiding there but not the sampling noise. A real fleet would recalibrate on its own first weeks.
- **What that means in the hangar.** At a realistic fault rate of 1 in 1,000 sorties, <!--n:sim.nbm_prec_0001-->1.6 %<!--/n--> of the model's alarms are real (precision table below). That's normal for in-flight anomaly alarms and it's why the alarm here is a prompt to look at the replay, not an automatic land-now.
- **It names the right motor in <!--n:sim.nbm_motor-->23 of 28<!--/n--> propeller and ESC faults**, with a median of <!--n:sim.nbm_delay-->5 s<!--/n--> from onset to alarm. Vibration usually crosses first and only says "propulsion"; the motor comes from how far each motor's command ratio has moved since earlier in the same flight. Against the airframe's earlier sorties it was close to a guess, because the sortie-to-sortie spread (calibrated to the real flights) is as big as a chipped blade.

<p>
<img src="reports/figures/delay_by_event.png" width="49%">
<img src="reports/figures/gps_spoof_replay.png" width="49%">
</p>

<!-- table:by-event -->
| In-flight fault | Sorties (ended in a loss) | Fixed limits | Tuned limits | Autoencoder | NBM + CUSUM |
|---|---|---|---|---|---|
| prop damage | 24 (3) | 46 %, 13 s | 79 %, 2 s | 46 %, 7 s | 92 %, 2 s |
| esc desync | 12 (5) | 50 %, 79 s | 42 %, 109 s | 92 %, 18 s | 50 %, 88 s |
| gps spoof | 33 (28) | 91 %, 40 s | 94 %, 24 s | 70 %, 41 s | 91 %, 29 s |
| gps jam | 15 (6) | 100 %, 29 s | 80 %, 17 s | 100 %, 9 s | 100 %, 4 s |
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

Pulling motors on their health indicator and retiring packs on the charger's resistance reading costs <!--n:sim.cost_best-->$4.4k<!--/n--> per 100 sorties, against <!--n:sim.cost_age-->$9.2k<!--/n--> for replacing motors by age and <!--n:sim.cost_rtf-->$18.1k<!--/n--> for flying to failure. It does that with <!--n:sim.removals_best-->62<!--/n--> part removals where the age schedule needs <!--n:sim.removals_age-->224<!--/n-->. Costs are illustrative ($15,000 per in-flight failure, $450 per planned motor swap, $700 per pack) and set in `prognostics.CostModel`. The ranking doesn't depend on the $15,000: the health-indicator policy is cheapest at every failure price from $2,000 to $50,000.

<p>
<img src="reports/figures/motor_health.png" width="49%">
<img src="reports/figures/cost_sensitivity.png" width="49%">
</p>

### Ablations

Three development fleets, one piece removed at a time.

<!-- table:ablation-detection -->
| Variant (development fleets 7, 11, 23) | Caught | Normal sorties with an alarm | Caught at 2 % alarms | Worn-part sorties with an alarm |
|---|---|---|---|---|
| NBM + CUSUM (full) | 92 % | 2.7 % | 93 % | 11 % |
| no LightGBM (constant expected value) | 92 % | 3.7 % | 93 % | 19 % |
| no airframe baseline | 82 % | 9.1 % | 77 % | 57 % |
| one baseline per flight phase | 92 % | 3.1 % | 93 % | 15 % |
| flat baseline (median, no trend) | 92 % | 5.5 % | 85 % | 43 % |
| no Shewhart (CUSUM only) | 90 % | 2.7 % | 91 % | 10 % |
| Isolation Forest, no centring | 2 % | 2.0 % | 4 % | 32 % |
| Autoencoder, centred | 65 % | 1.1 % | 76 % | 28 % |
| tuned limits (as in the main table) | 82 % | 2.3 % | 92 % | 39 % |
| tuned limits, budget split evenly across rules | 80 % | 2.9 % | 82 % | 30 % |
| tuned limits + NBM, max of the two | 90 % | 3.1 % | 95 % | 36 % |
| NBM + CUSUM, no replay review before calibration | 90 % | 1.1 % | 93 % | 5 % |
| tuned limits, no replay review before calibration | 82 % | 1.1 % | 92 % | 31 % |
<!-- /table -->

<!-- table:ablation-policy -->
| Maintenance variant | Failures prevented | Parts removed (no use) | Cost per 100 sorties |
|---|---|---|---|
| full policy | 10 of 15 | 24 (10) | $8.3k |
| one level per motor position | 10 of 15 | 28 (15) | $8.5k |
| no trend (level crossing only) | 10 of 15 | 18 (5) | $7.9k |
| no cost tuning (99.5th pct level) | 11 of 15 | 35 (17) | $7.5k |
<!-- /table -->

- **The airframe's own baseline is what makes the model work.** Without it the model catches <!--n:abl.nobase_eq2-->77 %<!--/n--> at 2 % instead of <!--n:abl.full_eq2-->93 %<!--/n-->, and alarms on <!--n:abl.nobase_worn-->57 %<!--/n--> of sorties flown on a worn part instead of <!--n:abl.full_worn-->11 %<!--/n-->. Dropping the trend in that baseline costs less (<!--n:abl.flat_eq2-->85 %<!--/n-->, worn-part alarms <!--n:abl.flat_worn-->43 %<!--/n-->).
- **LightGBM adds little.** A constant expected value catches the same <!--n:abl.nolgb_eq2-->93 %<!--/n-->; the model's job is lowering false alarms (<!--n:abl.full_fa-->2.7 %<!--/n--> against <!--n:abl.nolgb_fa-->3.7 %<!--/n--> at the calibrated level) and worn-part alarms (<!--n:abl.full_worn-->11 %<!--/n--> against <!--n:abl.nolgb_worn-->19 %<!--/n-->).
- **The replay review didn't measurably help on these fleets** (<!--n:abl.noreview_eq2-->93 %<!--/n--> at 2 % without it). I've kept it because it costs ten replays and guards against the case that broke the rules' calibration in an earlier version, but I can't show it pays here.
- **Taking the larger of the rules' and the model's scores** reaches <!--n:abl.combo_eq2-->95 %<!--/n-->, a point or two over the model alone, within noise.
- **The maintenance policy's extra parts don't earn their keep yet.** On these fleets the plain level crossing (<!--n:abl.policy_notrend_cost-->$7.9k<!--/n--> per 100 sorties) and an untuned 99.5th-percentile level (<!--n:abl.policy_nocost_cost-->$7.5k<!--/n-->) cost no more than the full policy (<!--n:abl.policy_full_cost-->$8.3k<!--/n-->); the intervals overlap. With 15 failures on three fleets this can't separate them.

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

### Simulated fleet (`sim/`)

Each sortie is an out-and-back delivery (climb, cruise, descend, hover drop, return) logged at 2 Hz, the rate a fleet's telemetry link sends home, not the autopilot's own fault-detection rate. A light physics model gives thrust from momentum theory, drag, gusty wind, a LiPo pack with internal resistance and an RC branch, per-motor efficiency, ESC heating, vibration, attitude error, GPS satellites, HDOP, the EKF innovation test ratio and the receiver's jamming indicator. Airframes differ (mass, CG offset, motor batch), and every sortie has its own payload (0 to 2.5 kg), wind (up to 10 m/s) and temperature. Where the payload sits and how the props went back on change from sortie to sortie too, and that spread is sized from the real flights: on CrazyPAD a healthy airframe's command ratio moves by <!--n:real.sd_range-->2.3 to 3.3 %<!--/n--> from flight to flight. The first version of the simulator moved it by 0.07 %, which made every command-based detector look far better than it could be; it now moves by about 2.4 % (`tests/test_simulator.py` holds it between 1.5 and 4 %).

| Fault | How often | What happens |
|---|---|---|
| Motor bearing wear | onset by motor age, Weibull (shape 3, scale 95 sorties) | efficiency falls over 12 to 23 sorties, then the motor fails in flight |
| Pack ageing | onset by pack cycles, Weibull (shape 3, scale 85) | resistance up, capacity down, until the pack browns out under load |
| Prop damage | 2 % of sorties | one rotor loses efficiency and gains a 1×-rev imbalance; a bad chip ends with the blade letting go |
| ESC desync | 0.6 % | ~1 s stalls on one motor, more often over time, until the ESC quits |
| GPS spoofing | 2 % | position walked off at 2.5 to 8 cm/s, slow enough to stay inside the EKF gate for a while |
| GPS jamming | 1.2 % | satellites drop and HDOP climbs; a deep one loses the fix (under 4 satellites for 5 s) |

These rates are **enriched**: about 5 % of sorties have an in-flight event, against well under 0.1 % in a real fleet, so that 30 airframes see enough of each to measure. Precision is therefore also reported at realistic prevalences. Parts in service when the record starts have a random age; a failed part is replaced with a new one. Ground truth lives only in the flights table, never in the telemetry.

### Features (`features.py`)

All causal (trailing windows inside one flight). The useful ones are ratios that cancel load: each motor's command and ESC temperature rise against the other three (`cmd_diff`, `esc_diff`; the same `cmd_diff` scored on the real flights above), and the pack's apparent internal resistance, (OCV(state of charge) − V) / I, which is what ageing changes.

### Detectors (`detectors/`)

- **Fixed limits**: nine autopilot-style checks (vibration, HDOP, EKF test ratio, attitude error, motor saturation, ESC temperature, cell voltage, ...), each with its source in the code; several are typical values rather than a published default. *As set* alarms when any check passes its limit; *rescaled* sets one shared level on the calibration airframes.
- **Tuned limits**: each check divided by its median per-sortie peak on normal calibration sorties, then one shared level. The GPS test ratio may never be set above 1.0, the EKF's own reject gate.
- **Isolation Forest** and **autoencoder** on window features.
- **Normal-behaviour model + CUSUM** (from wind-turbine condition monitoring): one LightGBM per channel predicts what the channel should read from payload, airspeed, climb rate, temperature, total command and phase; each residual is compared with what this airframe did over its last sorties (Theil–Sen projection, so slow wear isn't flagged in flight); robust scaling; a one-sided CUSUM for slow shifts and a Shewhart check on a short EWMA for steps. The worst channel names the part.

### Calibration with a replay review (`pipeline.py`)

Every detector's level is set for a 2 % alarm budget on six calibration airframes. Before the level is frozen, the ten highest-scoring "normal" calibration sorties are replayed and any with an in-flight event is dropped, then the level is set again. That's what a reviewer would do with ten replays; it doesn't need labels for the other sorties.

### Maintenance (`prognostics.py`)

Motor health is the drift of the command and ESC-temperature ratios since the motor was fitted, smoothed with an EWMA and trended with Theil–Sen; a motor is pulled when it crosses an alert level tuned on cost on the training airframes. Packs are retired on the charger's internal-resistance reading, which a charger measures anyway. Every policy is scored by one rule (`score_removals`): a part removed between its installation and its failure flight prevents that failure, and every removal is charged whether the part was bad or not.

### Evaluation (`evaluate.py`)

- Split by airframe (15 train, 6 calibration, 9 test per fleet), never by sortie. Intervals are bootstrap intervals over airframes.
- A fault counts as caught only if an alarm fires between onset and the moment it ends the flight. An end-of-life failure counts as warned only with at least 10 s of lead.
- A **normal sortie** has no fault of any kind and no part within 10 sorties of failing.
- Settings were chosen on six development fleets (seeds 7, 11, 23, 42, 101, 2024). The holdout fleets (2001 to 2006) were simulated once, after the configuration was fixed. An earlier holdout (1001 to 1006) was retired when the simulator changed, because I had already seen it.
- `tests/test_leakage.py` checks that features don't see the future, flights don't bleed into each other and splits are disjoint; `tests/test_readme.py` checks that every table and quoted number in this README matches `results/`.

## Limits

- The fleet numbers are from a simulator. Every fault leaves a signature the simulator put there; the rules do well partly because the simulated GPS and vibration faults show up in exactly the channels the rules watch.
- The real-flight check is two nano-quadrotors and twelve normal flights. It supports the feature, not a false-alarm rate, and its defects are steps (a cut blade), not slow wear.
- Six calibration airframes are few for a 2 % level; the replay review helps, but a real deployment would recalibrate on its own first weeks.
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
results/          metrics the README is generated from
```
