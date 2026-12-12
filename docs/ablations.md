# Ablations

Three development fleets, one piece removed at a time. Run with `python scripts/ablations.py`. Back to the [README](../README.md). The worn-part column here counts every fault-free sortie on a worn part, including the 10 before a failure; the README's holdout tables count only normal sorties.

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
