Seeds 7, 11, 23, test airframes pooled, 95 % intervals from resampling airframes.

Recall and alarm rate are at the alarm level calibrated on the calibration airframes. The column after them sets the level on the test airframes' own normal sorties instead, so every row alarms on exactly 2 % of them; it compares how well each variant ranks sorties, not how well its calibration carries over.

| Detector variant | Recall | Alarms on normal sorties | Recall at 2 % alarms | Alarms on worn-part sorties | Median delay | Prop damage recall |
|---|---|---|---|---|---|---|
| NBM + CUSUM (full) | 92.5% (84.6%–100.0%) | 2.7% (1.4%–4.3%) | 92.8% | 10.8% | 5 s | 92.3% |
| no LightGBM (constant expected value) | 92.5% (84.6%–100.0%) | 3.7% (2.5%–5.1%) | 92.8% | 18.9% | 8 s | 92.3% |
| no airframe baseline | 82.5% (67.6%–94.7%) | 9.1% (4.1%–14.5%) | 76.7% | 57.4% | 20 s | 61.5% |
| one baseline per flight phase | 92.5% (84.6%–100.0%) | 3.1% (1.8%–4.6%) | 92.8% | 14.9% | 5 s | 92.3% |
| flat baseline (median, no trend) | 92.5% (81.8%–100.0%) | 5.5% (3.7%–7.7%) | 85.0% | 43.2% | 20 s | 92.3% |
| no Shewhart (CUSUM only) | 90.0% (80.0%–97.8%) | 2.7% (1.4%–4.3%) | 90.6% | 10.1% | 44 s | 92.3% |
| Isolation Forest, no centring | 2.5% (0.0%–9.1%) | 2.0% (0.5%–4.0%) | 4.4% | 31.8% | 38 s | 0.0% |
| Autoencoder, centred | 65.0% (52.5%–75.0%) | 1.1% (0.1%–2.3%) | 76.1% | 27.7% | 10 s | 84.6% |
| tuned limits (as in the main table) | 82.5% (69.4%–93.2%) | 2.3% (0.4%–4.8%) | 92.2% | 39.2% | 21 s | 76.9% |
| tuned limits, budget split evenly across rules | 80.0% (65.2%–93.0%) | 2.9% (0.9%–5.1%) | 81.7% | 29.7% | 19 s | 61.5% |
| tuned limits + NBM, max of the two | 90.0% (80.0%–97.8%) | 3.1% (1.1%–5.9%) | 95.0% | 36.5% | 11 s | 92.3% |
| NBM + CUSUM, no replay review before calibration | 90.0% (80.0%–100.0%) | 1.1% (0.3%–2.3%) | 92.8% | 5.4% | 22 s | 84.6% |
| tuned limits, no replay review before calibration | 82.5% (69.4%–93.2%) | 1.1% (0.0%–2.5%) | 92.2% | 31.1% | 34 s | 76.9% |

| Maintenance policy variant | Failures prevented | Part removals (no use) | Cost per 100 flights |
|---|---|---|---|
| full policy | 10/15 | 24 (10) | $8.3k ($2.7k–$15.4k) |
| one level per motor position | 10/15 | 28 (15) | $8.5k ($2.8k–$15.5k) |
| no trend (level crossing only) | 10/15 | 18 (5) | $7.9k ($2.3k–$15.0k) |
| no cost tuning (99.5th pct level) | 11/15 | 35 (17) | $7.5k ($3.3k–$13.1k) |
