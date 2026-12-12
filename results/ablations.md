Seeds 7, 11, 23, test airframes pooled, 95 % intervals from resampling airframes.

Recall and alarm rate are at the alarm level calibrated on the calibration airframes. The column after them sets the level on the test airframes' own normal sorties instead, so every row alarms on exactly 2 % of them; it compares how well each variant ranks sorties, not how well its calibration carries over.

| Detector variant | Recall | Alarms on normal sorties | Recall at 2 % alarms | Alarms on worn-part sorties | Median delay | Prop damage recall |
|---|---|---|---|---|---|---|
| NBM + CUSUM (full) | 77.1% (66.0%–88.7%) | 1.7% (0.7%–2.8%) | 80.6% | 28.7% | 36 s | 80.0% |
| no LightGBM (constant expected value) | 72.9% (63.0%–83.7%) | 3.5% (1.9%–5.6%) | 75.4% | 50.0% | 38 s | 80.0% |
| no airframe baseline | 81.2% (71.1%–93.2%) | 3.9% (1.2%–7.3%) | 86.1% | 75.0% | 38 s | 86.7% |
| one baseline per flight, not per phase | 77.1% (66.0%–88.7%) | 1.3% (0.5%–2.3%) | 82.4% | 14.8% | 38 s | 80.0% |
| flat baseline (median, no trend) | 81.2% (70.8%–91.9%) | 0.9% (0.0%–2.4%) | 88.1% | 73.1% | 36 s | 80.0% |
| no Shewhart (CUSUM only) | 72.9% (59.2%–87.5%) | 1.7% (0.7%–2.8%) | 76.7% | 17.6% | 46 s | 80.0% |
| Isolation Forest, no centring | 6.2% (0.0%–16.3%) | 5.6% (2.8%–8.6%) | 5.4% | 63.9% | 112 s | 6.7% |
| Autoencoder, centred | 47.9% (35.9%–59.5%) | 0.8% (0.1%–1.7%) | 68.7% | 55.6% | 5 s | 86.7% |
| tuned limits (as in the main table) | 70.8% (59.6%–83.9%) | 0.0% (0.0%–0.0%) | 91.5% | 33.3% | 46 s | 80.0% |
| tuned limits, budget split evenly across rules | 77.1% (64.6%–91.2%) | 1.8% (0.8%–3.0%) | 79.4% | 56.5% | 22 s | 86.7% |
| tuned limits + NBM, max of the two | 79.2% (69.2%–90.7%) | 0.9% (0.2%–1.7%) | 87.8% | 37.0% | 38 s | 86.7% |

| Maintenance policy variant | Failures prevented | False removals | Cost per 100 flights |
|---|---|---|---|
| full policy | 13/15 | 1 | $3.5k ($0.6k–$7.6k) |
| one level per motor position | 13/15 | 1 | $3.5k ($0.6k–$7.6k) |
| no trend (level crossing only) | 13/15 | 3 | $3.6k ($0.7k–$7.8k) |
| no cost tuning (99.5th pct level) | 13/15 | 63 | $6.8k ($3.5k–$11.4k) |
