Seeds 7, 11, 23, test airframes pooled, 95 % intervals from resampling airframes.

| Detector variant | Recall | Alarms on normal sorties | Median delay | Prop damage recall |
|---|---|---|---|---|
| NBM + CUSUM (full) | 77.1% (66.0%–88.7%) | 4.6% (2.4%–7.1%) | 36 s | 80.0% |
| no LightGBM (constant expected value) | 72.9% (63.0%–83.7%) | 8.4% (4.7%–12.8%) | 38 s | 80.0% |
| no airframe baseline | 81.2% (71.1%–93.2%) | 10.5% (6.1%–15.3%) | 38 s | 86.7% |
| one baseline per flight, not per phase | 77.1% (66.0%–88.7%) | 2.9% (1.7%–4.4%) | 38 s | 80.0% |
| flat baseline (median, no trend) | 81.2% (70.8%–91.9%) | 8.3% (4.5%–12.4%) | 36 s | 80.0% |
| no Shewhart (CUSUM only) | 72.9% (59.2%–87.5%) | 3.4% (2.0%–5.1%) | 46 s | 80.0% |
| Isolation Forest, no centring | 6.2% (0.0%–16.3%) | 11.0% (6.6%–15.3%) | 112 s | 6.7% |
| Autoencoder, centred | 47.9% (35.9%–59.5%) | 6.7% (3.1%–10.7%) | 5 s | 86.7% |

| Maintenance policy variant | Failures prevented | False removals | Cost per 100 flights |
|---|---|---|---|
| full policy | 13/15 | 1 | $3.5k ($0.6k–$7.6k) |
| one level per motor position | 13/15 | 1 | $3.5k ($0.6k–$7.6k) |
| no trend (level crossing only) | 13/15 | 3 | $3.6k ($0.7k–$7.8k) |
| no cost tuning (99.5th pct level) | 13/15 | 63 | $6.8k ($3.5k–$11.4k) |
