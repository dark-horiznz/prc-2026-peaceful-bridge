# Strong raw-trajectory screen

The declared two-pair advancement rule failed. Every saved E/F all-row and ordinary score improved, and each candidate beat its strong fresh control, but the April/October F candidate did not beat the saved normal head on eligible ordinary IDs. Six-fold confirmation is not authorized by `strong_decision.json`.

| Pair | Component | Baseline→candidate all-row RMSE | All-row MSE gain | Ordinary MSE gain | All-row airport/day 95% gain CI |
|---|---|---:|---:|---:|---:|
| 1-7 | E | 291.3699→291.1200 | 0.171446% | 0.358373% | [0.0994, 0.2955]% |
| 1-7 | F | 290.9326→290.7024 | 0.158146% | 0.337726% | [0.0906, 0.2755]% |
| 4-10 | E | 180.8552→180.2244 | 0.696357% | 0.813720% | [0.6030, 0.7981]% |
| 4-10 | F | 180.6049→179.9964 | 0.672733% | 0.788021% | [0.5817, 0.7724]% |

The failed direct condition uses 162,752 eligible ordinary F IDs: fresh candidate RMSE 117.279630, saved normal 117.260602, fresh control 122.547845. Candidate-vs-saved-normal MSE gain is -0.032457% (paired airport/day 95% CI [-2.8439, 2.8993]%). The small negative point estimate fails the strict rule; uncertainty does not relax promotion.

These remain useful small local component gains. Pooled E/F all-row MSE gains are E 0.322431%, F 0.306185%. They are development OOF comparisons of saved post-AGS components, with previously inspected baselines. They do not establish a public leaderboard gain or completion of the production goal.

The ordinary domain means y≤7200 excluding Rome scheduled-clock copies within six seconds at offsets 0/±3600; it does not exclude every is_fill row. The training domain contains 33,109 fill records among 1,147,071 usable ordinary/Rome-noncopy rows (2.886%). Outer-training fill shares are 2.951% for 1–7 and 2.866% for 4–10; gated fill shares are below 0.8%. Explicit nonfill diagnostics remain positive in all four component/pair comparisons and do not alter the declared gate.

The independent root audit found negative patched durations. We preserved the original un-floored protocol/code and exports under `strong_unfloored_v1/`, then applied the existing production nonnegative validity floor, without changing a model, alpha, clipping bound or confidence gate. It clipped E/F 12/10 rows for 1–7 and 2/2 for 4–10. The baseline was already nonnegative, so every row outside the prediction-only gate remains bit-exact.

Both-pair audits passed unique/exact IDs, finite and nonnegative outputs, exact recipe reconstruction, original-score reconstruction, split/CNN checkpoint consistency, tree/feature counts, unchanged rows and full uncapped-label coverage. Bootstrap reports include airport-stratified days, hierarchical airport/day, and calendar-day resampling (2,000 fixed-seed draws); CIs condition on these predictions and do not cover model refitting, historical tuning or year shift.

The 1–7 complete fits were reused. Only the missing 4–10 strong heads were trained, using two CPU threads and peak 4.922 GB (1–7 historical peak 5.288 GB). No GPU or Kaggle quota was used for this completion.

All four validation inputs now resolve to byte-identical durable copies under the parent data/frozen_validation directory. Old source locations/code and input hashes are preserved in `source_locations_legacy/` and `source_location_audit.json`; saved outputs remained byte-identical after relocation, and the final audit recomputes their scores from the durable sources.

Files: `strong_audit.json`, `strong_audit_airports.csv`, `strong_decision.json`, `strong_domain_audit.json`, and `audit_strong.py`. Reproduce the final audit with the workspace `.venv/bin/python` and `trajectory_learning/audit_strong.py`.
