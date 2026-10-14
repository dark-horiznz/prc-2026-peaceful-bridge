# PRC 2026 taxi-out: V5 saturation audit and V6 decision

Date: 2026-09-11

## Decision

V5 is **not saturated**. Do not replace it with a generic tabular transformer
yet. Advance the proxy/residual CatBoost lineage with an airport-specialist
ensemble, then use the V6 public result as the next decision gate.

## Evidence

### Public score trajectory

- V4: 303.1095 RMSE.
- V5: 297.5078 RMSE.
- Absolute gain: 5.6017 RMSE (1.85%).
- Current leading public score observed on 2026-09-11: 245.0207.

The V5 gain is too large to call the lineage saturated, while the roughly
52.5-point gap to the leader shows that small hyperparameter polishing alone
will not be enough.

Official links:

- Leaderboard/API: <https://datacomp.opensky-network.org/api/competitions/bb3693e1-26bc-4a9e-8619-4fe78b4eab0c/leaderboard>
- Data description: <https://ansperformance.eu/study/data-challenge/dc2026/data.html>
- Submission rules: <https://ansperformance.eu/study/data-challenge/dc2026/ranking.html>

### Capacity is not exhausted

The executed V5 validation curves were still improving at the 2,200-tree cap:

- January residual validation RMSE: about 220.50 at 1,000 trees and 217.09 at
  the best iteration (2,194).
- July residual validation RMSE: about 266.69 at 1,000 trees and 262.69 at the
  best iteration (2,190).

Neither seasonal residual model reached a convincing plateau. V6 therefore
raises the cap to 3,200 and continues to use early stopping during validation.

### The remaining problem is structured by airport

For rows with a finite AOBT proxy, the learned residual is algebraically:

`taxi_target - (takeoff_time - AOBT_3) = AOBT_3 - true_airport_offblock_time`

This is primarily timestamp reconciliation, not generic tabular regression.
The raw residual distributions differ sharply by airport and season. A matched
ablation with the same V5 features, seasonal samples, CatBoost family, random
seed, and 500-tree global model found:

| Holdout | V5 global residual RMSE | 50/50 global + airport specialists | Gain |
|---|---:|---:|---:|
| January | 221.4537 | 219.6250 | 1.8287 |
| July | 268.6943 | 266.6957 | 1.9986 |

Pure airport specialists were worse on both folds. The 50/50 blend is the
stable point and preserves global sharing.

## Rejected V6 candidates

| Candidate | January | July | Decision |
|---|---:|---:|---|
| Full flight/callsign plus NM-route identities | -0.44 RMSE | +0.06 RMSE | Reject: mixed transfer |
| Timestamp precision components | +0.15 RMSE | Not run after negative first gate | Reject |
| Pure airport specialists | +1.50 RMSE vs global | +1.84 RMSE vs global | Reject: overfit |

Negative values are improvements; positive values are regressions.

## Why not a transformer now?

A generic FT-Transformer would receive essentially the same row-level fields as
CatBoost while handling high-cardinality categoricals less naturally and adding
substantial tuning risk. V5 already includes hand-built summaries of the local
airport/runway neighbourhood. The evidence points to airport heterogeneity and
unfinished tree capacity, not a representation ceiling.

An attention model becomes justified if V6 is flat or worse despite the two-fold
specialist gain. The plausible radical experiment is not a generic tabular
transformer: it is a **set/sequence attention residual model**. For each flight,
it would encode the nearest departures and arrivals around AOBT/takeoff, attend
over their runway, stand, aircraft, event-time gaps, and label-free AOBT proxies,
then predict only the AOBT-to-true-offblock residual. It must beat V5/V6 on both
January and July holdouts and add value in a blend before submission.

## V6 implementation

- Keep V5's 104-feature table and direct/residual hybrid.
- Keep season-local global residual ensembles.
- Raise the global validation tree cap from 2,200 to 3,200.
- Train one 600-tree residual specialist per airport and target month.
- Blend global and specialist residual taxi predictions 50/50.
- Keep the direct fallback and narrow Rome repair unchanged.
- Preserve exact template order and all output-contract checks.

The next public submission should be `peaceful-bridge_v6.parquet`. Preserve the
generated `run_manifest.json` and notebook outputs before deciding on V7.
