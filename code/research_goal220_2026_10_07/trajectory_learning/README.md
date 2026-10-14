# Raw aircraft trajectory learning

This experiment replaces manual movement-phase inference with a supervised per-flight temporal representation. It uses the already downloaded ADSB.lol archive. It does not fetch extra labels, use restricted services, read departure targets during evidence construction, or submit predictions.

```mermaid
flowchart LR
    A[Public aircraft trace points] --> C[Prior two-hour masked sequence]
    B[Visible flight identity and takeoff time] --> C
    C --> D[Small temporal CNN]
    E[Ordinary labels from training months only] --> D
    D --> F[32 learned features and one normal prediction]
    G[All 227 current features] --> H[Fresh matched LightGBM control]
    G --> I[Fresh matched LightGBM candidate]
    F --> I
    H --> J[Clean inner-day comparison]
    I --> J
    J --> K[Fixed confidence gate and ordinary-head integration]
    K --> L[All-row heldout scores with baseline preserved elsewhere]
```

The decoded archive contains 428 daily files and 518,115,950 points, about 5.76 GB. All 365 training-year days and January/July 2026 are present. The matching cache links 1,249,703 training flights and 225,714 ranking flights to aircraft hex identifiers. Matching uses callsign and supplied takeoff time; the original matcher contains no departure-label field.

The new representation contains 96 time bins across the final two hours before supplied takeoff. Near takeoff, bins are 30 seconds wide. Ten channels retain observation masks, speed, airport-relative position, heading, surface fraction, altitude, density and sample age. No interpolation invents observations. Of matched training flights, 1,157,158 have at least 12 points in four occupied bins. Istanbul has zero usable sequences; Paris has only 14,887. Coverage is detailed in `coverage_train.csv` and `source_coverage_train_rank.csv`.

The first frozen pilot is complete and rejected for component integration. The added raw features improve fresh covered-flight ordinary/noncopy RMSE from 181.36 to 169.37 for January/July and from 129.95 to 123.11 for April/October. Its prescribed half-strength candidate-minus-control patch worsens pooled saved-component RMSE from 240.8732 to 240.9222. These are local OOF metrics, not leaderboard results. The original scores and protocol remain unchanged.

A separate stronger protocol now uses all eligible training months, the existing 1,500-tree production budget, finer feature bins, honest inner-day early stopping, and separate inner-only CNN encoders. Update strength is selected only from clean fresh inner predictions. The proposed direct normal-head update uses existing E/F probability/override confidence and preserves every baseline row outside its gate. It must improve the current component and its normal branch before further expansion.

Even the usable-trace gate reaches only part of the remaining error: for January/July, the broader probability-gated set contains 11.7% of current component SSE and ordinary records contain 10.6%. This cannot support an extrapolation to the public target without measured component gains.

Run with the workspace `.venv/bin/python`. `build_sequences.py` constructs label-free point tensors; `prepare_context.py` retains every existing feature; `cnn_screen.py` fits and encodes the CNN; `strong_screen.py` performs the larger fresh comparison. GPU invocations require the parent's explicit device allocation. CPU work uses two threads. Generated training tensors and context arrays reside here rather than in temporary caches.

Sources: [ADSB.lol historical data and ODbL1.0 license](https://www.adsb.lol/docs/open-data/historical/), [2025 archive](https://github.com/adsblol/globe_history_2025), [2026 archive](https://github.com/adsblol/globe_history_2026), and [official external-data eligibility](https://prc-data-challenge-2026.netlify.app/eligibility.html). Attribution: ADSB.lol contributors. New model and preparation code is our original implementation; source provenance is checkpointed in `SOURCE_STATUS.json`. Two direct timestamp/point-count checks are saved in `timestamp_manual_check.json`.
