# Ideas for v1 Baseline
- Use LightGBM Regressor.
- Use basic features derived from the timestamps `MVT_TIME_UTC_mvt` relative to planning times.
- `AOBT_3_flt` is a major leak/strong feature. We will definitely use it.
- Categorical target encoding or native handling by LightGBM for airports, stands, and runways.

# Ideas for v2 (Next Iterations)
- **Congestion Features**: Count how many departures and arrivals occurred in the prior 15, 30, and 60 minutes at the same airport (`ADEP_mvt`).
- **Weather / External Data**: The dataset doesn't explicitly have weather, but time of day/month inherently captures some seasonality.
- **Stand-to-Runway mapping**: Hardcode or dynamically calculate typical taxi times between each `STAND_mvt` and `RUNWAY_mvt` pair as a historical moving average.
- **Flight Operator specific tendencies**: Some airlines might taxi faster.
- **Wake turbulence category**: Heavy planes (`WK_TBL_CAT_flt`) typically require more spacing and might taxi differently.
