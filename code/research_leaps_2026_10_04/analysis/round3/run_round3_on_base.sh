#!/bin/zsh
# Apply the round-3 stack to a new base run (e.g. v19 outputs) in one go.
# usage: run_round3_on_base.sh <run_dir with validation_oof.parquet + rank_components.parquet> <out_dir> <version, e.g. 19>
# Writes <out_dir>/peaceful-bridge_v<N>.parquet (window + copy removal + ADS-B/OPDI corrector + LIRF arrival rule;
#    OPDI timings re-centred per airport-month by analysis/opdi/opdi_norm.py)
#    and <out_dir>/peaceful-bridge_v<N>L.parquet (same + published-mean level calibration; rename before upload if chosen).
# Inputs that live outside the repo (session scratch; rebuild with analysis/opdi/*.py and the EUROCONTROL CSV links if gone):
set -e
RUN_DIR=$1; OUT=$2; VER=$3
HERE=${0:A:h}
PY="${PRC_ROOT}/.venv/bin/python"
FEAT=${FEAT:-<scratch>}
SPD=${SPD:-<scratch>}
mkdir -p "$OUT"
"$PY" "$HERE/build_round3_base.py" "$FEAT" "$SPD/opdi/match_2025n.parquet" "$SPD/opdi/match_2026n.parquet" "$RUN_DIR" "$OUT/base_round3.parquet"
"$PY" "$HERE/post_lirf_arrival.py" "$OUT/base_round3.parquet" "$OUT/peaceful-bridge_v${VER}.parquet"
"$PY" "$HERE/apply_level.py" "$OUT/peaceful-bridge_v${VER}.parquet" "$SPD/ec/taxi_out_additional_time_2025.csv" "$SPD/ec/taxi_out_additional_time_2026.csv" "$OUT/peaceful-bridge_v${VER}L.parquet"
echo "done: $OUT/peaceful-bridge_v${VER}.parquet and $OUT/peaceful-bridge_v${VER}L.parquet"
