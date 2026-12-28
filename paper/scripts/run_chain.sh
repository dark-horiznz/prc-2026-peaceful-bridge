#!/bin/bash
# Rebuild the month-held-out 2025 predictions of the post-processing chain, stage by stage.
set -euo pipefail
# PRC_CODE = code/ of this repository, PRC_WORK = working folder, PRC_HEADS = branch predictions, PRC_CHAIN = output folder
PW="$PRC_WORK"; H="$PRC_CODE/final_2026_10_10"; PY="${PYTHON:-python}"; HERE="$(cd "$(dirname "$0")" && pwd)"
C="$PRC_CHAIN"; mkdir -p "$C"
"$PY" "$HERE/rules_oof.py" "$PW" "$C/sys_rules.parquet" > "$C/rules.log"
for g in 1,5,9 2,6,10 3,7,11 4,8,12; do
  PRC_WORK="$PW" PRC_SYS_FILE="$C/sys_rules.parquet" "$PY" "$H/validation/daily_mo12.py" "$C/mo12_${g//,/_}.parquet" $g > "$C/mo12_${g//,/_}.log" 2>&1 &
done; wait
echo daily done
META_LONG=1 META_DIAG=1 META_PDD25="$PW/pru/all_pre_departure_delays_2025.csv" META_TRAJ25="$PW/traj_fold/cand_*_r1300k.parquet" \
META_SEQ25="$PW/final/traj/seqsum_train.parquet" META_ADSB25="$PW/final/evidence/adsb_features.parquet" META_MO12_OUT="$C/meta_mo12.parquet" \
  "$PY" "$H/post/meta_corrector.py" /dev/null /dev/null /dev/null "$PW/final/movements.parquet" "$C/mo12_*_m*.parquet" \
  "$PRC_HEADS" /dev/null > "$C/meta.log" 2>&1 || true
test -f "$C/meta_mo12.parquet" && echo CHAIN_OK
