#!/bin/bash
# v30 = v29 (January / July part of the final pipeline on the public ranking file) + the raw-trajectory normal-taxi patch,
# scored with the trajectory CNN + LightGBM fitted for the final file (a public check of the step before the final submission).
# usage: build_v30.sh <v29 out_dir> <final traj dir with cnn_full.pt + traj_lgbm.txt> <out_dir>
set -euo pipefail
V29="$1"; TM="$2"; O="$3"
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$HERE/../.venv/bin/python"; R="$HERE/.."
FZ="$R/research_goal220_2026_10_07/data"; PW=${PRC_WORK}
MOV="$FZ/raw_all.parquet"; mkdir -p "$O/traj"
if [ ! -f "$O/traj/rank_X_public.parquet" ]; then   # base features of the public ranking rows (v24 canonical matrix = same 227 columns)
  "$PY" -c "
import json, sys, pandas as pd
cols = json.load(open(sys.argv[1]))['columns']
X = pd.read_parquet(sys.argv[2], columns=['MVT_ID', 'split'] + cols); X[X.split == 'rank'].drop(columns='split').to_parquet(sys.argv[3], index=False)
" "$R/research_goal220_2026_10_07/trajectory_learning/context_meta.json" "$FZ/canonical_dataset/canonical_X_v24.parquet" "$O/traj/rank_X_public.parquet"
fi
for st in seq cnn lgb; do
  PRC_TRAJ_MODELS="$TM" "$PY" "$HERE/trajectory/traj_final.py" "$O/traj" "$PW/adsb/feat_jj26_rec2.parquet" "$MOV" "$O/traj/rank_X_public.parquet" \
    "$PW/adsb/all_final" "$st" >> "$O/traj/traj.log"
done
"$PY" "$HERE/post/apply_trajectory.py" "$V29/post/rank_post.parquet" "$V29/post/system_pred.parquet" "$O/traj/traj_rank.parquet" "$O/system_pred.parquet"
"$PY" "$HERE/post/final_rules.py" "$O/system_pred.parquet" "$MOV" "$PW/rome_head_jj.parquet" \
  "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" \
  "$PW/data/comp/submitting.parquet" "$O/peaceful-bridge_v30.parquet" --report "$O/rules_report.json" > /dev/null
"$PY" "$HERE/validation/final_sanity.py" "$O/peaceful-bridge_v30.parquet" "$MOV" "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" \
  "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" "$V29/peaceful-bridge_v29.parquet" | tail -3
echo "V30_DONE $(shasum -a 256 "$O/peaceful-bridge_v30.parquet" | cut -c1-12)"
