#!/bin/bash
# v31 = the final pipeline's January / July part on the public ranking file with the final-file settings: Kumo / AG heads
# gated to n and prediction <= 3000 s, trajectory head averaged over three seeds, base system F averaged over the runs given
# (train-f seeds 0,1 [+ train-f2 seeds 2,3]; pass the same dir twice for two seeds).
# usage: build_v31.sh <out_dir> <train-f output dir> <train-f2 output dir> <public traj dir (traj_rank*.parquet)>
set -euo pipefail
O="$1"; TF="$2"; TF2="$3"; TJ="$4"
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$HERE/../.venv/bin/python"; R="$HERE/.."
FZ="$R/research_goal220_2026_10_07/data"; PW=${PRC_WORK}; MOV="$FZ/raw_all.parquet"
mkdir -p "$O/components"
"$PY" "$HERE/post/average_components.py" "$O/components/rank_components.parquet" \
  "$(find "$TF" -name rank_components.parquet | head -1)" "$(find "$TF2" -name rank_components.parquet | head -1)"
HEAD_GATE=3000 "$HERE/build_v29.sh" "$O/base" "$O/components" > "$O/base.log" 2>&1
"$PY" "$HERE/post/apply_trajectory.py" "$O/base/post/rank_post.parquet" "$O/base/post/system_pred.parquet" \
  "$TJ/traj_rank.parquet,$TJ/traj_rank_s1.parquet,$TJ/traj_rank_s2.parquet" "$O/system_pred.parquet"
"$PY" "$HERE/post/final_rules.py" "$O/system_pred.parquet" "$MOV" "$PW/rome_head_jj.parquet" \
  "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" \
  "$PW/data/comp/submitting.parquet" "$O/peaceful-bridge_v31.parquet" --report "$O/rules_report.json" > /dev/null
"$PY" "$HERE/validation/final_sanity.py" "$O/peaceful-bridge_v31.parquet" "$MOV" "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" \
  "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" "$PW/v30/peaceful-bridge_v30.parquet" | tail -3
echo "V31_DONE $(shasum -a 256 "$O/peaceful-bridge_v31.parquet" | cut -c1-12)"
