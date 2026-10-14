#!/bin/bash
# v29 = the January / July part of the final pipeline, on the public ranking file (a check of the rebuilt pipeline on the
# public leaderboard before the single final submission).  Uses the base system F trained by prc-2026-final-train-f
# (its MODE=train run also scores the public ranking rows), the production Kumo / AutoGluon / Kumo-copy heads of these
# rows, the Rome heads re-fitted here, the post chain, the stacker refitted on F and the rule steps.
# usage: [HEAD_GATE=3000] build_v29.sh <out_dir> <train-f output dir>   (HEAD_GATE: Kumo / AG heads gate, as in the final file)
set -euo pipefail
O="$1"; TF="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$HERE/../.venv/bin/python"; R="$HERE/.."
FZ="$R/research_goal220_2026_10_07/data"; PW=${PRC_WORK}
MOV="$FZ/raw_all.parquet"; export PRC_MOVEMENTS="$MOV"
mkdir -p "$O/post" "$O/stack"
RC=$(find "$TF" -name rank_components.parquet | head -1); echo "base components: $RC"
"$PY" "$HERE/post/run_post.py" --oof-heads "$FZ/frozen_validation/F_heads.parquet" \
  --oof-raw "$PW/kout*/prc-2026-taxi-out-v26[abc]/prc2026/outputs/oof_fold_*.parquet" --movements "$MOV" \
  --evidence-dir "$PW/evid_v2" --rank-comp "$RC" --rome-head "$PW/rome_gated_jj/rome_gated_rank.parquet" \
  --kumo-copy "$PW/kout_sorc/prc-2026-kumo3-c/prc2026/outputs/kumo_copy_rank.parquet" \
  --kumo-direct "$FZ/frozen_rank/normal_head.parquet" --kumo-resid "$FZ/frozen_rank/residual_head.parquet" \
  --ag "$FZ/frozen_rank/F_ag.parquet" ${HEAD_GATE:+--head-gate "$HEAD_GATE"} --out "$O/post"
"$PY" -c "import sys, pandas as pd; C = pd.read_parquet(sys.argv[1]); C[['MVT_ID']].assign(pred=C.ag).to_parquet(sys.argv[2], index=False)" "$O/post/rank_post.parquet" "$O/stack/rank_ag.parquet"
( cd "$HERE/stacker" && PRC_STACK_CACHE="$O/stack" PRC_STACK_EVAL="$PW/F_val_prestack.parquet" PRC_STACK_RANK="$O/stack/rank_ag.parquet" "$PY" prepare.py > "$O/stack/prepare.log" )
"$PY" "$HERE/stacker/stacker.py" full "$O/stack" "$O/stack/stacker_rank.parquet"
"$PY" "$HERE/post/apply_stacker.py" "$O/post/rank_post.parquet" "$O/stack/stacker_rank.parquet" "$MOV" "$O/post/system_pred.parquet"
"$PY" "$HERE/post/final_rules.py" "$O/post/system_pred.parquet" "$MOV" "$PW/rome_head_jj.parquet" \
  "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" \
  "$PW/data/comp/submitting.parquet" "$O/peaceful-bridge_v29.parquet" --report "$O/rules_report.json" > /dev/null
"$PY" "$HERE/validation/final_sanity.py" "$O/peaceful-bridge_v29.parquet" "$MOV" "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" \
  "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" ${PRC_DOWNLOADS}/peaceful-bridge_v28.parquet | tail -3
echo "V29_DONE $(shasum -a 256 "$O/peaceful-bridge_v29.parquet" | cut -c1-12)"
