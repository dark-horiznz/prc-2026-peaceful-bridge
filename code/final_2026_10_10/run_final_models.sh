#!/bin/bash
# Final phase, stage B: base model scores, post-processing chain, stacker and rules -> submission files.
# usage: run_final_models.sh <work_dir> <F models dir> <kumo/ag outputs dir>
#   <F models dir>: saved boosters + feature_spec.json of prc-2026-final-train-f (MODE=train)
#   <kumo/ag outputs dir>: outputs of prc-2026-final-kumo-{da,db,ra,rb,c} and prc-2026-final-ag (kumo_rank.parquet,
#                          kumo_copy_rank.parquet, ag_rank.parquet in sub-folders named after the kernels)
set -euo pipefail
W="$1"; FM="$2"; AUX="$3"
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$HERE/../.venv/bin/python"; R="$HERE/.."
FZ="$R/research_goal220_2026_10_07/data"; PW="$(cd "$W/.." && pwd)"
mkdir -p "$W/base_f" "$W/post_f" "$W/rome/v10/data" "$W/rome/v10/work" "$W/stack" "$W/submission"
export PRC_MOVEMENTS="$W/movements.parquet"

if [ -z "${ONLY_ROME:-}" ]; then
echo "== B1 base system F on every ranking departure (saved models, same feature code)"
cd "$W/base_f"
PRC_MODE=predict PRC_KAGGLE_INPUT="$W/data" PRC_MODELS="$FM" PRC_ADSB="$W/evidence/adsb_features.parquet" \
PRC_OPDI="$W/evidence/opdi_features.parquet" PRC_CTX="$W/evidence/context_features.parquet" \
PRC_WX_DIR="$R/research_below200/round2/weather" PRC_BASE="$W/base_f" PRC_TMP="$W/base_f/tmp" PRC_NCPU=8 \
"$PY" "$HERE/kaggle/run_nb_local.py" "$HERE/kaggle/prc-2026-final-predict-f/prc-2026-final-predict-f.ipynb"
fi

if [ ! -f "$W/rome/rome_gated_final.parquet" ]; then
echo "== B2 Rome copy head (exp13 recipe) on the v10 feature table of the final data"
for f in "$W"/data/training_*.parquet; do ln -sf "$f" "$W/rome/v10/data/"; done
ln -sf "$W/data/final_ranking.parquet" "$W/rome/v10/data/ranking.parquet"
( cd "$R/prc_taxi_v10_research" && PRC_ROOT="$W/rome/v10" "$PY" feats.py > "$W/rome/feats.log" )
PRC_V10_WORK="$W/rome/v10/work" PRC_ROME_OUT="$W/rome/rome_head_final.parquet" "$PY" "$HERE/rome/rome_head.py"
echo "== B2b Rome copy head with same-airline same-stand arrival context, NM-gated (the head behind v26-v28)"
mkdir -p "$W/rome/gated/fold_feature_cache"
"$PY" -c "
import sys, numpy as np, pandas as pd
A = pd.read_parquet(sys.argv[1], columns=['MVT_ID', 'PHASE']); S = pd.DataFrame({'MVT_ID': A.loc[A.PHASE == 'DEP', 'MVT_ID'].to_numpy()})
for c in ['hex', 'reg', 'actype', 'match_cs']: S[c] = pd.Series([None] * len(S), dtype='object')
for c in ['prev_landing', 'prev_inblock', 'turn_min', 'partial', 'st_known', 'unc_st', 'taxi_left_st', 'taxi_at_st', 'taxi_first', 'n_pts', 'max_gap',
          'stand_lat', 'stand_lon', 'first_lat', 'first_lon', 'dt_takeoff', 'rest_dur', 'st_dist_min', 'd_first_st']: S[c] = np.nan
S.to_parquet(sys.argv[2], index=False)" "$W/movements.parquet" "$W/rome/gated/adsb_stub.parquet"
( cd "$W/rome/gated" && export PRC_ADSB_RAW="$W/rome/gated/adsb_stub.parquet" PRC_V10_WORK="$W/rome/v10/work" && \
  "$PY" "$HERE/rome_gated/build_rome_features.py" > build.log && "$PY" "$HERE/rome_gated/build_extra_features.py" >> build.log && \
  "$PY" "$HERE/rome_gated/rome_gated_full.py" "$W/rome/rome_gated_final.parquet" )
fi

[ -n "${ONLY_ROME:-}" ] && { echo ROME_DONE; exit 0; }
echo "== B3 post-processing chain"
"$PY" "$HERE/post/run_post.py" --oof-heads "$FZ/frozen_validation/F_heads.parquet" \
  --oof-raw "$PW/kout*/prc-2026-taxi-out-v26[abc]/prc2026/outputs/oof_fold_*.parquet" --movements "$W/movements.parquet" \
  --evidence-dir "$W/evidence" --rank-comp "$W/base_f/prc2026/outputs/rank_components.parquet" \
  --rome-head "$W/rome/rome_gated_final.parquet" --kumo-copy "$AUX/kumo_copy_rank.parquet" \
  --kumo-direct "$AUX/kumo_direct_rank.parquet" --kumo-resid "$AUX/kumo_resid_rank.parquet" --ag "$AUX/ag_rank.parquet" --head-gate 3000 --out "$W/post_f"

echo "== B4 neighbour-aggregate stacker refitted on system F"
"$PY" -c "import sys, pandas as pd; C = pd.read_parquet(sys.argv[1]); C[['MVT_ID']].assign(pred=C.ag).to_parquet(sys.argv[2], index=False)" "$W/post_f/rank_post.parquet" "$W/stack/rank_ag.parquet"
( cd "$HERE/stacker" && PRC_STACK_CACHE="$W/stack" PRC_STACK_EVAL="$PW/F_val_prestack.parquet" PRC_STACK_RANK="$W/stack/rank_ag.parquet" "$PY" prepare.py > "$W/stack/prepare.log" )
"$PY" "$HERE/stacker/stacker.py" full "$W/stack" "$W/stack/stacker_rank.parquet"
"$PY" "$HERE/post/apply_stacker.py" "$W/post_f/rank_post.parquet" "$W/stack/stacker_rank.parquet" "$W/movements.parquet" "$W/post_f/stacked_pred.parquet"

echo "== B4b raw-trajectory normal-taxi head (own-aircraft ADS-B sequence CNN + LightGBM, fitted on 2025)"
mkdir -p "$W/traj"
export PRC_TRAJ_MAXROWS=1300000   # CNN on every usable ordinary 2025 departure
while [ -f "$W/traj/.fitting" ]; do sleep 60; done   # a separate fit of the trajectory models is still running
if [ ! -f "$W/traj/traj_rank.parquet" ]; then
  ( cd "$W/base_f" && PRC_MODE=predict PRC_KAGGLE_INPUT="$W/data" PRC_MODELS="$FM" PRC_ADSB="$W/evidence/adsb_features.parquet" \
    PRC_OPDI="$W/evidence/opdi_features.parquet" PRC_CTX="$W/evidence/context_features.parquet" \
    PRC_WX_DIR="$R/research_below200/round2/weather" PRC_BASE="$W/traj" PRC_TMP="$W/traj/tmp" PRC_NCPU=8 \
    "$PY" "$HERE/trajectory/dump_rank_features.py" "$HERE/kaggle/prc-2026-final-predict-f/prc-2026-final-predict-f.ipynb" "$W/traj/rank_X.parquet" > "$W/traj/dump.log" )
  "$PY" "$HERE/trajectory/traj_final.py" "$W/traj" "$W/adsb/feat_final.parquet" "$W/movements.parquet" "$W/traj/rank_X.parquet" "$PW/adsb/all_final" > "$W/traj/traj.log"
fi
for k in 1 2; do   # two more seeds of the CNN + LightGBM; their candidates are averaged
  [ -f "$W/traj/traj_rank_s$k.parquet" ] || for st in cnn lgb; do PRC_TRAJ_SEED=$k "$PY" "$HERE/trajectory/traj_final.py" "$W/traj" \
    "$W/adsb/feat_final.parquet" "$W/movements.parquet" "$W/traj/rank_X.parquet" "$PW/adsb/all_final" "$st" >> "$W/traj/traj_seeds.log"; done
done
"$PY" "$HERE/post/apply_trajectory.py" "$W/post_f/rank_post.parquet" "$W/post_f/stacked_pred.parquet" \
  "$W/traj/traj_rank.parquet,$W/traj/traj_rank_s1.parquet,$W/traj/traj_rank_s2.parquet" "$W/post_f/system_pred.parquet"

echo "== B5 rules + submission files"
"$PY" "$HERE/post/final_rules.py" "$W/post_f/system_pred.parquet" "$W/movements.parquet" "$W/rome/rome_head_final.parquet" \
  "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" \
  "$W/data/final_submitting.parquet" "$W/submission/rules_out.parquet" --caps --report "$W/submission/rules_report.json"

echo "== B6 daily reconciliation with EUROCONTROL's daily pre-departure delay (priors fitted on the 2025 out-of-fold prediction)"
"$PY" "$HERE/post/apply_daily.py" "$W/submission/rules_out.parquet" "$W/movements.parquet" "$PW/pru/all_pre_departure_delays_2025.csv" \
  "$PW/pru/all_pre_departure_delays_2026.csv" "$PW" "$W/submission/daily.parquet" > "$W/submission/daily_report.json"

echo "== B7 training data of the meta-corrector: 2025 month-out prediction with the trajectory patch and the rule steps, then the"
echo "   daily layer month by month (trajectory candidates: trajectory/traj_fold.py, six month pairs held out, every usable row)"
for pr in 1,7 2,6 3,9 4,10 5,11 8,12; do k=${pr/,/-}
  [ -f "$PW/traj_fold/cand_${k}_r1300k.parquet" ] || for st in cnn lgb; do
    ( cd "$PW/traj_fold" && PRC_TRAJ_MAXROWS=1300000 "$PY" "$HERE/trajectory/traj_fold.py" "$PW/traj_fold" $pr $st > "$PW/traj_fold/${st}_${k}_full.log" ); done
done
mkdir -p "$PW/daily"
"$PY" "$HERE/validation/rules_oof.py" "$PW" "$PW/daily/sys_rules.parquet"
for g in 1,5,9 2,6,10 3,7,11 4,8,12; do
  PRC_SYS_FILE="$PW/daily/sys_rules.parquet" "$PY" "$HERE/validation/daily_mo12.py" "$PW/daily/mo12_rulesmo12_${g//,/_}.parquet" $g > "$PW/daily/mo12_rulesmo12_${g//,/_}.log" &
done; wait

echo "== B8 ADS-B sequence summaries (2025 training sequences and the ranking sequences of B4b)"
TL="$R/research_goal220_2026_10_07/trajectory_learning"
"$PY" "$HERE/trajectory/sequence_summary.py" "$TL/matches_train.parquet" "$TL/sequences_train.npy" "$W/traj/seqsum_train.parquet"
"$PY" "$HERE/trajectory/sequence_summary.py" "$W/traj/matches_rank.parquet" "$W/traj/sequences_rank.npy" "$W/traj/seqsum_rank.parquet"

echo "== B9 meta-corrector: day diagnostics of the daily layer, trajectory candidate and sequence summaries; long-row stage"
META_LONG=1 META_DIAG=1 META_PDD25="$PW/pru/all_pre_departure_delays_2025.csv" META_PDD26="$PW/pru/all_pre_departure_delays_2026.csv" \
META_TRAJ25="$PW/traj_fold/cand_*_r1300k.parquet" META_TRAJ26="$W/traj/traj_rank.parquet,$W/traj/traj_rank_s1.parquet,$W/traj/traj_rank_s2.parquet" \
META_SEQ25="$W/traj/seqsum_train.parquet" META_SEQ26="$W/traj/seqsum_rank.parquet" META_MO12_OUT="$W/submission/meta_mo12_2025.parquet" \
META_ADSB25="$W/evidence/adsb_features.parquet" META_ADSB26="$W/evidence/adsb_features.parquet" \
  "$PY" "$HERE/post/meta_corrector.py" "$W/submission/daily.parquet" "$W/submission/daily_daily_sidecar.parquet" "$W/post_f/rank_post.parquet" \
  "$W/movements.parquet" "$PW/daily/mo12_rulesmo12_*_m*.parquet" "$FZ/frozen_validation/F_heads.parquet" "$W/submission/meta.parquet"

echo "== B9b Rome long-row re-solve: Rome airport-days solved again with the meta-corrected ordinary departures, half step"
"$PY" "$HERE/post/rome_resolve.py" "$W/submission/meta.parquet" "$W/submission/daily_daily_sidecar.parquet" "$W/movements.parquet" \
  "$PW/pru/all_pre_departure_delays_2025.csv" "$PW/pru/all_pre_departure_delays_2026.csv" "$PW" "$W/submission/resolved.parquet"

echo "== B10 evidence steps: recovered-orphan window and stand-departure blend (fitted on the 2025 month-out meta prediction)"
"$PY" "$HERE/post/evidence_rules.py" "$W/submission/resolved.parquet" "$W/movements.parquet" "$W/evidence/adsb_features.parquet" \
  "$W/submission/meta_mo12_2025.parquet" "$W/submission/evidence_out.parquet" --report "$W/submission/evidence_report.json"
echo "== B11 take-off-time precision rule at LFPG (off-grid take-off seconds mark a long-label regime; offset from the 2025 rows)"
ALSO=(); [ -f "$W/data/ranking.parquet" ] && ALSO=(--also "$W/data/ranking.parquet")
"$PY" "$HERE/post/mvt_grid_rule.py" "$W/submission/evidence_out.parquet" "$W/data/final_ranking.parquet" "$W/movements.parquet" \
  "$W/submission/grid_out.parquet" "${ALSO[@]}" --report "$W/submission/mvt_grid_report.json"
echo "== B12 level re-assertion at airport-months whose published EUROCONTROL mean is an exact reference (EGLL)"
"$PY" "$HERE/post/level_final.py" "$W/submission/grid_out.parquet" "$W/data/final_ranking.parquet" "$W/movements.parquet" \
  "$FZ/frozen_rank/taxi_out_additional_time_2025.csv" "$FZ/frozen_rank/taxi_out_additional_time_2026.csv" \
  "$W/submission/level_out.parquet" --report "$W/submission/level_final_report.json"
echo "== B13 release blend: January / July rows averaged with the run of the same chain on the public ranking release"
echo "   (PUBLIC_RUN = that run's submission file, i.e. the v45 upload; W/data/ranking.parquet = the public release)"
if [ -n "${PUBLIC_RUN:-}" ]; then
  "$PY" "$HERE/post/release_blend.py" "$W/submission/level_out.parquet" "$PUBLIC_RUN" "$W/data/final_ranking.parquet" \
    "$W/data/ranking.parquet" "$W/submission/release_out.parquet" --report "$W/submission/release_blend_report.json"
else
  echo "   PUBLIC_RUN not set: no blend"; cp "$W/submission/level_out.parquet" "$W/submission/release_out.parquet"
fi
echo "== B14 public-board experiments only (v47-v50): leaderboard-weighted generation blend; not used by the final file (REF_DIR = scored uploads)"
if [ -n "${REF_DIR:-}" ]; then
  "$PY" "$HERE/post/generation_blend.py" "$HERE/post/generation_blend_spec.json" "$REF_DIR" "$W/submission/release_out.parquet" \
    "$W/data/ranking.parquet" "$W/data/final_ranking.parquet" "$W/submission/generation_public.parquet" "$W/submission/generation_out.parquet"
else
  echo "   REF_DIR not set: no blend"; cp "$W/submission/release_out.parquet" "$W/submission/generation_out.parquet"
fi
echo "== B15 stronger learned corrections on every month outside LIRF (STRONG_RUN = level_out.parquet of this chain run with"
echo "   KUMO_W=0.6 STACK_W=0.75 META_W=1.4 META_WL=0.84)"
if [ -n "${STRONG_RUN:-}" ]; then
  "$PY" "$HERE/post/strong_feb_jun.py" "$W/submission/release_out.parquet" "$W/submission/level_out.parquet" "$STRONG_RUN" \
    "$W/data/ranking.parquet" "$W/data/final_ranking.parquet" "$W/submission/peaceful-bridge_final.parquet" --all-months
else
  echo "   STRONG_RUN not set: unchanged"; cp "$W/submission/release_out.parquet" "$W/submission/peaceful-bridge_final.parquet"
fi
echo "MODELS_DONE"
