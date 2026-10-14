#!/bin/bash
# Copy the code needed to reproduce the final submission (plus its research lineage) into a clean repository folder.
# Code, notebooks and docs only: no competition data, model files, caches or credentials.
# usage: export_repo.sh <export_dir>
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"; DST="$1"; mkdir -p "$DST"
INC=(final_2026_10_10 PRC_2026_Kumo_Tabular_Kaggle.ipynb prc_taxi_v10_research/load.py prc_taxi_v10_research/feats.py
     research_jump_2026_10_05/kaggle_v26 research_jump_2026_10_05/kaggle_v24/v24a research_jump_2026_10_05/kaggle_v24/build_v24.py
     research_jump_2026_10_05/kaggle_kumo2/build_kumo2.py research_jump_2026_10_05/kaggle_kumo3/build_kumo3.py
     research_jump_2026_10_05/codex_residuals/residual_feature_research.py research_jump_2026_10_05/codex_rome
     research_jump_2026_10_05/codex_setmodel research_jump_2026_10_05/post_v23.py research_jump_2026_10_05/stage3.py
     research_jump_2026_10_05/assemble_v23.py research_jump_2026_10_05/tail
     research_leaps_2026_10_04/analysis/adsb research_leaps_2026_10_04/analysis/opdi research_leaps_2026_10_04/analysis/round3
     research_gap_2026_10_04/rome research_automl_2026_10_07/ag_cell.py research_automl_2026_10_07/build_automl.py
     research_goal220_2026_10_07/trajectory_learning/build_sequences.py research_goal220_2026_10_07/trajectory_learning/cnn_screen.py
     research_goal220_2026_10_07/trajectory_learning/prepare_context.py research_goal220_2026_10_07/trajectory_learning/strong_screen.py
     research_goal220_2026_10_07/trajectory_learning/audit_strong.py research_goal220_2026_10_07/trajectory_learning/README.md
     research_goal220_2026_10_07/trajectory_learning/STRONG_RESULTS.md research_goal220_2026_10_07/trajectory_learning/protocol.json
     research_goal220_2026_10_07/trajectory_learning/strong_protocol.json research_goal220_2026_10_07/trajectory_learning/context_meta.json
     research_brainstorm_2026_10_07/codex_regime/build_features.py research_brainstorm_2026_10_07/codex_regime/config.py)
cd "$SRC"
rsync -a --relative --prune-empty-dirs \
  --exclude '*.parquet' --exclude '*.npy' --exclude '*.npz' --exclude '*.pkl' --exclude '*.cbm' --exclude '*.ubj' --exclude '*.pt' \
  --exclude '*.log' --exclude '__pycache__' --exclude 'cache/' --exclude 'models/' --exclude 'results/' --exclude 'kaggle_logs/' \
  --exclude 'kaggle.json' --exclude '*.zip' --exclude '*.tar*' --exclude '.DS_Store' \
  "${INC[@]}" "$DST/"
# no credentials may leave this machine
if grep -rIlE --exclude=export_repo.sh '"key"\s*:\s*"[0-9a-f]{32}"|KAGGLE_KEY=|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}' "$DST" ; then echo "CREDENTIAL-LIKE STRING FOUND: aborting"; exit 1; fi
du -sh "$DST"; find "$DST" -type f | wc -l
