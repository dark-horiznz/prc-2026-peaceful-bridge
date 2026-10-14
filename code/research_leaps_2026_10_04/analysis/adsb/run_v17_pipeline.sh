#!/bin/bash
# v17 pipeline: pull the 10-month 2025 extracts from Kaggle, rebuild the stand map on all days, rebuild features,
# then stage 1 (10 months) -> stage 2 corrector (Jan+Jul CV) -> build.  Usage: run_v17_pipeline.sh <scratch_dir>
set -euo pipefail
S="$1"; K="/opt/homebrew/opt/python@3.14/bin/python3.14 -m kaggle"; PY="$S/venv/bin/python"
cd "$(dirname "$0")"
mkdir -p "$S/adsb_full/2025b" "$S/adsb_full/all"
for k in 1 2 3 4 5; do
  $K kernels output sorcererbi/prc-adsb-extract-2025b$k -p "$S/adsb_full/2025b/b$k" 2>&1 | grep -v "kaggle.json\|chmod" | tail -1
  ln -sf "$S/adsb_full/2025b/b$k/adsb/"adsb_*.parquet "$S/adsb_full/all/"
done
echo "days available: $(ls "$S/adsb_full/all" | grep -c parquet)"
# 1) features for every day without the stand map (stand map is learned from these rest positions)
MONTHS=all NPROC=8 $PY build_features.py "$S/adsb_full/all" "$S/adsb_full/features_425_nostand.parquet" 2>&1 | grep -v Warning | head -4
# 2) stand map from all days
$PY build_stand_table.py "$S/adsb_full/features_425_nostand.parquet" "$S/adsb_full/stands_425.parquet" 2>&1 | grep -v Warning
# 3) features for every day with the stand map + partial tracks
STANDS="$S/adsb_full/stands_425.parquet" MONTHS=all NPROC=8 $PY build_features.py "$S/adsb_full/all" "$S/adsb_full/features_425.parquet" 2>&1 | grep -v Warning | head -4
echo PIPELINE_FEATURES_DONE
