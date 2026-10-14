#!/bin/bash
# After kaggle_adsb_job_v2 re-fetched the dropped/truncated 2025 days (kaggle-account-b/prc-adsb-refetch-2025):
# pull the output, check it, build a new day directory (all_v2: old days except the replaced ones, plus the new ones) and rebuild
# the ADS-B features into *_v2 files.  Nothing existing is overwritten.   Usage: rebuild_after_refetch.sh <scratch_dir>
# <scratch_dir> holds venv/ and adsb_full/ (the 413-day set built by run_v17_pipeline.sh).
set -euo pipefail
S="$1"; K="/opt/homebrew/opt/python@3.14/bin/python3.14 -m kaggle"; PY="$S/venv/bin/python"
export KAGGLE_CONFIG_DIR=${KAGGLE_SUBMITTER_DIR}      # second account only
cd "$(dirname "$0")"
R="$S/adsb_full/refetch"; mkdir -p "$R" "$S/adsb_full/all_v2"
$K kernels output kaggle-account-b/prc-adsb-refetch-2025 -p "$R" 2>&1 | grep -v "kaggle.json\|chmod" | tail -2
$PY - "$R" <<'EOF'
import sys, glob, pandas as pd
R = sys.argv[1]
log = pd.read_csv(glob.glob(R + "/**/log_*.csv", recursive=True)[0])
print(log[["day", "status", "release", "points", "ground_pts", "files", "failed_files", "truncated", "replicas_tried"]].to_string(index=False))
bad = log[(log.status != "ok") | (log.truncated == True) | (log.points < 500_000)]
print("PROBLEM DAYS:", bad.day.tolist() if len(bad) else "none")
EOF
# all_v2 = every old day except those re-fetched, then the re-fetched ones
rm -f "$S/adsb_full/all_v2/"adsb_*.parquet
for f in "$S/adsb_full/all/"adsb_*.parquet; do ln -s "$(python3 -c 'import os,sys;print(os.path.realpath(sys.argv[1]))' "$f")" "$S/adsb_full/all_v2/$(basename "$f")"; done
for f in $(find "$R" -name 'adsb_*.parquet'); do ln -sf "$f" "$S/adsb_full/all_v2/$(basename "$f")"; done
echo "days in all_v2: $(ls "$S/adsb_full/all_v2" | grep -c parquet)"
MONTHS=all NPROC=8 $PY build_features.py "$S/adsb_full/all_v2" "$S/adsb_full/features_425_v2_nostand.parquet" 2>&1 | grep -v Warning | head -4
$PY build_stand_table.py "$S/adsb_full/features_425_v2_nostand.parquet" "$S/adsb_full/stands_425_v2.parquet" 2>&1 | grep -v Warning | head -6
STANDS="$S/adsb_full/stands_425_v2.parquet" MONTHS=all NPROC=8 $PY build_features.py "$S/adsb_full/all_v2" "$S/adsb_full/features_425_v2.parquet" 2>&1 | grep -v Warning | head -4
echo REBUILD_FEATURES_DONE
