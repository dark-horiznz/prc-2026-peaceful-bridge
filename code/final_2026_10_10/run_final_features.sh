#!/bin/bash
# Final phase, stage A: label-free evidence for every departure of the final ranking file (Jan + Feb + Jun + Jul 2026).
# usage: run_final_features.sh <work_dir> <dir with final_ranking.parquet + final_submitting.parquet> <stand_map.parquet>
#   stand map: adsb/stands_425_v2 rebuilt from the 425 ADS-B days (exact map behind the served features), else the map
#   recovered by adsb/recover_stand_map.py
# Needs: <work_dir>/../data/comp (12 training files), the 2026 ADS-B day files (adsb/days), the extracted OPDI events
# (opdi/ev), and the served feature datasets of the training months (data/prc-*-features*) used by the trained models.
set -euo pipefail
W="$1"; FIN="$2"; STAND_MAP="$3"
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$HERE/../.venv/bin/python"
PW="$(cd "$W/.." && pwd)"
mkdir -p "$W/data" "$W/evidence" "$W/adsb" "$W/opdi"
for f in "$PW"/data/comp/training_*.parquet; do ln -sf "$f" "$W/data/"; done
cp -f "$FIN/final_ranking.parquet" "$FIN/final_submitting.parquet" "$W/data/"
export PRC_MOVEMENTS="$W/movements.parquet"

echo "== 1 movement table"
"$PY" "$HERE/features/movements.py" "$W/data" "$W/movements.parquet" --rank final_ranking.parquet

echo "== 2 ADS-B: matching with the stand map, export"
cd "$HERE/adsb"
cp -f "$STAND_MAP" "$W/adsb/stands_final.parquet"
STANDS="$W/adsb/stands_final.parquet" MONTHS=all NPROC=6 "$PY" build_features.py "$PW/adsb/days" "$W/adsb/feat_final.parquet"
mkdir -p "$W/adsb/export" && "$PY" export_adsb_dataset.py "$W/adsb/feat_final.parquet" "$W/adsb/export"

echo "== 3 OPDI: link, re-centre per airport-month, export"
cd "$HERE/opdi"
"$PY" opdi_match.py "$PW/opdi/ev" "$W/adsb/feat_final.parquet" "$W/opdi/match.parquet"
"$PY" opdi_norm.py "$W/opdi/match.parquet" "$W/opdi/match_n.parquet"
"$PY" -c "import sys, pandas as pd; pd.read_parquet(sys.argv[1]).iloc[:0].to_parquet(sys.argv[2])" "$W/opdi/match_n.parquet" "$W/opdi/empty.parquet"
"$PY" export_opdi_dataset.py "$W/opdi/empty.parquet" "$W/opdi/match_n.parquet" "$W/opdi"

echo "== 4 context features (all ranking months, all movements)"
"$PY" "$HERE/features/context_features.py" "$W/movements.parquet" "$W/context_rank.parquet" --months 2026-01,2026-02,2026-06,2026-07

echo "== 5 merge with the served training-month datasets -> evidence/{adsb,opdi,context}_features.parquet"
"$PY" "$HERE/features/merge_evidence.py" "$W" "$PW/data"
echo "FEATURES_DONE"
