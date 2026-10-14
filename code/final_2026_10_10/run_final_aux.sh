#!/bin/bash
# Final phase, stage C: private Kaggle datasets of the final data/evidence and the auxiliary-head kernels
# (Kumo direct x2, Kumo residual x2, Kumo copy classifier on GPU; AutoGluon LightGBM-XT on CPU).
# usage: run_final_aux.sh <work_dir> <owner: sorcererbi | kaggle-account-b> [kernels...]
# Credentials stay in their usual places: ~/.kaggle (sorcererbi) or the second account's launcher folder.
set -euo pipefail
W="$1"; OWNER="$2"; shift 2
KERNELS=("$@"); [ ${#KERNELS[@]} -eq 0 ] && KERNELS=(kumo-da kumo-db kumo-ra kumo-rb kumo-c ag)
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$HERE/../.venv/bin/python"
if [ "$OWNER" = "kaggle-account-b" ]; then export KAGGLE_CONFIG_DIR=${KAGGLE_SUBMITTER_DIR}; fi
K="python3.14 -m kaggle"
if [ ! -f "$W/kaggle_datasets/.created_$OWNER" ]; then
  "$PY" "$HERE/kaggle/stage_datasets.py" "$W" "$OWNER" "$W/kaggle_datasets"
  for d in prc-2026-final-data prc-adsb-features-final prc-opdi-features-final prc-context-features-final; do
    $K datasets create -p "$W/kaggle_datasets/$d" -q 2>&1 | grep -v "chmod\|readable" | tail -1
  done
  touch "$W/kaggle_datasets/.created_$OWNER"
fi
# datasets must be ready before a kernel can mount them
for d in prc-2026-final-data prc-adsb-features-final prc-opdi-features-final prc-context-features-final; do
  until $K datasets status "$OWNER/$d" 2>&1 | grep -q ready; do sleep 20; done
done
PRC_KAGGLE_OWNER="$OWNER" "$PY" "$HERE/kaggle/build_final_aux.py" > /dev/null
for k in "${KERNELS[@]}"; do
  d="$HERE/kaggle/prc-2026-final-$k"
  if [ "$OWNER" = "kaggle-account-b" ]; then
    flag=$([ "$k" = "ag" ] && echo "" || echo "--gpu")
    python3 ${KAGGLE_SUBMITTER_DIR}/submitter.py "$d/prc-2026-final-$k.ipynb" "$d/kernel-metadata.json" --no-competition $flag --internet --no-wait 2>&1 | grep -E "Started|error|Error|session"
  else
    $K kernels push -p "$d" 2>&1 | grep -v "chmod\|readable"
  fi
done
