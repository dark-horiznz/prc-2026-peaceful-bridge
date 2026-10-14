#!/bin/bash
# pulls notebook source + run status of every Kaggle job used by the pipeline (read-only)
OUT="$(cd "$(dirname "$0")/.." && pwd)/kaggle_evidence"; KG="/opt/homebrew/bin/python3 -c 'from kaggle.cli import main; main()'"
pull() { # <config dir> <owner> <slug...>
  cd=$1; owner=$2; shift 2
  for s in "$@"; do
    d="$OUT/$owner/$s"; mkdir -p "$d"
    KAGGLE_CONFIG_DIR=$cd /opt/homebrew/bin/python3 -c 'from kaggle.cli import main; main()' kernels pull "$owner/$s" -p "$d" -m >/dev/null 2>"$d/pull.err" || echo "pull failed: $owner/$s"
    KAGGLE_CONFIG_DIR=$cd /opt/homebrew/bin/python3 -c 'from kaggle.cli import main; main()' kernels status "$owner/$s" > "$d/status.txt" 2>&1
    [ -s "$d/pull.err" ] || rm -f "$d/pull.err"
    echo "$owner/$s: $(tail -1 "$d/status.txt" | cut -c1-110)"
  done
}
SORC=${KAGGLE_CONFIG_A:-$HOME/.kaggle}; JAN=${KAGGLE_CONFIG_B:?}; VED=${KAGGLE_CONFIG_C:?}
pull $SORC sorcererbi prc-2026-final-train-f prc-2026-final-train-f2 prc-2026-final-train-e prc-2026-final-kumo-da prc-2026-final-kumo-db prc-2026-final-kumo-ra prc-2026-final-kumo-c prc-2026-valid-ag-fj prc-2026-valid-kumo-fj prc-2026-taxi-out-v26c prc-2026-taxi-out-v26f prc-2026-taxi-out-v24b prc-2026-kumo3-c prc-2026-kumo3-ra prc-2026-kumo3-rb prc-adsb-extract-2025 prc-adsb-extract-2026 prc-adsb-extract-2025b1 prc-adsb-extract-2025b2 prc-adsb-extract-2025b3 prc-adsb-extract-2025b4 prc-adsb-extract-2025b5 prc-adsb-extract-pilot
pull $JAN kaggle-account-b prc-2026-final-kumo-rb prc-2026-final-ag prc-2026-taxi-out-v26a prc-2026-taxi-out-v26b prc-2026-kumo3-a prc-2026-kumo3-b prc-2026-automl-ag-f prc-2026-automl-ag-h prc-adsb-extract-2025 prc-adsb-extract-2026 prc-adsb-refetch-2025 prc-adsb-extract-2026fj1 prc-adsb-extract-2026fj2 prc-adsb-extract-2026fj3 prc-adsb-extract-2026fj4 prc-adsb-extract-2026fj5 prc-adsb-extract-2026fj6 prc-adsb-extract-2026fj7
pull $VED kaggle-account-c prc-2026-taxi-out-v24a prc-2026-kumo2-a prc-2026-kumo2-b
