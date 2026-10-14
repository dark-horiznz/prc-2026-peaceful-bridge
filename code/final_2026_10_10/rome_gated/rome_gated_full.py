"""Rome copy head with same-airline same-stand arrival context, NM-gated (research_jump_2026_10_05/codex_rome, exported model
'fallback_nm_gated_sse' = the head behind v26-v28): full fit on every eligible 2025 LIRF departure, scores the ranking rows.
Same functions as export_rome_features.py (imported unchanged); the 2025 out-of-fold part is not needed for serving.
Run inside a work directory holding rome_candidate_raw_features.parquet / rome_arrival_context.parquet /
rome_extra_raw_features.parquet (build_rome_features.py, build_extra_features.py).
usage: python rome_gated_full.py <out.parquet>   (env PRC_MOVEMENTS, PRC_V10_WORK)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from evaluate_rome_features import prepare, add_te, handler_features, normal_train, fit_pair, sets, add_nm_gates
def enrich(x, months):
    parts = [add_te(x, months, 'Fl', 'f', True), add_te(x, months, 'Op', 'o', True)]
    # tail / registration encodings (ADS-B identity) are not inputs of the exported gated model: skipped
    parts.append(handler_features(x, months))
    return add_nm_gates(pd.concat([x] + parts, axis=1))
x, d, base = prepare(); months = list(range(1, 13))
dd = enrich(x, months); extra = list(dict.fromkeys(sets(dd)['fallback_nm_gated']))
basecols = base + [p + '_' + c for p in ['f', 'o'] for c in ['nmrate', 'cprate', 'n', 'delayed']]
cols = list(dict.fromkeys(basecols + extra))
tr = dd[dd.lbl].copy(); rank = dd[dd.split.eq('rank')].copy()
ntr = normal_train(tr, basecols, months, 'fullfit')
pl, ps, ma, mb = fit_pair(tr, rank, cols, ntr)
out = pd.DataFrame({'MVT_ID': rank.MVT_ID.to_numpy(), 'p_log_new': pl, 'p_head': ps})
assert out.p_head.between(0, 1).all() and out.MVT_ID.is_unique
out.to_parquet(sys.argv[1], index=False)
print('rank rows', len(out), 'features', len(cols), 'gated extra', len(extra), out.p_head.describe().round(3).to_dict())
