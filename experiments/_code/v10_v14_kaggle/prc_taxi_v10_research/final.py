"""End-to-end candidate pipeline (v10 prototype): train on all 2025 departures, predict ranking.
Structure:
  1. fill classifier  P(BLOCK == SCHED)         (LightGBM binary, log-loss)
  2. normal regressor on non-fill rows          (LightGBM L2, target clipped at 7200)
  3. mixture: p*gs + (1-p)*normal               (= conditional mean under 2-outcome model)
  4. Rome no-AOBT special: gs if gs>14000 else 3-outcome mixture (fill / +1 day / normal)
  5. day-shifted proxy rows (|takeoff-AOBT3|>20000): explicit hedge
"""
import pandas as pd, numpy as np, lightgbm as lgb, re, json, time, sys, warnings
warnings.filterwarnings('ignore')
from exp import load_X, CATS, META, BASE_PARAMS, fit_predict
from load import load_all, S

MODE = sys.argv[1] if len(sys.argv) > 1 else 'final'
ROUNDS_FILL, ROUNDS_NORM = 600, 1500
t0 = time.time()
X = load_X()
allf = [c for c in X.columns if c not in META + ['mo', 'fill']]
X['is_fill'] = ((X.y - X.g_SCHED).abs() <= 10).astype(float)
tr = X[X.split == 'train']
te = X[X.split == 'rank']

# 1+2. global models
pc = dict(BASE_PARAMS, objective='binary', learning_rate=0.05, num_leaves=127, min_data_in_leaf=200)
mc, pf = fit_predict(tr[allf], tr.is_fill.values, te[allf], pc, ROUNDS_FILL, CATS)
print('fill clf done', time.time() - t0, flush=True)
nf = tr[tr.is_fill == 0]
mn, pn = fit_predict(nf[allf], nf.y.clip(0, 7200).values, te[allf], dict(BASE_PARAMS, learning_rate=0.05), ROUNDS_NORM, CATS)
print('normal done', time.time() - t0, flush=True)
fn = nf[nf.aobt_missing == 0]
mr, pr = fit_predict(fn[allf], (fn.y.clip(0, 7200) - fn.g_AOBT).clip(-3000, 3000).values, te[allf], dict(BASE_PARAMS, learning_rate=0.05), ROUNDS_NORM, CATS)
gate = (te.aobt_missing.values == 0) & (te.g_AOBT.values > 0) & (te.g_AOBT.values <= 3600)  # residual only for sane proxies
pn_resid = np.where(gate, te.g_AOBT.values + pr, pn)
pn = 0.5 * pn + 0.5 * pn_resid
print('residual done', time.time() - t0, flush=True)
out = te[['MVT_ID', 'apt', 'aobt_missing', 'g_AOBT', 'g_SCHED']].copy()
out['p_fill'] = pf; out['normal'] = pn
out['mix'] = pf * out.g_SCHED + (1 - pf) * pn
out['pred'] = out.mix
out['rule'] = 'mix'

# 4. Rome no-AOBT: schedule gap when delay > 14000 s (validated: beats V7-only rule in 12/12 months when combined with the mix)
lrow = (out.apt == 'LIRF') & (out.aobt_missing == 1) & (out.g_SCHED > 14000)
out.loc[lrow, 'pred'] = out.loc[lrow, 'g_SCHED']
out.loc[lrow, 'rule'] = 'rome_gs_rule'
print('rome rule rows', int(lrow.sum()), flush=True)

# 5. impossible timeline: NM says the flight had already landed before the airport's takeoff time
#    and the proxy is large -> the takeoff record is late; target tracks the proxy (20 train rows: SSE 8.0e9 -> 0.24e9 when trusting it)
from load import load_all
_d = load_all(); _d = _d[(_d.PHASE == 'DEP') & (_d.split == 'rank')][['MVT_ID', 'ARVT_3_f', 'MVT_TIME_UTC']]
_arv = (_d.ARVT_3_f - _d.MVT_TIME_UTC).dt.total_seconds()
_bad = set(_d.MVT_ID[(_arv < 0).values])
W = 0.75
k = out.MVT_ID.isin(_bad) & (out.g_AOBT > 3000)
out.loc[k, 'pred'] = W * out.loc[k, 'g_AOBT'] + (1 - W) * out.loc[k, 'mix']
out.loc[k, 'rule'] = 'impossible_timeline'
print('impossible-timeline rows', int(k.sum()), flush=True)

out['pred'] = out.pred.clip(lower=0)
out.to_parquet(f'{S}/work/rank_pred_components.parquet')
# submission in template order
sub = pd.read_parquet(f'{S}/data/submitting.parquet')
sub['MVT_ID_mvt'] = sub.MVT_ID_mvt
pm = out.set_index('MVT_ID').pred
sub['TAXITIME_SEC_mvt'] = sub.MVT_ID_mvt.astype('int64').map(pm).round().astype('int32')
assert sub.TAXITIME_SEC_mvt.notna().all() and len(sub) == 344841
sub.to_parquet(f'{S}/work/peaceful-bridge_v10_candidate.parquet', index=False)
print(sub.TAXITIME_SEC_mvt.describe())
print(out.rule.value_counts())
print('total', time.time() - t0)
