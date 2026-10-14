import pandas as pd, numpy as np, lightgbm as lgb, time, sys, json
from feats import build, S

CATS = ['c_apt', 'c_rwy', 'c_stand', 'c_stand_pref', 'c_stand_rwy', 'c_actype', 'c_wtc', 'c_op', 'c_apt_op', 'c_mkt',
        'c_ftype', 'c_ades', 'c_route', 'c_fpref', 'c_flight', 'c_rule']
META = ['MVT_ID', 'split', 'period', 'y', 'apt']


def load_X():
    X = build()
    for c in CATS:
        X[c] = X[c].astype('category')
    X['mo'] = X.period % 100
    X['fill'] = np.nan
    return X


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def report(df, pred, label=''):
    y = df.y.values; e2 = (y - pred) ** 2
    out = {'all': rmse(y, pred)}
    miss = df.aobt_missing.values == 1
    out['finite'] = float(np.sqrt(e2[~miss].mean())); out['missing'] = float(np.sqrt(e2[miss].mean()))
    out['sse_share_missing'] = float(e2[miss].sum() / e2.sum())
    for m in sorted(df.mo.unique()):
        k = df.mo.values == m; out[f'm{m}'] = float(np.sqrt(e2[k].mean()))
    return out


def fit_predict(Xtr, ytr, Xva, params, rounds, cats, wtr=None):
    ds = lgb.Dataset(Xtr, ytr, weight=wtr, categorical_feature=[c for c in cats if c in Xtr.columns], free_raw_data=False)
    m = lgb.train(params, ds, num_boost_round=rounds)
    return m, m.predict(Xva)


BASE_PARAMS = dict(objective='regression', learning_rate=0.06, num_leaves=255, min_data_in_leaf=100,
                   feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                   cat_smooth=50, min_data_per_group=100, max_cat_threshold=64, cat_l2=10,
                   verbose=-1, num_threads=10, max_bin=255)


def cv(X, feats, holdouts=(1, 7), params=None, rounds=800, clip=4000, subsample=None, seed=0, tag=''):
    params = dict(BASE_PARAMS, **(params or {}), seed=seed)
    tr_all = X[X.split == 'train']
    oof = []
    for h in holdouts:
        tr = tr_all[tr_all.mo != h]
        va = tr_all[tr_all.mo == h]
        if subsample:
            tr = tr.sample(frac=subsample, random_state=seed)
        t0 = time.time()
        ytr = tr.y.clip(0, clip).values
        m, p = fit_predict(tr[feats], ytr, va[feats], params, rounds, CATS)
        o = va[['MVT_ID', 'y', 'apt', 'mo', 'aobt_missing', 'g_AOBT', 'g_SCHED']].copy(); o['pred'] = p
        oof.append(o)
        print(f'  [{tag}] holdout {h}: rmse {rmse(va.y, p):.3f}  ({time.time()-t0:.0f}s)', flush=True)
    oof = pd.concat(oof)
    r = report(oof, oof.pred.values)
    print(f'[{tag}]', json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
    return oof, r, m
