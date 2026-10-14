"""Self-contained notebook code: missing-AOBT timestamp mixture."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, CatBoostClassifier, Pool

EXPERT_TREES = 500
GATE_TREES = 400
EXPERT_NAMES = ['ordinary', 'schedule', 'ordinary_plus_day']


def expert_candidates(X, ordinary):
    ordinary = np.clip(np.asarray(ordinary, dtype='float64'), 60, 7200)
    schedule = np.asarray(X['mvt_minus_SCHED_TIME_UTC_mvt'], dtype='float64')
    schedule = np.where(np.isfinite(schedule) & (schedule >= 60), schedule, ordinary)
    return np.column_stack([ordinary, schedule, ordinary + 86400])


def expert_params(iterations, seed):
    return dict(iterations=iterations, depth=6, learning_rate=0.04,
                l2_leaf_reg=15, random_seed=seed, verbose=False,
                allow_writing_files=False, thread_count=4,
                task_type='CPU')


def ordinary_fit_predict(X, y, X_query, cats, seed):
    eligible = np.isfinite(y) & (y >= 0) & (y <= 7200)
    if eligible.sum() < 30:
        raise ValueError('Insufficient ordinary missing-AOBT training rows')
    model = CatBoostRegressor(loss_function='RMSE', **expert_params(EXPERT_TREES, seed))
    model.fit(Pool(X.loc[eligible], y[eligible], cat_features=cats))
    return np.clip(model.predict(X_query), 60, 7200)


def timestamp_predict(X, y, months, X_query, seed=2026):
    """Caller supplies training-only missing-AOBT rows. Never reads query labels.

    Inner month-group cross-fitting prevents in-sample ordinary predictions from
    making the ordinary explanation artificially attractive to the classifier.
    CPU training keeps the small, rare-class model reproducible on Colab GPUs.
    """
    X = X.reset_index(drop=True)
    X_query = X_query.reset_index(drop=True)
    y = np.asarray(y, dtype='float64')
    months = np.asarray(months)
    cats = X.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    inner = (months - 1) % 3
    ordinary_oof = np.full(len(X), np.nan)
    for group in np.unique(inner):
        fit, valid = inner != group, inner == group
        ordinary_oof[valid] = ordinary_fit_predict(
            X.loc[fit], y[fit], X.loc[valid], cats, seed + int(group))
    if not np.isfinite(ordinary_oof).all():
        raise ValueError('Incomplete inner cross-fit predictions')
    train_candidates = expert_candidates(X, ordinary_oof)
    query_ordinary = ordinary_fit_predict(X, y, X_query, cats, seed + 10)
    query_candidates = expert_candidates(X_query, query_ordinary)
    # Labels are derived exclusively from training targets. No class balancing:
    # artificially inflating the rare day-offset probability is costly under RMSE.
    labels = np.argmin((y[:, None] - train_candidates) ** 2, axis=1)
    gate_X, query_X = X.copy(), X_query.copy()
    for j, name in enumerate(EXPERT_NAMES):
        gate_X['candidate_' + name] = train_candidates[:, j]
        query_X['candidate_' + name] = query_candidates[:, j]
    classes = np.unique(labels)
    probabilities = np.zeros_like(query_candidates)
    if len(classes) == 1:
        probabilities[:, classes[0]] = 1.0
    else:
        gate = CatBoostClassifier(loss_function='MultiClass',
                                  **expert_params(GATE_TREES, seed + 20))
        gate.fit(Pool(gate_X, labels, cat_features=cats))
        probabilities[:, np.asarray(gate.classes_, dtype=int)] = gate.predict_proba(query_X)
    prediction = np.sum(probabilities * query_candidates, axis=1)
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite timestamp prediction')
    return prediction, probabilities


def timestamp_acceptance(report):
    """Fixed gate, no searching blends on the evaluation folds."""
    if set(report['month']) != {1, 4, 7, 10}:
        return False
    # Require >= 0.5 seconds improvement on every complete fold, including tails.
    return bool(((report['baseline_rmse'] - report['candidate_rmse']) >= 0.5).all())
