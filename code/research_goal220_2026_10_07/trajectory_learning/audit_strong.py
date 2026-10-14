"""Recompute frozen strong-trajectory scores and paired airport/day uncertainty.

This does not fit models, select a gate, tune alpha, or modify original results.
Source paths and eligibility exactly reproduce the frozen strong_screen recipe.
"""
import os
for task_env in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS']:
    os.environ[task_env] = '2'
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from cnn_screen import HERE, INDEX, load, sample
from strong_screen import COMPONENTS, HEADS
META = HERE.parents[1] / 'research_joint_2026_10_07/cache/meta.parquet'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def model_header(path):
    trees = 0
    max_feature = None
    with Path(path).open() as f:
        for line in f:
            if line.startswith('Tree='):
                trees += 1
            elif line.startswith('max_feature_idx='):
                max_feature = int(line.split('=', 1)[1])
    return {'trees': trees, 'features': max_feature + 1}


def uncertainty(frame, n_boot, seed):
    """Paired SSE bootstrap: preserve pairing and include untouched rows."""
    g = frame.groupby(['apt', 'day'], observed=True)[['n', 'reference_sse', 'sse']].sum()
    arrays = [z.to_numpy(dtype='float64') for _, z in g.groupby(level=0, sort=True)]
    rng = np.random.default_rng(seed)
    sampled = np.zeros((n_boot, 3))
    for a in arrays:
        sampled += a[rng.integers(0, len(a), size=(n_boot, len(a)))].sum(axis=1)
    def stats(t):
        n, ref, candidate = t.T
        gain = 100 * (ref - candidate) / ref
        rmse_gain = np.sqrt(ref / n) - np.sqrt(candidate / n)
        return {'gain_mse_pct_ci95': np.quantile(gain, [.025, .975]).tolist(),
                'rmse_gain_seconds_ci95': np.quantile(rmse_gain, [.025, .975]).tolist(),
                'positive_gain_fraction': float((gain > 0).mean())}
    result = {'airport_day_clusters': len(g), 'days': int(frame.day.nunique()),
              'airports': len(arrays), 'draws': n_boot,
              'airport_stratified_day': stats(sampled)}
    # Resampling airport as well as day makes concentration in a few airports
    # visible. Airports and their days carry their observed flight counts.
    hierarchical = np.zeros((n_boot, 3))
    airport_samples = rng.integers(0, len(arrays), size=(n_boot, len(arrays)))
    for k, a in enumerate(arrays):
        rows, _ = np.where(airport_samples == k)
        if len(rows):
            draws = a[rng.integers(0, len(a), size=(len(rows), len(a)))].sum(axis=1)
            np.add.at(hierarchical, rows, draws)
    result['hierarchical_airport_day'] = stats(hierarchical)
    calendar = frame.groupby('day')[['n', 'reference_sse', 'sse']].sum().to_numpy()
    draws = calendar[rng.integers(0, len(calendar), size=(n_boot, len(calendar)))].sum(axis=1)
    result['calendar_day'] = stats(draws)
    return result


def summarize(frame, n_boot, seed):
    n = len(frame)
    ref = float(frame.reference_sse.sum())
    sse = float(frame.sse.sum())
    out = {'n': n, 'reference_sse': ref, 'sse': sse,
           'reference_rmse': float(np.sqrt(ref / n)),
           'rmse': float(np.sqrt(sse / n)), 'gain_reference_pct': 100 * (1 - sse / ref),
           'rmse_gain_seconds': float(np.sqrt(ref / n) - np.sqrt(sse / n))}
    out['uncertainty'] = uncertainty(frame, n_boot, seed)
    return out


def audit_pair(pair, m, y, good, usable, h, metadata, n_boot, seed):
    key = '-'.join(map(str, pair))
    decision = json.loads((HERE / f'strong_inner_{key}.json').read_text())
    outer = m.month.isin(pair).to_numpy()
    day = pd.to_datetime(m.day).dt.day.to_numpy()
    tr = np.flatnonzero(good & ~outer & (day < 26))
    iv = np.flatnonzero(good & ~outer & (day >= 26))
    alltr = np.flatnonzero(good & ~outer)
    vr = np.flatnonzero(usable & outer)
    mm = metadata.reindex(m.MVT_ID)
    assert mm.notna().all().all() and np.array_equal(mm.y.to_numpy(), y)
    fills = mm.is_fill.eq(1).to_numpy()
    def fill_counts(mask):
        return {'rows': int(mask.sum()), 'is_fill_rows': int((mask & fills).sum()),
                'is_fill_pct': float(100 * (mask & fills).sum() / mask.sum())}
    fill_domains = {'usable': fill_counts(usable), 'good': fill_counts(good),
                    'inner_training': fill_counts(good & ~outer & (day < 26)),
                    'inner_validation': fill_counts(good & ~outer & (day >= 26)),
                    'outer_training': fill_counts(good & ~outer)}
    assert not np.intersect1d(tr, iv).size
    assert not np.intersect1d(alltr, vr).size
    assert decision['outer_pair'] == pair
    assert decision['inner_train_rows'] == len(tr)
    assert decision['inner_val_rows'] == len(iv)
    inner = {}
    fitted_models = {}
    for name in ['control', 'candidate']:
        p = np.load(HERE / f'strong_inner_prediction_{name}_{key}.npy')
        assert p.shape == (len(iv),) and np.isfinite(p).all()
        inner[name] = p
        fitted_models[name] = {}
        for stage in ['inner', 'outer']:
            header = model_header(HERE / f'strong_{stage}_model_{name}_{key}.txt')
            assert header['trees'] == decision['best_iterations'][name]
            assert header['features'] == (227 if name == 'control' else 260)
            fitted_models[name][stage] = header
    alpha_scores = []
    for alpha in json.loads((HERE / 'strong_protocol.json').read_text())['inner_alpha_grid']:
        pred = inner['control'] + alpha * (inner['candidate'] - inner['control'])
        alpha_scores.append({'alpha': alpha, 'mse': float(np.mean((y[iv] - pred) ** 2))})
    assert decision['alpha'] == min(alpha_scores, key=lambda d: d['mse'])['alpha']
    assert np.allclose([a['mse'] for a in alpha_scores],
                       [a['mse'] for a in decision['alpha_grid']], rtol=1e-12)
    import torch
    cnn_cfg = json.loads((HERE / 'protocol.json').read_text())['cnn']
    for suffix, inner_only in [(key, False), (key + '_inner', True)]:
        ck = torch.load(HERE / f'cnn_model_{suffix}.pt', map_location='cpu', weights_only=True)
        summary = json.loads((HERE / f'cnn_summary_{suffix}.json').read_text())
        # Original outer checkpoints predate the optional inner_only field;
        # the distinct inner checkpoints must carry an explicit True flag.
        assert ck['outer_pair'] == pair and ck.get('inner_only', False) == inner_only
        assert summary.get('inner_only', False) == inner_only
        assert ck['epoch'] == summary['inner_selected_epoch']
        assert ck['epoch'] == json.loads((HERE / f'cnn_inner_{key}.json').read_text())['best_epoch']
        train_mask = good & ~outer & ((day < 26) if inner_only else True)
        cnn_rows = sample(train_mask, h, cnn_cfg['maximum_train_rows'])
        assert summary['cnn_train_rows'] == len(cnn_rows)
        assert not np.intersect1d(cnn_rows, vr).size
        if inner_only:
            assert (day[cnn_rows] < 26).all()
        cnn_mask = np.zeros(len(m), dtype=bool)
        cnn_mask[cnn_rows] = True
        fill_domains['CNN_inner_training' if inner_only else 'CNN_outer_training'] = fill_counts(cnn_mask)
        assert np.load(HERE / f'embedding_{suffix}.npy', mmap_mode='r').shape == (len(m), 33)
        del ck
    d = pd.read_parquet(HERE / f'strong_covered_predictions_{key}.parquet')
    assert d.MVT_ID.is_unique and d.MVT_ID.tolist() == m.MVT_ID.iloc[vr].tolist()
    assert np.isfinite(d[['control', 'candidate']].to_numpy()).all()
    for name in ['control', 'candidate']:
        p = np.load(HERE / f'strong_outer_prediction_{name}_{key}.npy')
        assert p.shape == (len(vr),) and np.array_equal(p, d[name].to_numpy())
    saved = pd.read_parquet(HERE / f'strong_component_predictions_{key}.parquet')
    saved_scores = pd.read_csv(HERE / f'strong_scores_{key}.csv')
    index = pd.read_parquet(INDEX, columns=['MVT_ID', 't', 's']).set_index('MVT_ID')
    assert index.index.is_unique and m.MVT_ID.is_unique
    mi = index.reindex(m.MVT_ID)
    assert mi.notna().all().all()
    assert np.max(abs(mi.t.to_numpy() - m.mvt_ts.to_numpy())) < 1e-5
    context = json.loads((HERE / 'context_meta.json').read_text())
    assert context['all_current_features_retained'] and not context['departure_target_columns_read']
    assert len(context['columns']) == 227
    results = {'split_audit': {'outer_pair': pair, 'inner_train_rows': len(tr),
                             'inner_validation_rows': len(iv), 'outer_training_rows': len(alltr),
                             'outer_covered_rows': len(vr), 'no_train_validation_id_overlap': True,
                             'inner_alpha_recomputed': decision['alpha'],
                             'outer_training_months': sorted(m.month.iloc[alltr].unique().tolist()),
                             'CNN_checkpoint_pair_and_inner_flags_match': True,
                             'model_tree_and_feature_counts': fitted_models,
                             'fit_saved_teacher_used': False}, 'components': {}}
    results['is_fill_domains'] = fill_domains
    original_summary = HERE / 'strong_unfloored_v1' / f'strong_summary_{key}.json'
    fit_summary = json.loads((original_summary if original_summary.exists()
                              else HERE / f'strong_summary_{key}.json').read_text())
    peak = max(x['cpu_peak_GB'] for x in fit_summary['components'].values())
    assert peak < 8
    results['fit_resources'] = {'LightGBM_threads': 2, 'fit_cpu_peak_GB': peak,
                                'GPU_used_for_strong_refits': False,
                                'peak_source': str(original_summary if original_summary.exists()
                                                   else HERE / f'strong_summary_{key}.json')}
    outputs = []
    airport_rows = []
    for tag in ['E', 'F']:
        full = pd.read_parquet(COMPONENTS[tag])
        frame = full[full.mo.isin(pair)].copy().reset_index(drop=True)
        assert frame.MVT_ID.is_unique
        heads = pd.read_parquet(HEADS[tag], columns=['MVT_ID', 'p', 'n', 'override'])
        assert heads.MVT_ID.is_unique
        heads = heads.set_index('MVT_ID').reindex(frame.MVT_ID)
        assert heads.notna().all().all()
        assert np.isfinite(heads[['p', 'n']].to_numpy()).all()
        ix = pd.Index(frame.MVT_ID).get_indexer(d.MVT_ID)
        assert (ix >= 0).all() and len(np.unique(ix)) == len(ix)
        baseline = frame.final.to_numpy(dtype='float64')
        truth = frame.y.to_numpy(dtype='float64')
        assert np.array_equal(truth[ix], y[vr])
        fm = metadata.reindex(frame.MVT_ID)
        assert fm.notna().all().all() and np.array_equal(fm.y.to_numpy(), truth)
        frame_fill = fm.is_fill.eq(1).to_numpy()
        assert np.isfinite(baseline).all() and np.isfinite(truth).all()
        assert (baseline >= 0).all()
        eligible = ((heads.p.to_numpy()[ix] <= .05) & (heads.n.to_numpy()[ix] <= 3000)
                    & (baseline[ix] <= 3000) & ~heads.override.astype(bool).to_numpy()[ix])
        expected = baseline.copy()
        delta = np.where(eligible, .2 * decision['alpha'] * (1 - heads.p.to_numpy()[ix])
                         * np.clip(d.candidate.to_numpy() - heads.n.to_numpy()[ix], -900, 900), 0)
        expected[ix] += delta
        floor_clipped_rows = int((expected < 0).sum())
        expected = np.maximum(expected, 0)
        candidate = np.load(HERE / f'strong_patched_{tag}_{key}.npy')
        assert candidate.shape == baseline.shape and np.isfinite(candidate).all()
        assert (candidate >= 0).all()
        assert np.array_equal(candidate, expected)
        changed_gate = np.zeros(len(frame), dtype=bool)
        changed_gate[ix] = eligible
        assert np.array_equal(candidate[~changed_gate], baseline[~changed_gate])
        export = saved[saved.component == tag].reset_index(drop=True)
        assert export.MVT_ID.tolist() == frame.MVT_ID.tolist()
        for a, b in [('y', truth), ('candidate_component', candidate), ('baseline_component', baseline)]:
            assert np.array_equal(export[a].to_numpy(), b)
        idx = index.reindex(frame.MVT_ID)
        assert idx.notna().all().all()
        clock = idx.t.to_numpy() - truth - idx.s.to_numpy()
        cp = ((frame.apt == 'LIRF').to_numpy()
              & (np.minimum.reduce([abs(clock), abs(clock - 3600), abs(clock + 3600)]) <= 6))
        ordinary = (truth <= 7200) & ~cp
        days = pd.to_datetime(idx.t.to_numpy(), unit='s', utc=True).strftime('%Y-%m-%d')
        z = frame[['MVT_ID', 'apt', 'mo']].copy()
        z['day'] = days
        z['component'] = tag
        z['fold'] = key
        z['n'] = 1
        z['ordinary_noncopy'] = ordinary
        z['is_fill'] = frame_fill
        z['eligible'] = changed_gate
        z['reference_sse'] = (truth - baseline) ** 2
        z['sse'] = (truth - candidate) ** 2
        z['saved_normal'] = heads.n.to_numpy()
        record = {'rows': len(frame), 'eligible_rows': int(changed_gate.sum()),
                  'changed_rows': int((candidate != baseline).sum()),
                  'unchanged_outside_gate': True, 'finite': True, 'id_unique_and_order_exact': True,
                  'reproduces_frozen_prediction_exactly': True,
                  'nonnegative_production_floor_verified': True,
                  'floor_clipped_rows': floor_clipped_rows,
                  'eligible_error_share_pct': float(100 * z.reference_sse[changed_gate].sum()
                                                    / z.reference_sse.sum()),
                  'component_delta_max_abs': float(np.max(abs(candidate - baseline))),
                  'is_fill_rows': int(frame_fill.sum()),
                  'eligible_is_fill_rows': int((changed_gate & frame_fill).sum()),
                  'eligible_ordinary_is_fill_rows': int((changed_gate & ordinary & frame_fill).sum()),
                  'ordinary_is_fill_rows': int((ordinary & frame_fill).sum()),
                  'all': summarize(z, n_boot, seed),
                  'ordinary_noncopy': summarize(z[ordinary], n_boot, seed),
                  'ordinary_noncopy_nonfill_diagnostic': summarize(z[ordinary & ~frame_fill], n_boot, seed)}
        for airport in ['ALL'] + sorted(z.apt.unique()):
            za = z if airport == 'ALL' else z[z.apt == airport]
            for population, zz in [('all', za), ('ordinary_noncopy', za[za.ordinary_noncopy])]:
                row = saved_scores[(saved_scores.component == tag)
                                   & (saved_scores.airport == airport)
                                   & (saved_scores.population == population)]
                assert len(row) == 1 and int(row.iloc[0]['n']) == len(zz)
                assert np.isclose(row.iloc[0].sse, zz.sse.sum(), rtol=1e-12)
                assert np.isclose(row.iloc[0].reference_sse, zz.reference_sse.sum(), rtol=1e-12)
        record['saved_score_csv_recomputed'] = True
        direct = {}
        for pop, mask in [('covered_ordinary', ordinary[ix]),
                          ('eligible_ordinary', ordinary[ix] & eligible),
                          ('eligible_ordinary_nonfill_diagnostic', ordinary[ix] & eligible & ~frame_fill[ix])]:
            yy = truth[ix][mask]
            metrics = {}
            for name, pred in [('control', d.control.to_numpy()), ('candidate', d.candidate.to_numpy()),
                               ('saved_normal', heads.n.to_numpy()[ix])]:
                sse = float(np.sum((yy - pred[mask]) ** 2))
                metrics[name] = {'sse': sse, 'rmse': float(np.sqrt(sse / len(yy)))}
            metrics['n'] = len(yy)
            for comparator in ['control', 'saved_normal']:
                metrics[f'candidate_gain_vs_{comparator}_pct'] = (
                    100 * (1 - metrics['candidate']['sse'] / metrics[comparator]['sse']))
            if pop == 'eligible_ordinary':
                uz = z.iloc[ix[mask]][['apt', 'day', 'n']].copy()
                uz['reference_sse'] = (yy - heads.n.to_numpy()[ix][mask]) ** 2
                uz['sse'] = (yy - d.candidate.to_numpy()[mask]) ** 2
                metrics['candidate_vs_saved_normal_delta_mse'] = (
                    metrics['candidate']['sse'] - metrics['saved_normal']['sse']) / len(yy)
                metrics['candidate_vs_saved_normal_paired_uncertainty'] = uncertainty(uz, n_boot, seed)
            direct[pop] = metrics
        record['direct'] = direct
        results['components'][tag] = record
        for airport in sorted(z.apt.unique()):
            zz = z[z.apt == airport]
            for population, pz in [('all', zz), ('ordinary_noncopy', zz[zz.ordinary_noncopy])]:
                s = summarize(pz, n_boot, seed)
                airport_rows.append({'component': tag, 'fold': key, 'airport': airport,
                                     'population': population,
                                     **{k: v for k, v in s.items() if k != 'uncertainty'},
                                     'gain_ci95_low': s['uncertainty']['airport_stratified_day']['gain_mse_pct_ci95'][0],
                                     'gain_ci95_high': s['uncertainty']['airport_stratified_day']['gain_mse_pct_ci95'][1]})
        outputs.append(z)
    return results, outputs, airport_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', default='1,7;4,10')
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=8102026)
    parser.add_argument('--output-prefix', default='strong_audit')
    parser.add_argument('--no-decision', action='store_true',
                        help='Write an audit without releasing the confirmation guard.')
    args = parser.parse_args()
    pairs = [[int(x) for x in pair.split(',')] for pair in args.pairs.split(';')]
    protocol, m, v, loc, y, good, usable, h = load()
    metadata = pd.read_parquet(META, columns=['MVT_ID', 'is_fill', 'y']).set_index('MVT_ID')
    assert metadata.index.is_unique
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'Frozen saved post-AGS E/F components; no root production blend or public submission.',
              'uncertainty_note': 'Paired observed-row resampling; CIs do not cover model refitting, historical tuning, or public-year shift.',
              'ordinary_domain': 'y<=7200 and exclude Rome scheduled-clock copy within6seconds at0/+-3600. Does not exclude all is_fill=1 rows; eligible confidence gate has no label-based exclusions.',
              'is_fill_metadata_source': str(META),
              'bootstrap_seed': args.seed, 'pairs': {}, 'pooled': {},
              'source_hashes': {'strong_protocol.json': sha256(HERE / 'strong_protocol.json'),
                                'strong_screen.py': sha256(HERE / 'strong_screen.py'),
                                'cnn_screen.py': sha256(HERE / 'cnn_screen.py'),
                                'audit_strong.py': sha256(HERE / 'audit_strong.py')}}
    report['validation_source_hashes'] = {
        str(path): sha256(path) for path in [*COMPONENTS.values(), *HEADS.values()]}
    all_frames = []
    airport_rows = []
    for pair in pairs:
        key = '-'.join(map(str, pair))
        record, frames, rows = audit_pair(pair, m, y, good, usable, h, metadata, args.draws, args.seed)
        report['pairs'][key] = record
        all_frames += frames
        airport_rows += rows
        for filename in [f'strong_inner_{key}.json', f'strong_scores_{key}.csv',
                         f'strong_summary_{key}.json', f'strong_component_predictions_{key}.parquet']:
            report['source_hashes'][filename] = sha256(HERE / filename)
    for tag in ['E', 'F']:
        z = pd.concat([f for f in all_frames if f.component.iloc[0] == tag], ignore_index=True)
        assert z.MVT_ID.is_unique
        report['pooled'][tag] = {'all': summarize(z, args.draws, args.seed),
                                 'ordinary_noncopy': summarize(z[z.ordinary_noncopy], args.draws, args.seed),
                                 'ordinary_noncopy_nonfill_diagnostic': summarize(z[z.ordinary_noncopy & ~z.is_fill], args.draws, args.seed)}
    advance = all(
        component['all']['gain_reference_pct'] > 0
        and component['ordinary_noncopy']['gain_reference_pct'] > 0
        and component['direct']['eligible_ordinary']['candidate_gain_vs_control_pct'] > 0
        and component['direct']['eligible_ordinary']['candidate_gain_vs_saved_normal_pct'] > 0
        for pair in report['pairs'].values() for component in pair['components'].values())
    report['frozen_advance_rule_passes'] = advance and len(pairs) == 2
    report['six_fold_expansion_ready_under_frozen_rule'] = report['frozen_advance_rule_passes']
    report['public_candidate_ready'] = False
    (HERE / (args.output_prefix + '.json')).write_text(json.dumps(report, indent=2))
    pd.DataFrame(airport_rows).to_csv(HERE / (args.output_prefix + '_airports.csv'), index=False)
    if not args.no_decision and len(pairs) == 2 and {tuple(p) for p in pairs} == {(1, 7), (4, 10)}:
        conditions = {}
        for key, pair in report['pairs'].items():
            conditions[key] = {}
            for tag, component in pair['components'].items():
                direct = component['direct']['eligible_ordinary']
                conditions[key][tag] = {
                    'saved_component_all_row_MSE_gain_pct': component['all']['gain_reference_pct'],
                    'saved_component_all_row_MSE_improves': component['all']['gain_reference_pct'] > 0,
                    'saved_component_ordinary_noncopy_MSE_gain_pct': component['ordinary_noncopy']['gain_reference_pct'],
                    'saved_component_ordinary_noncopy_MSE_improves': component['ordinary_noncopy']['gain_reference_pct'] > 0,
                    'eligible_ordinary_candidate_vs_fresh_strong_control_gain_pct': direct['candidate_gain_vs_control_pct'],
                    'eligible_ordinary_candidate_beats_fresh_strong_control': direct['candidate_gain_vs_control_pct'] > 0,
                    'eligible_ordinary_candidate_vs_saved_normal_gain_pct': direct['candidate_gain_vs_saved_normal_pct'],
                    'eligible_ordinary_candidate_beats_saved_normal': direct['candidate_gain_vs_saved_normal_pct'] > 0}
        original_protocol = json.loads((HERE / 'protocol.json').read_text())
        decision = {'created_utc': report['created_utc'],
                    'declared_advance_rule': json.loads((HERE / 'strong_protocol.json').read_text())['advance'],
                    'both_declared_outer_pairs_audited': True, 'conditions': conditions,
                    'all_declared_advance_conditions_pass': report['frozen_advance_rule_passes'],
                    'six_fold_confirmation_allowed': report['frozen_advance_rule_passes'],
                    'confirmation_pairs': original_protocol['confirmation_pairs'],
                    'unchanged_confirmation_recipe': 'Current strong params, inner alpha rule, confidence gate, clipping and production validity floor; no tuning from outer results.',
                    'uncertainty_report': args.output_prefix + '.json',
                    'uncertainty_is_separate_from_declared_advancement_gate': True,
                    'audit_sha256': sha256(HERE / (args.output_prefix + '.json')),
                    'strong_protocol_sha256': sha256(HERE / 'strong_protocol.json'),
                    'production_integration_required_before_submission': True,
                    'public_candidate_ready': False}
        (HERE / 'strong_decision.json').write_text(json.dumps(decision, indent=2))
    print(json.dumps({'pairs': {key: {tag: {pop: rec[pop]['gain_reference_pct']
                                          for pop in ['all', 'ordinary_noncopy']}
                                     for tag, rec in result['components'].items()}
                               for key, result in report['pairs'].items()},
                      'advance': report['frozen_advance_rule_passes']}, indent=2))


if __name__ == '__main__':
    main()
