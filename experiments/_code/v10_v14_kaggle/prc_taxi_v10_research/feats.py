"""Feature builder for departures over the combined train+ranking table.
All neighbourhood features only use columns that exist for ranking rows
(no departure BLOCK_TIME / TAXITIME). Arrival BLOCK_TIME is allowed (given in ranking)."""
import pandas as pd, numpy as np, os, time
from load import load_all, S

TZ = {"EDDF": "Europe/Berlin", "EDDM": "Europe/Berlin", "EGLL": "Europe/London", "EHAM": "Europe/Amsterdam",
      "LEBL": "Europe/Madrid", "LEMD": "Europe/Madrid", "LFPG": "Europe/Paris", "LIRF": "Europe/Rome",
      "LSZH": "Europe/Zurich", "LTFM": "Europe/Istanbul"}
NS = 10**6  # datetime64[us] -> int64 microseconds


def sx(s):
    return s.astype('string').fillna('NA').astype(str)


def ns(s):
    return s.astype('int64').to_numpy() if s.notna().all() else s.astype('int64').where(s.notna(), np.iinfo('int64').min).to_numpy()


def cnt_window(ev, q, lo, hi):
    """count events e with q+lo <= e < q+hi  (lo,hi in seconds). ev sorted."""
    return (np.searchsorted(ev, q + hi * NS, 'left') - np.searchsorted(ev, q + lo * NS, 'left')).astype('float32')


def build():
    p = f"{S}/work/feats.parquet"
    if os.path.exists(p):
        return pd.read_parquet(p)
    t0 = time.time()
    df = load_all()
    df['apt'] = np.where(df.PHASE == 'DEP', df.ADEP.astype(str), df.ADES.astype(str))
    df['period'] = df.MVT_TIME_UTC.dt.year * 100 + df.MVT_TIME_UTC.dt.month
    # ranking file = Jan+Jul 2026; training files monthly. Treat each (year,month) as its own block
    dep = df[df.PHASE == 'DEP'].copy().reset_index(drop=True)
    arr = df[df.PHASE == 'ARR'].copy().reset_index(drop=True)
    n = len(dep)
    T = dep.MVT_TIME_UTC
    X = pd.DataFrame(index=dep.index)
    X['MVT_ID'] = dep.MVT_ID.values
    X['split'] = dep.split.astype(str).values
    X['period'] = dep.period.values
    X['y'] = dep.TAXITIME_SEC.values
    X['apt'] = dep.apt.values
    # ---- timestamps relative to takeoff
    for c in ['SCHED_TIME_UTC', 'LOBT_f', 'IOBT_f', 'EOBT_1_f', 'AOBT_3_f', 'ARVT_1_f', 'ARVT_3_f']:
        X['g_' + c.split('_')[0]] = (T - dep[c]).dt.total_seconds().astype('float32')
    X['a_minus_s'] = (dep.AOBT_3_f - dep.SCHED_TIME_UTC).dt.total_seconds().astype('float32')
    X['a_minus_l'] = (dep.AOBT_3_f - dep.LOBT_f).dt.total_seconds().astype('float32')
    X['a_minus_e'] = (dep.AOBT_3_f - dep.EOBT_1_f).dt.total_seconds().astype('float32')
    X['l_minus_s'] = (dep.LOBT_f - dep.SCHED_TIME_UTC).dt.total_seconds().astype('float32')
    X['e_minus_i'] = (dep.EOBT_1_f - dep.IOBT_f).dt.total_seconds().astype('float32')
    X['arv3_minus_arv1'] = (dep.ARVT_3_f - dep.ARVT_1_f).dt.total_seconds().astype('float32')
    X['flt_dur3'] = (dep.ARVT_3_f - dep.AOBT_3_f).dt.total_seconds().astype('float32')
    X['flt_dur1'] = (dep.ARVT_1_f - dep.EOBT_1_f).dt.total_seconds().astype('float32')
    X['arv3_minus_T'] = (dep.ARVT_3_f - T).dt.total_seconds().astype('float32')
    X['aobt_sec_nonzero'] = (dep.AOBT_3_f.dt.second != 0).astype('float32').where(dep.AOBT_3_f.notna())
    X['aobt_missing'] = dep.AOBT_3_f.isna().astype('int8')
    X['T_sec'] = T.dt.second.astype('float32')
    # ---- calendar
    X['hour_utc'] = T.dt.hour.astype('float32')
    X['mod_utc'] = (T.dt.hour * 60 + T.dt.minute).astype('float32')
    X['dow'] = T.dt.dayofweek.astype('float32')
    X['doy'] = T.dt.dayofyear.astype('float32')
    X['month'] = T.dt.month.astype('float32')
    lh = np.full(n, np.nan, 'float32')
    for a, tz in TZ.items():
        idx = np.flatnonzero(dep.apt.values == a)
        lh[idx] = T.iloc[idx].dt.tz_localize('UTC').dt.tz_convert(tz).dt.hour.values + \
            T.iloc[idx].dt.minute.values / 60
    X['local_hour'] = lh
    # ---- categoricals (as strings; encoded later)
    X['c_apt'] = dep.apt.values
    X['c_rwy'] = (dep.apt + '|' + sx(dep.RUNWAY)).values
    X['c_stand'] = (dep.apt + '|' + sx(dep.STAND)).values
    X['c_stand_pref'] = (dep.apt + '|' + sx(dep.STAND).str.extract(r'^([A-Z]*\d?)', expand=False).fillna('NA')).values
    X['c_stand_rwy'] = (X.c_stand + '|' + sx(dep.RUNWAY)).values
    X['c_actype'] = sx(dep.AIRCRAFT_TYPE).values
    X['c_wtc'] = sx(dep.WK_TBL_CAT_f).values
    X['c_op'] = sx(dep.AIRCRAFT_OPERATOR_f).str[:12].values
    X['c_apt_op'] = (dep.apt + '|' + X.c_op).values
    X['c_mkt'] = sx(dep.MARKET_SEGMENT_f).values
    X['c_ftype'] = sx(dep.FLIGHT_TYPE_f).values
    X['c_ades'] = sx(dep.ADES).values
    X['c_route'] = (dep.apt + '|' + sx(dep.ADES)).values
    X['c_fpref'] = sx(dep.FLIGHT).str.extract(r'^([A-Z]+)', expand=False).fillna('NA').values
    X['c_flight'] = (dep.apt + '|' + sx(dep.FLIGHT)).values
    X['c_rule'] = sx(dep.FLIGHT_RULE).values
    X['fn_num'] = pd.to_numeric(sx(dep.FLIGHT).str.extract(r'(\d+)', expand=False), errors='coerce').astype('float32').values
    X['cs_eq_flight'] = (sx(dep.CALLSIGN_f) == sx(dep.FLIGHT)).astype('float32').values
    X['ades_changed'] = (sx(dep.ADES_f) != sx(dep.ADES_FILED_f)).astype('float32').values
    X['actype_mismatch'] = (sx(dep.AIRCRAFT_TYPE) != sx(dep.AIRCRAFT_TYPE_f)).astype('float32').values
    X['flight_id_missing'] = dep.FLIGHT_ID.isna().astype('float32').values

    # ---- neighbourhood features, per airport and per period block
    newcols = {}
    def put(name, idx, vals):
        if name not in newcols:
            newcols[name] = np.full(n, np.nan, 'float32')
        newcols[name][idx] = vals

    Tn = dep.MVT_TIME_UTC.astype('int64').to_numpy()
    An = dep.AOBT_3_f.astype('int64').to_numpy(); Aok = dep.AOBT_3_f.notna().to_numpy()
    Sn = dep.SCHED_TIME_UTC.astype('int64').to_numpy()
    rwy_d = sx(dep.RUNWAY).to_numpy(); st_d = sx(dep.STAND).to_numpy()
    arr_T = arr.MVT_TIME_UTC.astype('int64').to_numpy()
    arr_B = arr.BLOCK_TIME_UTC.astype('int64').to_numpy(); arr_Bok = arr.BLOCK_TIME_UTC.notna().to_numpy()
    arr_st = sx(arr.STAND).to_numpy(); arr_rwy = sx(arr.RUNWAY).to_numpy()
    arr_tin = arr.TAXITIME_SEC.to_numpy('float64')
    arr_fill = ((arr.BLOCK_TIME_UTC - arr.SCHED_TIME_UTC).dt.total_seconds().abs() <= 6).to_numpy()
    for (a, per), idx in dep.groupby(['apt', 'period']).indices.items():
        aidx = np.flatnonzero((arr.apt.values == a) & (arr.period.values == per))
        q = Tn[idx]
        # departures (takeoffs) at airport
        dT = np.sort(Tn[idx])
        for lo, hi, nm in [(-300, 0, 'dep_p5'), (-900, 0, 'dep_p15'), (-1800, 0, 'dep_p30'), (-3600, 0, 'dep_p60'),
                           (0, 900, 'dep_n15'), (0, 1800, 'dep_n30')]:
            put(nm, idx, cnt_window(dT, q, lo, hi))
        # arrivals landings
        aT = np.sort(arr_T[aidx])
        for lo, hi, nm in [(-900, 0, 'arr_p15'), (-1800, 0, 'arr_p30'), (-3600, 0, 'arr_p60'), (0, 900, 'arr_n15'), (0, 1800, 'arr_n30')]:
            put(nm, idx, cnt_window(aT, q, lo, hi))
        # pushbacks (AOBT_3) around takeoff & around own AOBT
        pa = np.sort(An[idx][Aok[idx]])
        for lo, hi, nm in [(-1800, 0, 'push_p30_T'), (-900, 0, 'push_p15_T'), (0, 900, 'push_n15_T')]:
            put(nm, idx, cnt_window(pa, q, lo, hi))
        ok = Aok[idx]
        if ok.any():
            qa = An[idx][ok]
            put('push_p15_A', idx[ok], cnt_window(pa, qa, -900, 0))
            put('dep_during_proxy', idx[ok], np.searchsorted(dT, q[ok], 'left') - np.searchsorted(dT, qa, 'left'))
            put('arr_during_proxy', idx[ok], np.searchsorted(aT, q[ok], 'left') - np.searchsorted(aT, qa, 'left'))
            # surface occupancy at own AOBT and T: #deps with A<=t<T
            ends = np.sort(Tn[idx][ok])
            put('occ_at_T', idx, np.searchsorted(pa, q, 'right') - np.searchsorted(ends, q, 'right'))
            put('occ_at_A', idx[ok], np.searchsorted(pa, qa, 'right') - np.searchsorted(ends, qa, 'right'))
        # schedule anchored: takeoffs between SCHED and T
        qs = Sn[idx]
        put('dep_since_sched', idx, np.searchsorted(dT, q, 'left') - np.searchsorted(dT, qs, 'left'))
        # arrival taxi-in congestion: arrivals landed in window, mean taxi-in, arrivals taxiing at T
        okB = arr_Bok[aidx]
        aL = arr_T[aidx][okB]; aB = arr_B[aidx][okB]; tin = arr_tin[aidx][okB]; afill = arr_fill[aidx][okB]
        o = np.argsort(aL); aL, aB, tin, afill = aL[o], aB[o], tin[o], afill[o]
        cs = np.r_[0, np.cumsum(np.clip(tin, 0, 3600))]
        cf = np.r_[0, np.cumsum(afill)]
        for lo, hi, nm in [(-1800, 0, 'tin_p30'), (-3600, 0, 'tin_p60'), (-900, 900, 'tin_c15'), (-7200, -1800, 'tin_p120_30')]:
            i0 = np.searchsorted(aL, q + lo * NS, 'left'); i1 = np.searchsorted(aL, q + hi * NS, 'left')
            c = (i1 - i0).astype('float32')
            put(nm + '_mean', idx, np.where(c > 0, (cs[i1] - cs[i0]) / np.maximum(c, 1), np.nan))
            if nm == 'tin_p60':
                put('arrfill_p60', idx, np.where(c > 0, (cf[i1] - cf[i0]) / np.maximum(c, 1), np.nan))
        # arrivals taxiing (landed, not yet in-block) at T
        sB = np.sort(aB)
        put('arr_taxiing_at_T', idx, np.searchsorted(aL, q, 'right') - np.searchsorted(sB, q, 'right'))
        # ---- runway level
        rw_all = rwy_d[idx]
        for rw in np.unique(rw_all):
            ridx = idx[rw_all == rw]
            rq = Tn[ridx]
            rT = np.sort(rq)
            put('rdep_p10', ridx, cnt_window(rT, rq, -600, 0))
            put('rdep_p30', ridx, cnt_window(rT, rq, -1800, 0))
            put('rdep_n10', ridx, cnt_window(rT, rq, 0, 600))
            pos = np.searchsorted(rT, rq, 'left')
            prev = np.where(pos > 0, rT[np.maximum(pos - 1, 0)], np.iinfo('int64').min)
            put('rgap_prev', ridx, np.where(pos > 0, (rq - prev) / NS, np.nan))
            nxt_pos = np.searchsorted(rT, rq, 'right')
            put('rgap_next', ridx, np.where(nxt_pos < len(rT), (rT[np.minimum(nxt_pos, len(rT) - 1)] - rq) / NS, np.nan))
            rarr = np.sort(arr_T[aidx][arr_rwy[aidx] == rw])
            put('rarr_p10', ridx, cnt_window(rarr, rq, -600, 0))
            rok = Aok[ridx]
            if rok.any():
                put('rdep_during_proxy', ridx[rok], np.searchsorted(rT, rq[rok], 'left') - np.searchsorted(rT, An[ridx][rok], 'left'))
            put('rdep_since_sched', ridx, np.searchsorted(rT, rq, 'left') - np.searchsorted(rT, Sn[ridx], 'left'))
        # ---- stand level: arrivals in-block at same stand before T
        st_all = st_d[idx]
        ast = arr_st[aidx][okB]
        # sort arrivals by in-block
        o2 = np.argsort(aB); aB2 = aB[o2]; ast2 = ast[o2]; tin2 = tin[o2]
        for s in np.unique(st_all):
            sidx = idx[st_all == s]
            sq = Tn[sidx]
            ev = aB2[ast2 == s]
            if len(ev) == 0:
                ev = np.array([np.iinfo('int64').max // 2], dtype='int64')  # far-future sentinel
            pos = np.searchsorted(ev, sq, 'left')  # arrivals with inb < T are ev[:pos]
            g1 = np.where(pos >= 1, (sq - ev[np.maximum(pos - 1, 0)]) / NS, np.nan)
            g2 = np.where(pos >= 2, (sq - ev[np.maximum(pos - 2, 0)]) / NS, np.nan)
            put('st_arr_gap1', sidx, g1)
            put('st_arr_gap2', sidx, g2)
            nv = ev[np.minimum(pos, len(ev) - 1)]
            nxt = np.where((pos < len(ev)) & (nv < np.iinfo('int64').max // 4), (nv - sq) / NS, np.nan)
            put('st_arr_next', sidx, nxt)
            # same-stand departures: previous takeoff from same stand
            sT = np.sort(sq)
            p2 = np.searchsorted(sT, sq, 'left')
            put('st_dep_prev_gap', sidx, np.where(p2 >= 1, (sq - sT[np.maximum(p2 - 1, 0)]) / NS, np.nan))
            # arrivals at stand between previous same-stand takeoff and my takeoff
            prevT = np.where(p2 >= 1, sT[np.maximum(p2 - 1, 0)], sq - 86400 * NS)
            put('st_arr_since_prevdep', sidx, np.searchsorted(ev, sq, 'left') - np.searchsorted(ev, prevT, 'left'))
            # AOBT relation: arrivals at same stand with inb in (AOBT, T)
            sok = Aok[sidx]
            if sok.any():
                put('st_arr_after_A', sidx[sok], np.searchsorted(ev, sq[sok], 'left') - np.searchsorted(ev, An[sidx][sok], 'left'))
            put('st_arr_after_S', sidx, np.searchsorted(ev, sq, 'left') - np.searchsorted(ev, Sn[sidx], 'left'))
    for k, v in newcols.items():
        X[k] = v
    # ---- group proxy stats (label-free): median proxy in same airport 30-min bucket
    X['b30'] = (dep.MVT_TIME_UTC.dt.floor('30min')).values
    g = X.groupby(['apt', 'b30'])['g_AOBT']
    c = g.transform('count'); sm = g.transform('sum')
    X['apt30_proxy_mean_ex'] = np.where(c > 1, (sm - X.g_AOBT.fillna(0)) / (c - X.g_AOBT.notna()), np.nan).astype('float32')
    X['apt30_proxy_med'] = g.transform('median').astype('float32')
    g = X.groupby(['c_rwy', 'b30'])['g_AOBT']
    X['rwy30_proxy_med'] = g.transform('median').astype('float32')
    g = X.groupby(['apt', 'b30'])['g_SCHED']
    X['apt30_gs_med'] = g.transform('median').astype('float32')
    X = X.drop(columns=['b30'])
    # derived
    X['T_minus_stgap'] = X.st_arr_gap1  # alias for clarity
    X['proxy_minus_stgap1'] = X.g_AOBT - X.st_arr_gap1
    X['gs_minus_stgap1'] = X.g_SCHED - X.st_arr_gap1
    X.to_parquet(p)
    print('features built', X.shape, time.time() - t0)
    return X


if __name__ == '__main__':
    X = build()
    print(X.describe().T.to_string())
