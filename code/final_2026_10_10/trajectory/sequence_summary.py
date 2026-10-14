"""Label-free summaries of the 2-hour ADS-B sequence before take-off (inputs of the meta-corrector, post/meta_corrector.py).

The sequence is the one of build_sequences.py / traj_final.py: 96 time bins over the two hours before the supplied take-off
(300 s bins before -1 h, 75 s to -30 min, 30 s after), channels 0 occupied, 1 ground speed / 40 kt, 2-3 position relative to
the airport reference point (10 km units), 6 surface fraction, 7 altitude / 4000 ft. Per departure (seconds before take-off,
measured at the start of the bin):
  sq_first_surf  first bin observed on the surface          sq_first_move  first bin moving on the surface (> 3 kt)
  sq_last_stop   last stationary surface bin (< 1 kt), the final minute excluded
  sq_nsurf       surface bins                               sq_occ18       occupied bins in the last 18 minutes
  sq_dist0       distance from the reference point when first seen on the surface (m)
  sq_last_air    last airborne bin (inbound flight), the final 2 minutes excluded
  sq_stop18      stationary surface bins in the last 18 minutes (queueing)
usage: python sequence_summary.py <matches.parquet (MVT_ID, seq_row)> <sequences.npy> <out.parquet>
"""
import sys
import numpy as np, pandas as pd

EDGES = np.concatenate([np.arange(-7200, -3600, 300), np.arange(-3600, -1800, 75), np.arange(-1800, 1, 30)]).astype("float64")
COLS = ["sq_first_surf", "sq_first_move", "sq_last_stop", "sq_nsurf", "sq_occ18", "sq_dist0", "sq_last_air", "sq_stop18"]


def summarise(seq, chunk=200000):
    N = seq.shape[0]; out = np.full((N, 8), np.nan, dtype="float32"); st = EDGES[:-1]
    first = lambda m: np.where(m.any(1), np.argmax(m, axis=1), -1)
    last = lambda m: np.where(m.any(1), m.shape[1] - 1 - np.argmax(m[:, ::-1], axis=1), -1)
    at = lambda i: np.where(i >= 0, -st[np.clip(i, 0, 95)], np.nan)
    for a in range(0, N, chunk):
        s = np.asarray(seq[a:a + chunk], dtype="float32"); occ = s[:, 0] > 0.5; spd = s[:, 1] * 40
        surf = (s[:, 6] > 0.5) & occ; alt = s[:, 7] * 4000; dist = np.sqrt(s[:, 2] ** 2 + s[:, 3] ** 2) * 10000
        mov = surf & (spd > 3); stop = surf & (spd < 1); stop_early = stop.copy(); stop_early[:, -2:] = False
        air = occ & (alt > 300) & ~surf
        fs = first(surf)
        o = out[a:a + len(s)]
        o[:, 0] = at(fs); o[:, 1] = at(first(mov)); o[:, 2] = at(last(stop_early)); o[:, 3] = surf.sum(1); o[:, 4] = occ[:, 60:].sum(1)
        o[:, 5] = np.where(fs >= 0, dist[np.arange(len(s)), np.clip(fs, 0, 95)], np.nan)
        o[:, 6] = at(last(air[:, :-4])); o[:, 7] = (stop & (np.arange(96)[None, :] >= 60)).sum(1)
    return pd.DataFrame(out, columns=COLS)


if __name__ == "__main__":
    m = pd.read_parquet(sys.argv[1], columns=["MVT_ID", "seq_row"]); seq = np.load(sys.argv[2], mmap_mode="r")
    F = summarise(seq).iloc[m.seq_row.to_numpy()].reset_index(drop=True); F.insert(0, "MVT_ID", m.MVT_ID.to_numpy())
    F.to_parquet(sys.argv[3], index=False); print(f"{len(F):,} departures; non-missing", F[COLS].notna().mean().round(3).to_dict())
