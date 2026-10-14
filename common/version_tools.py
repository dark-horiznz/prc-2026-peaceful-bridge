import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code" / "final_2026_10_10"
REF = ROOT / "reference"
DATA = ROOT / "data"


def row(version):
    for r in csv.DictReader(open(ROOT / "results" / "versions.csv")):
        if r["version"] == version:
            return r
    raise KeyError(version)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(new, ref):
    a, b = pd.read_parquet(new), pd.read_parquet(ref)
    ok_ids = len(a) == len(b) and (a.iloc[:, 0].to_numpy() == b.iloc[:, 0].to_numpy()).all()
    d = a.TAXITIME_SEC_mvt.to_numpy(float) - b.TAXITIME_SEC_mvt.to_numpy(float) if ok_ids else np.array([np.nan])
    print(f"rows {len(a)}  same ids/order {ok_ids}  identical {np.mean(d == 0):.4%}  RMS diff {np.sqrt(np.mean(d ** 2)):.3f} s  max {np.nanmax(np.abs(d)):.0f} s")
    print("sha256", sha(new)[:16], "| reference", sha(ref)[:16])
    return ok_ids and np.all(d == 0)


def verify(version):
    r = row(version); ref = REF / f"peaceful-bridge_{version}.parquet"
    print(f"{version}: {r['change']}\nstored RMSE on January + July 2026: {r['rmse']}")
    if not ref.exists():
        print("no stored submission file for this version"); return
    df = pd.read_parquet(ref)
    print(f"reference file {ref.name}: {len(df)} rows, columns {list(df.columns)}, ids unique {df.iloc[:, 0].is_unique}, nan {int(df.isna().sum().sum())}, sha256 {sha(ref)[:16]}")
    sub = DATA / "competition" / "submitting.parquet"
    if sub.exists():
        t = pd.read_parquet(sub); print("template ids and order match:", len(t) == len(df) and (t.MVT_ID_mvt.to_numpy() == df.MVT_ID_mvt.to_numpy()).all())


def run_step(script, *args):
    subprocess.run([sys.executable, str(CODE / "post" / script), *map(str, args)], check=True)


def main(version, rebuild=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args(); verify(version)
    if a.rebuild:
        if rebuild is None:
            print("rebuild from stored components is not available for this version; see README.md in this folder"); return
        out = Path(sys.argv[0]).resolve().parent / "output"; out.mkdir(exist_ok=True)
        target = out / f"peaceful-bridge_{version}.parquet"; rebuild(target)
        compare(target, REF / f"peaceful-bridge_{version}.parquet")
