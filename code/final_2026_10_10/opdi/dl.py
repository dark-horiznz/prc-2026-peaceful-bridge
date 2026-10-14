"""Parallel range download of OPDI flight_events files (resumable per chunk).
usage: python dl.py <out_dir> <file_stem> [<file_stem> ...]"""
import os, sys, time, urllib.request, urllib.error, concurrent.futures as cf
B = "https://www.eurocontrol.int/performance/data/download/OPDI/v002/flight_events/"
CH = 16_000_000

def size(url):
    r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
    return int(r.headers["Content-Length"])

def get(url, s, e, path):
    if os.path.exists(path) and os.path.getsize(path) == e - s + 1:
        return 0
    for k in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "prc-research"})
            data = urllib.request.urlopen(req, timeout=120).read()
            if len(data) == e - s + 1:
                open(path, "wb").write(data); return len(data)
        except Exception as ex:
            time.sleep(2 + 3 * k)
    raise RuntimeError(f"failed {path}")

out = sys.argv[1]
for stem in sys.argv[2:]:
    fn = f"flight_events_{stem}.parquet"; dst = os.path.join(out, fn)
    if os.path.exists(dst):
        print("have", fn, flush=True); continue
    url = B + fn
    try:
        n = size(url)
    except urllib.error.HTTPError as ex:
        print("missing", fn, ex.code, flush=True); continue
    t0 = time.time()
    parts = [(s, min(s + CH, n) - 1, f"{dst}.part{i:04d}") for i, s in enumerate(range(0, n, CH))]
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda p: get(url, *p), parts))
    with open(dst + ".tmp", "wb") as w:
        for _, _, p in parts:
            w.write(open(p, "rb").read()); os.remove(p)
    os.rename(dst + ".tmp", dst)
    dt = time.time() - t0
    print(f"{fn} {n/1e6:.0f} MB in {dt:.0f}s = {n/1e6/dt:.1f} MB/s", flush=True)
