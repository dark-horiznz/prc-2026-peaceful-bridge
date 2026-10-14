"""Download speed test for adsb.lol globe_history on Kaggle (or any machine).

Paste into one Kaggle notebook cell (Settings -> Internet ON) or run: python kaggle_speedtest.py
Downloads real archive bytes from GitHub releases but writes NOTHING to disk (bytes are discarded).
Tests: single stream, then 4 / 8 / 16 parallel range requests, each capped at TEST_MB.
"""
import json, os, shutil, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

DAY = "2026.01.15"          # any day in the range we need
REPO = "adsblol/globe_history_2026"
TEST_MB = 400                # bytes pulled per test (total ~1.6 GB over all tests)
UA = {"User-Agent": "prc-speedtest"}
MAX_SEC = 60                 # each test stops after this many seconds


def find_asset():
    for kind in ("prod", "staging"):
        tag = f"v{DAY}-planes-readsb-{kind}-0"
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                f"https://api.github.com/repos/{REPO}/releases/tags/{tag}", headers=UA)))
        except urllib.error.HTTPError:
            continue
        a = sorted(r["assets"], key=lambda a: a["name"])[0]
        return a["browser_download_url"], a["size"], tag, len(r["assets"]), sum(x["size"] for x in r["assets"])
    raise SystemExit(f"no release found for {DAY}")


def pull(url, start, nbytes, deadline):
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{start + nbytes - 1}"})
    got = 0
    with urllib.request.urlopen(req, timeout=60) as r:
        while True:
            b = r.read(1 << 20)
            if not b or time.time() > deadline:
                break
            got += len(b)
    return got


def test(url, size, streams):
    total = min(TEST_MB << 20, size)
    chunk = total // streams
    t0 = time.time()
    with ThreadPoolExecutor(streams) as ex:
        got = sum(ex.map(lambda k: pull(url, k * chunk, chunk, t0 + MAX_SEC), range(streams)))
    dt = time.time() - t0
    return got / dt / 1e6, got, dt


if __name__ == "__main__":
    du = shutil.disk_usage("/kaggle/working" if os.path.exists("/kaggle/working") else ".")
    print(f"CPUs: {os.cpu_count()}   free disk: {du.free / 1e9:.1f} GB")
    url, size, tag, nparts, daysize = find_asset()
    print(f"release {tag}: {nparts} parts, {daysize / 1e9:.2f} GB for the day; testing on {url.rsplit('/', 1)[1]}")
    results = {}
    for s in (1, 4, 8, 16):
        mbps, got, dt = test(url, size, s)
        results[s] = mbps
        print(f"{s:2d} stream(s): {mbps:6.1f} MB/s  ({got / 1e6:.0f} MB in {dt:.1f} s)")
    best = max(results, key=results.get)
    per_day = daysize / (results[best] * 1e6)
    print(f"\nbest: {best} streams at {results[best]:.1f} MB/s -> about {per_day / 60:.1f} min per day of data,"
          f" {92 * per_day / 3600:.1f} h for ~92 days (download only; Mac reference 10-13 MB/s with 8 streams)")
