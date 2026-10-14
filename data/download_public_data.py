import sys, urllib.request
from pathlib import Path
BASE = "https://www.eurocontrol.int/performance/data/download/csv/"
FILES = ["all_pre_departure_delays_2025.csv", "all_pre_departure_delays_2026.csv", "taxi_out_additional_time_2025.csv", "taxi_out_additional_time_2026.csv"]
out = Path(__file__).resolve().parent / "external" / "eurocontrol"; out.mkdir(parents=True, exist_ok=True)
for f in FILES:
    req = urllib.request.Request(BASE + f, headers={"User-Agent": "Mozilla/5.0"})
    (out / f).write_bytes(urllib.request.urlopen(req, timeout=60).read()); print("saved", out / f)
