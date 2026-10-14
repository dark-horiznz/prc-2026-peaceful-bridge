import json, os, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
WORKP = str(ROOT / "work") + "/"; FROZEN = str(ROOT / "code" / "research_goal220_2026_10_07" / "data") + "/"
seen = {}
for line in open(ROOT / "work" / "trace.log"):
    a, b = line.rstrip("\n").split("\t")
    if (a.startswith(WORKP) or a.startswith(FROZEN)) and os.path.isfile(b) and not b.startswith(WORKP):
        seen[a] = b


def store_path(a):
    if a.startswith(FROZEN):
        return "data/derived/frozen/" + a[len(FROZEN):], a[len(str(ROOT)) + 1:]
    rel = a[len(WORKP):]
    if rel.startswith("final/data/"): return "data/competition/" + rel[len("final/data/"):], "work/" + rel
    if rel == "final/movements.parquet": return "data/derived/movements.parquet", "work/" + rel
    if rel.startswith("final/evidence/"): return "data/derived/evidence/" + rel[len("final/evidence/"):], "work/" + rel
    if rel.startswith("pru/"): return "data/external/eurocontrol/" + rel[4:], "work/" + rel
    return "weights/predictions/" + rel, "work/" + rel


man, copied = [], 0
for a, real in sorted(seen.items()):
    store, dst = store_path(a)
    if a.endswith("/trace.log"): continue
    target = ROOT / store; target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(real, target); copied += 1
    man.append({"dst": dst, "src": store})
json.dump(man, open(ROOT / "final_submission" / "manifest.json", "w"), indent=1)
size = sum((ROOT / m["src"]).stat().st_size for m in man) / 1e9
print(f"{len(man)} files in manifest, {copied} copied, {size:.2f} GB")
