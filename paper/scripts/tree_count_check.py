"""Early-stopping bias of the CatBoost base models: held-out loss at the tree count averaged over the other five folds, read from the
nearest recorded point of each fold's validation curve, minus the loss at the fold's own best iteration.
usage: python tree_count_check.py <out.json> <training log> [<training log> ...]"""
import json, re, sys
C = {}
for f in sys.argv[2:]:
    cur, best = [], None
    for l in "".join(x.get("data", "") for x in json.load(open(f))).split("\n"):
        m = re.match(r"\s*(\d+):\s+learn: ([\d.]+)\s+test: ([\d.]+)", l)
        if m:
            if int(m[1]) == 0: cur = []
            cur.append((int(m[1]), float(m[3])))
        m = re.search(r"bestTest = ([\d.]+)", l)
        if m: best = float(m[1])
        m = re.search(r"fold \((\d+), (\d+)\) catboost\s+(\w+)\s+best_iter\s+(\d+)", l)
        if m: C[(m[3], f"{m[1]}-{m[2]}")] = (int(m[4]), best, cur); cur = []
out = []
for (k, f), (it, b, c) in C.items():
    o = [v[0] for (k2, f2), v in C.items() if k2 == k and f2 != f]; t = sum(o) / len(o); near = min(c, key=lambda x: abs(x[0] - t))
    out.append(dict(model=k, fold=f, best_iteration=it, best_loss=b, other_folds_iteration=round(t), read_at=near[0], loss_increase=round(near[1] - b, 4),
                    curve_covers=bool(min(it + 100, 10000) >= t)))
json.dump(out, open(sys.argv[1], "w"), indent=1)
for r in out: print(r)
