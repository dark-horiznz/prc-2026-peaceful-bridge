# ---- v3 patch (10 Oct 2026, final phase): appended to kaggle_adsb_job_v2.py before main() ----
# 1) some 2026 days are published as one unsplit .tar (e.g. 2026-06-11) -> v2 found "no release"
# 2) staging-0 replicas of 2026-06-06 / -23 / -25 parse silently short (27-55k trace files vs ~70k): prefer prod-0 and treat
#    a short file count as incomplete, so every replica is tried and the most complete one is kept.
_parts_for_v2 = parts_for
def parts_for(repo_year, kind, day):
    p = _parts_for_v2(repo_year, kind, day)
    if p:
        return p
    tag = f"v{day.replace('-', '.')}-planes-readsb-{kind}"
    url = f"https://github.com/adsblol/globe_history_{repo_year}/releases/download/{tag}/{tag}.tar"
    size = head_size(url)
    return [(f"{tag}.tar", url, size)] if size else []
FORCE_FIRST = {"2026-06-06": "prod-0", "2026-06-23": "prod-0", "2026-06-25": "prod-0"}
_candidates_v2 = candidates
def candidates(day):
    c = _candidates_v2(day); k = FORCE_FIRST.get(day)
    return ([(int(day[:4]), k)] + [x for x in c if x != (int(day[:4]), k)]) if k else c
_bad_day_v2 = bad_day
def bad_day(st):
    return _bad_day_v2(st) or st["files"] < 60000
