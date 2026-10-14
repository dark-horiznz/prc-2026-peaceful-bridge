"""Build Kaggle CPU notebooks that extract adsb.lol globe_history days for the final phase (Feb + Jun 2026).

usage: python build_extract_jobs.py <out_root>
Re-uses research_leaps_2026_10_04/analysis/adsb/kaggle_adsb_job_v2.py unchanged (same extraction as every earlier day).
Jan 31 and Jun 30 2026 were extracted earlier (sorcererbi/prc-adsb-extract-2026), so they are not repeated.
Source data: adsb.lol contributors, ODbL 1.0.
"""
import json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.join(HERE, "..", "..", "research_leaps_2026_10_04", "analysis", "adsb", "kaggle_adsb_job_v2.py")
days = [d.strftime("%Y-%m-%d") for d in list(pd.date_range("2026-02-01", "2026-02-28")) +
        [pd.Timestamp("2026-05-31")] + list(pd.date_range("2026-06-01", "2026-06-29"))]
SHARDS = [("kaggle-account-b", "fj1", days[0:12]), ("kaggle-account-b", "fj2", days[12:24]), ("kaggle-account-b", "fj3", days[24:36]),
          ("kaggle-account-b", "fj4", days[36:47]), ("kaggle-account-b", "fj5", days[47:58])]
assert sum(len(s[2]) for s in SHARDS) == len(days) == 58
SHARDS.append(("kaggle-account-b", "fj6", ["2026-03-01"]))    # next-day file for 28 Feb departures (day_features reads d-1, d, d+1)
script = open(JOB).read()
for owner, tag, ds in SHARDS:
    slug = f"prc-adsb-extract-2026{tag}"
    d = os.path.join(sys.argv[1], f"{owner}-{tag}"); os.makedirs(d, exist_ok=True)
    head = ("import os, sys\n" f"os.environ['ADSB_SET'] = {slug!r}\n" "os.environ['ADSB_BUDGET_H'] = '10.5'\n"
            f"sys.argv = ['job'] + {json.dumps(ds)}\n")
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": head.splitlines(True)},
                    {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": (script.rstrip() + "\n\n\nmain()\n").splitlines(True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(os.path.join(d, f"{slug}.ipynb"), "w"), indent=1)
    meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print(owner, slug, len(ds), ds[0], "..", ds[-1])
