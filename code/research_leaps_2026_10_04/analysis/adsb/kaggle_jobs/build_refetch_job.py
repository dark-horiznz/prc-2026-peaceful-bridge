"""Build the Kaggle notebook + metadata that re-fetches ADS-B days v1 dropped or truncated.

usage: python build_refetch_job.py <out_dir> <slug> day [day ...]
Writes <out_dir>/<slug>.ipynb and <out_dir>/kernel-metadata.json (CPU, internet on, no data sources, private).
Launch (second account only, no competition attached):
  python3 <kaggle_submitter_dir>/submitter.py <out_dir>/<slug>.ipynb <out_dir>/kernel-metadata.json \
      --no-competition --internet --no-wait
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
out_dir, slug, days = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out_dir, exist_ok=True)
script = open(os.path.join(HERE, "..", "kaggle_adsb_job_v2.py")).read()
head = ("import os, sys\n"
        f"os.environ['ADSB_SET'] = {slug!r}\n"
        "os.environ['ADSB_BUDGET_H'] = '10.5'\n"
        f"sys.argv = ['job'] + {json.dumps(days)}\n")
nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": head.splitlines(True)},
                {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": (script.rstrip() + "\n\n\nmain()\n").splitlines(True)}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(out_dir, f"{slug}.ipynb"), "w"), indent=1)
meta = {"id": f"kaggle-account-b/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=1)
print(f"{len(days)} days -> {out_dir}/{slug}.ipynb")
