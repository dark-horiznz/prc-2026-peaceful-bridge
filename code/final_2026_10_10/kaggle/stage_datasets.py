"""Stage the private Kaggle datasets the final-phase kernels read (competition data + evidence of every departure).
usage: python stage_datasets.py <work_dir> <owner> <out_dir>   then, per folder:  kaggle datasets create -p <out_dir>/<slug>
Folders: prc-2026-final-data (12 training files + final_ranking + final_submitting), prc-adsb-features-final,
prc-opdi-features-final, prc-context-features-final.  All private (competition data and derived evidence)."""
import json, os, shutil, sys
W, owner, out = sys.argv[1:4]
spec = {
    "prc-2026-final-data": ([os.path.join(W, "data", f) for f in sorted(os.listdir(os.path.join(W, "data"))) if f.endswith(".parquet")],
                            "PRC 2026 final data", "PRC Data Challenge 2026 data (training 2025 + final ranking Jan/Feb/Jun/Jul 2026). Private copy for team peaceful-bridge."),
    "prc-adsb-features-final": ([os.path.join(W, "evidence", "adsb_features.parquet")], "PRC ADS-B features final",
                                "Per-departure ADS-B evidence (adsb.lol contributors, ODbL 1.0), all training and final ranking departures. No labels."),
    "prc-opdi-features-final": ([os.path.join(W, "evidence", "opdi_features.parquet")], "PRC OPDI features final",
                                "Per-departure OPDI ground-event evidence (EUROCONTROL / OpenSky Network, opdi.aero), re-centred per airport-month. No labels."),
    "prc-context-features-final": ([os.path.join(W, "evidence", "context_features.parquet")], "PRC context features final",
                                   "Label-free runway-order / same-stand-arrival context features for every departure. No labels."),
}
for slug, (files, title, desc) in spec.items():
    d = os.path.join(out, slug); os.makedirs(d, exist_ok=True)
    for f in files:
        shutil.copy2(os.path.realpath(f), os.path.join(d, os.path.basename(f)))
    json.dump({"title": title, "id": f"{owner}/{slug}", "licenses": [{"name": "other"}], "description": desc},
              open(os.path.join(d, "dataset-metadata.json"), "w"), indent=1)
    print(slug, len(files), "files", round(sum(os.path.getsize(os.path.join(d, os.path.basename(f))) for f in files) / 1e6), "MB")
