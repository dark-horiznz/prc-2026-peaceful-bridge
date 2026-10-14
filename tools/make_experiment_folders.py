import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
C = "experiments/_code"
F = "code/final_2026_10_10"
REBUILD = {"v44": "rebuild_v44", "v45": "rebuild_v45"}
STATUS = json.loads((ROOT / "results" / "reproducibility.json").read_text()) if (ROOT / "results" / "reproducibility.json").exists() else {}


def code_for(n):
    if n == 1: return [f"{C}/v01_v03_baseline/src/train_v1.py"]
    if n == 3: return [f"{C}/v01_v03_baseline/src/peaceful-bridge_v3.py"]
    if n == 4: return [f"{C}/v01_v03_baseline/src/peaceful-bridge_v4_gpu.py"]
    if n == 5: return [f"{C}/v04_v09_notebooks/prc_taxi_v6/PRC_2026_Taxi_Out_Submission_v5_executed.ipynb"]
    if n in (6, 7, 8): return [f"{C}/v04_v09_notebooks/PRC_2026_Taxi_Out_Submission_v{n}.ipynb"]
    if n == 9: return [f"{C}/v10_v14_kaggle/prc_taxi_v10_research"]
    if n == 10: return [f"{C}/v10_v14_kaggle/PRC_2026_Taxi_Out_v10_Kaggle_fast.ipynb"]
    if n == 11: return [f"{C}/v10_v14_kaggle/PRC_2026_Kumo_Tabular_Kaggle.ipynb", f"{C}/v10_v14_kaggle/prc_taxi_v10_research"]
    if n == 12: return [f"{C}/v10_v14_kaggle/PRC_2026_Taxi_Out_v11_Kaggle.ipynb"]
    if n == 13: return [f"{C}/v10_v14_kaggle/prc_taxi_v10_research"]
    if 14 <= n <= 22: return [f"{C}/v15_v22_adsb_corrector/research_leaps_2026_10_04", f"{C}/v15_v22_adsb_corrector/research_gap_2026_10_04"]
    if 23 <= n <= 28: return [f"{C}/v23_v28_blends/research_jump_2026_10_05", f"{C}/v23_v28_blends/research_automl_2026_10_07"]
    step = {29: "build_v29.sh", 30: "build_v30.sh", 31: "build_v31.sh", 32: "post/apply_daily.py", 33: "post/final_rules.py", 34: "post/daily_layer.py",
            35: "post/daily_layer.py", 36: "post/daily_layer.py", 37: "post/meta_corrector.py", 38: "post/meta_corrector.py", 39: "post/meta_corrector.py",
            40: "post/meta_corrector.py", 41: "post/evidence_rules.py", 42: "post/rome_resolve.py", 43: "post/meta_corrector.py", 44: "post/mvt_grid_rule.py", 45: "post/level_final.py"}[n]
    return [f"{F}/{step}", f"{F}/README.md"]


def evidence_for(n):
    K = "kaggle_evidence/"
    if n <= 9: return "none (trained locally or on Colab)"
    if n == 10: return f"`{K}sorcererbi/prc-2026-taxi-out-v10-fast`"
    if n == 11: return f"`{K}sorcererbi/prc-2026-taxi-out-v10-fast`, `{K}sorcererbi/prc-2026-kumo-tabular`"
    if n == 12: return f"`{K}sorcererbi/prc-2026-taxi-out-v11`"
    if n == 13: return f"`{K}sorcererbi/prc-2026-taxi-out-v11`, `{K}sorcererbi/prc-2026-kumo-tabular`"
    if n == 14: return "none (post-processing of v13)"
    if n <= 22: return f"`{K}*/prc-adsb-extract-*` and `{K}kaggle-account-b/prc-adsb-refetch-2025` (ADS-B extraction)"
    if n == 23: return f"`{K}kaggle-account-b/prc-2026-taxi-out-v23a`, `{K}kaggle-account-b/prc-2026-taxi-out-v23b`"
    if n in (24, 25): return f"`{K}kaggle-account-c/prc-2026-taxi-out-v24a`, `{K}sorcererbi/prc-2026-taxi-out-v24b`"
    if n == 26: return f"`{K}kaggle-account-b/prc-2026-taxi-out-v26a`, `v26b`, `{K}sorcererbi/prc-2026-taxi-out-v26c`, `v26f`, Kumo runs `prc-2026-kumo2-*`, `prc-2026-kumo3-*`"
    if n in (27, 28): return f"`{K}kaggle-account-b/prc-2026-automl-ag-*` (AutoGluon), Kumo runs `prc-2026-kumo3-*`, `prc-2026-taxi-out-v26*`"
    return f"`{K}sorcererbi/prc-2026-final-train-f`, `-train-f2`, `-kumo-*`, `{K}kaggle-account-b/prc-2026-final-ag`, `{K}*/prc-adsb-extract-2026*`"


for r in csv.DictReader(open(ROOT / "results" / "versions.csv")):
    v = r["version"]; n = int(v[1:]); d = EXP / f"v{n:02d}"; d.mkdir(parents=True, exist_ok=True)
    reb = REBUILD.get(v)
    body = ["import sys", "from pathlib import Path", "sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common'))", "import version_tools as vt"]
    if reb:
        body += ["import rebuilds"]
    body += [f"vt.main('{v}'" + (f", rebuilds.{reb})" if reb else ")")]
    (d / f"main_v{n:02d}.py").write_text("\n".join(body) + "\n")
    st = STATUS.get(v, "reference file check only")
    ref = f"reference/peaceful-bridge_{v}.parquet"
    (d / "README.md").write_text(
        f"# {v}\n\n{r['change']}\n\n- RMSE on January + July 2026: {r['rmse']}\n- submitted file: `{ref}`" + ("" if (ROOT / ref).exists() else " (not retained)") +
        "\n- code: " + ", ".join(f"`{c}`" for c in code_for(n)) + "\n- training evidence: " + evidence_for(n) + "\n"
        f"- run: `python main_v{n:02d}.py` checks the stored file" + (f"; `python main_v{n:02d}.py --rebuild` rebuilds it from the previous version's file" if reb else "") +
        f"\n- reproducibility: {st}\n")
print("folders:", len(list(EXP.glob("v*"))))
