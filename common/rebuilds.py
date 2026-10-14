from version_tools import ROOT, REF, DATA, run_step

MOV = DATA / "derived" / "movements.parquet"
PUB = DATA / "external" / "eurocontrol"


def rebuild_v44(target):
    run_step("mvt_grid_rule.py", REF / "peaceful-bridge_v43.parquet", DATA / "competition" / "ranking.parquet", MOV, target,
             "--also", DATA / "competition" / "final_ranking.parquet")


def rebuild_v45(target):
    run_step("level_final.py", REF / "peaceful-bridge_v44.parquet", DATA / "competition" / "ranking.parquet", MOV,
             PUB / "taxi_out_additional_time_2025.csv", PUB / "taxi_out_additional_time_2026.csv", target)


def rebuild_v46(target):
    # public run (v45) blended with the run of the same chain on the final release (final file before step B13)
    run_step("release_blend.py", REF / "peaceful-bridge_v45.parquet", REF / "peaceful-bridge_final_b12.parquet",
             DATA / "competition" / "ranking.parquet", DATA / "competition" / "final_ranking.parquet", target)
