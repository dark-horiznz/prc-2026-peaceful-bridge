"""Rotation matching features: link each departure to the most recent inbound flight of the same operator parked at the same stand.

A late aircraft usually leaves the stand a short turnaround after its inbound flight parks, and inbound in-block times are given in the
test files, so (takeoff - inbound in-block) bounds and informs the taxi-out time.  Uses only arrival rows and the departure's own columns.
"""
import numpy as np, pandas as pd


def build_rotation(df):
    """df: all movements (both phases) with columns PHASE, ADEP, ADES, STAND, AIRCRAFT_OPERATOR_f, AIRCRAFT_TYPE, FLIGHT,
    MVT_TIME_UTC, BLOCK_TIME_UTC, SCHED_TIME_UTC.  Returns a DataFrame aligned to df[df.PHASE=='DEP'] in order (RangeIndex)."""
    dep = df[df.PHASE == "DEP"].reset_index(drop=True)
    arr = df[(df.PHASE == "ARR") & df.BLOCK_TIME_UTC.notna()]
    op = lambda f: f.AIRCRAFT_OPERATOR_f.astype(str).str[:12].values
    fnum = lambda f: pd.to_numeric(f.FLIGHT.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce").values
    pref = lambda f: f.FLIGHT.astype(str).str.extract(r"^([A-Z]+)", expand=False).values
    left = pd.DataFrame({"_i": np.arange(len(dep)), "apt": dep.ADEP.astype(str).values, "stand": dep.STAND.astype(str).values,
                         "op": op(dep), "t": dep.MVT_TIME_UTC.values, "sched_d": dep.SCHED_TIME_UTC.values,
                         "type_d": dep.AIRCRAFT_TYPE.astype(str).values, "fn_d": fnum(dep), "pre_d": pref(dep)})
    right = pd.DataFrame({"apt": arr.ADES.astype(str).values, "stand": arr.STAND.astype(str).values, "op": op(arr),
                          "t": arr.BLOCK_TIME_UTC.values, "land": arr.MVT_TIME_UTC.values, "sched_a": arr.SCHED_TIME_UTC.values,
                          "type_a": arr.AIRCRAFT_TYPE.astype(str).values, "fn_a": fnum(arr), "pre_a": pref(arr)})
    left = left.sort_values("t"); right = right.sort_values("t")
    right["inb"] = right["t"]        # merge_asof consumes the join key, keep a copy
    m = pd.merge_asof(left, right, on="t", by=["apt", "stand", "op"], direction="backward",
                      tolerance=pd.Timedelta(hours=8), suffixes=("", "_r"))
    m = m.sort_values("_i").reset_index(drop=True)
    sec = lambda a, b: (pd.to_datetime(a) - pd.to_datetime(b)).dt.total_seconds().to_numpy("float32")
    R = pd.DataFrame(index=np.arange(len(dep)))
    R["rot_gap"] = sec(m["t"], m["inb"])                       # takeoff minus inbound in-block
    R["rot_land_gap"] = sec(m["t"], m["land"])
    R["rot_plan_turn"] = sec(m["sched_d"], m["sched_a"])       # planned turnaround
    R["rot_inb_late"] = sec(m["inb"], m["sched_a"])            # how late the inbound parked vs its schedule
    R["rot_type_match"] = (m["type_d"] == m["type_a"]).astype("float32").where(m["inb"].notna())
    R["rot_fn_diff"] = (m["fn_d"] - m["fn_a"]).astype("float32")
    R["rot_same_pref"] = (m["pre_d"] == m["pre_a"]).astype("float32").where(m["inb"].notna())
    R["rot_dep_late"] = sec(m["t"], m["sched_d"])               # takeoff vs departure schedule
    return R
