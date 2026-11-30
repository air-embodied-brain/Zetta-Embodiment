"""Print candidate observations for sequence annotation and synchronized review."""
import json
from pathlib import Path
import math

for p in sorted(Path("evidence").glob("*.trace.jsonl")):
    e=p.stem.split(".")[0]
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    def first(test, start=1):
        return next((r["step"] for r in rows[start:] if test(r)), None)
    def j(r, i):
        return (r["measured_joint_state"] or [-3.33]*14)[i]
    def low(a,b):
        return a-b if a is not None else None
    k_close=first(lambda r:j(r,13)>-3.1)
    k_lift=first(lambda r:r["kettle_lift_m"]>=.05-1e-9)
    p_pre=first(lambda r:r["kettle_tilt_deg"]>=60, k_lift or 1)
    cap_start=first(lambda r:(r["capture"] or 0)>=.002)
    spill_start=first(lambda r:(r["spill"] or 0)>=.002)
    spill5=first(lambda r:(r["spill"] or 0)>=.05)
    p_peak=max(rows,key=lambda r:r["kettle_tilt_deg"])["step"]
    p_end=first(lambda r:r["kettle_tilt_deg"]<45, p_peak+1)
    k_open=first(lambda r:j(r,13)<-1, p_end or p_peak)
    k_leave=first(lambda r:j(r,13)<-3.0, k_open or p_peak)
    c_close=first(lambda r:j(r,6)>-3.1, (p_end or p_peak))
    c_lift=first(lambda r:r["cup_lift_m"]>=.05-1e-9, (p_end or p_peak))
    keys={"Kp":low(k_close,1),"Ko":k_close,"Kz":k_lift,"Pp":p_pre,"Po":cap_start,
          "Ps":spill_start,"P5":spill5,"Pk":p_peak,"Pz":p_end,"Rp":low(k_open,1),"Ro":k_open,
          "Rz":k_leave,"Cp":low(c_close,1),"Co":c_close,"Cz":c_lift,"End":rows[-1]["step"]}
    print(e, keys)
    print(" stage step Kcm  kdeg  JAW R    Cup cm Cdeg   JAW L    CAP% SPL%    SpoutXY cm        Spout rim cm      R in kettle cm           L in cup cm")
    for name, k in keys.items():
        if k is None: continue
        r=rows[k]
        print("%5s %4d %5.1f %5.1f %6.2f %7.1f %5.1f %6.2f %7.2f %6.2f [%6.2f,%6.2f] %9.2f     [%6.2f,%6.2f,%6.2f]     [%6.2f,%6.2f,%6.2f]"%
         (name,k,r["kettle_lift_m"]*100,r["kettle_tilt_deg"],j(r,13),r["cup_lift_m"]*100,r["cup_tilt_deg"],j(r,6),
          100*(r["capture"] or 0),100*(r["spill"] or 0),
          *(v*100 for v in r["spout_in_cup_m"][:2]),100*r["spout_height_above_rim_m"],
          *(v*100 for v in r["right_in_kettle_m"]),*(v*100 for v in r["left_in_cup_m"])))
