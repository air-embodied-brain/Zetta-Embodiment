"""Shared material controls restricted to nonrobot assets."""
from __future__ import annotations
import xml.etree.ElementTree as ET
import numpy as np

DEFAULT = {"rack_emission_delta":0., "rack_green_scale":1., "glass_alpha_scale":1.,
           "glass_specular_delta":0., "rim_emission_delta":0., "table_emission_delta":0.}
BOUNDS = {"rack_emission_delta":(0.,.6), "rack_green_scale":(.8,1.4),
          "glass_alpha_scale":(.5,6.), "glass_specular_delta":(-.25,.6),
          "rim_emission_delta":(0.,.8), "table_emission_delta":(0.,.6)}
STEP = {"rack_emission_delta":.2, "rack_green_scale":.1, "glass_alpha_scale":1.,
        "glass_specular_delta":.15, "rim_emission_delta":.2, "table_emission_delta":.2}

def apply_material_parameters(candidate_xml, seed_xml, parameters):
    tree=ET.parse(candidate_xml);root=tree.getroot()
    seed=ET.parse(seed_xml).getroot()
    original={m.get("name"):m for m in seed.findall("asset/material")}
    locked={g.get("material") for b in root.findall(".//body")
            if b.get("name","").startswith(("left_","right_")) for g in b.findall("geom")}
    glass_names={"glass_beaker_material","pink_labelled_target_tube_material","green_labelled_tube_material"}
    glass_names.update(f"other_test_tube_{i}_material" for i in range(4))
    for mat in root.findall("asset/material"):
        name=mat.get("name")
        if name in locked:
            continue
        base=original[name]
        if name.startswith("rack_"):
            mat.set("emission",str(min(1.,float(base.get("emission","0"))+parameters["rack_emission_delta"])))
            rgba=np.fromstring(base.get("rgba","1 1 1 1"),sep=" ")
            rgba[1]=min(1.,rgba[1]*parameters["rack_green_scale"])
            mat.set("rgba"," ".join(map(str,rgba)))
        if name in glass_names:
            rgba=np.fromstring(base.get("rgba","1 1 1 1"),sep=" ")
            rgba[3]=float(np.clip(rgba[3]*parameters["glass_alpha_scale"],.01,1.))
            mat.set("rgba"," ".join(map(str,rgba)))
            mat.set("specular",str(np.clip(float(base.get("specular",".5"))+parameters["glass_specular_delta"],0,1)))
        if "open_rim" in name or name.startswith("beaker_measurement_tick"):
            mat.set("emission",str(min(1.,float(base.get("emission","0"))+parameters["rim_emission_delta"])))
        if name=="black_laboratory_table_material":
            mat.set("emission",str(min(1.,float(base.get("emission","0"))+parameters["table_emission_delta"])))
    ET.indent(tree)
    tree.write(candidate_xml,encoding="unicode")
