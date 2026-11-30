"""Build a self-contained delivery from a reviewed scene snapshot."""
import argparse
import copy
import hashlib
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    src = a.snapshot.resolve()
    out = a.output.resolve()
    if not out.is_relative_to(REPO) or out.exists():
        raise ValueError("Use a new directory inside this repository")
    shutil.copytree(REPO / "packaging/pickup_refined_vla", out,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    current = src / "current_scene"
    scene_dir = out / "scene"
    scene_dir.mkdir()
    shutil.copy2(current / "scene.xml", scene_dir / "scene.xml")
    shutil.copytree(current / "assets", scene_dir / "assets")
    original = json.loads((current / "scene.json").read_text())
    state = json.loads((current / "state.json").read_text())
    readme = out / "readme.md"
    readme.write_text(readme.read_text(encoding="utf-8")
                      .replace("__SCENE_REVISION__", state["accepted_revision"])
                      .replace("__PACKAGE_DIRECTORY__", out.name), encoding="utf-8")
    bindings = json.loads((current / "asset_bindings.json").read_text())
    xml = ET.parse(scene_dir / "scene.xml").getroot()
    asset = xml.find("asset")
    path_map = {b["source"]: b["snapshot"] for b in bindings["assets"]}
    # The optimized label is an inline MJCF mesh. Export the same explicit
    # vertices/faces for editing tools; simulation continues to use unchanged XML.
    for link in original["links"]:
        for name, spec in link["geo"].get("mesh_overrides", {}).items():
            if spec["path"] in path_map:
                continue
            mesh = next(e for e in asset.findall("mesh") if e.get("name") == name)
            vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
            faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
            target = scene_dir / "assets" / (name + "_inline.stl")
            with target.open("wb") as f:
                f.write(b"Exact explicit triangles exported from packaged MJCF".ljust(80, b" "))
                f.write(struct.pack("<I", len(faces)))
                for face in faces:
                    xyz = vertices[face]
                    normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
                    norm = np.linalg.norm(normal)
                    if norm:
                        normal /= norm
                    f.write(struct.pack("<12fH", *normal, *xyz.flatten(), 0))
            path_map[spec["path"]] = "assets/" + target.name
    portable = copy.deepcopy(original)
    portable["seed_dir"] = "."
    portable.pop("seed_hashes", None)
    remapped = []

    def rewrite(obj):
        if isinstance(obj, dict):
            if "path" in obj and isinstance(obj["path"], str):
                old = obj["path"]
                if old not in path_map:
                    raise ValueError(f"Unpackaged geometry reference: {old}")
                obj["path"] = path_map[old]
                obj["sha256"] = sha(scene_dir / obj["path"])
                remapped.append({"source": old, "relative": obj["path"]})
            for v in obj.values():
                rewrite(v)
        elif isinstance(obj, list):
            for v in obj:
                rewrite(v)
    rewrite(portable)
    portable["package_note"] = "Editable parameter metadata. scene.xml is the authoritative ready-to-load solver model."
    write(scene_dir / "parameters.json", portable)
    collections = {"right_robot": [], "left_robot": [], "dynamic_objects": [], "static_environment": []}
    for link in original["links"]:
        category = "right_robot" if link["id"].startswith("right_") else "left_robot" if link["id"].startswith("left_") else "dynamic_objects" if link["dynamic"] else "static_environment"
        collections[category].append({"id": link["id"], "parent": link["parent"], "visual_parts": link["texture"]["parts"]})
    write(scene_dir / "collections.json", {"groups": collections, "geom_group_2": "rendered visual geometry", "geom_group_3": "collision proxies"})
    write(scene_dir / "materials.json", {"materials": [e.attrib for e in asset.findall("material")],
          "textures": [e.attrib for e in asset.findall("texture")],
          "note": "This scene uses scalar material colors/alpha/shininess and mesh geometry; no bitmap texture files are referenced by MJCF."})
    write(scene_dir / "lighting.json", {"visual": {e.tag: e.attrib for e in xml.find("visual")},
          "lights": [e.attrib for e in xml.iter("light")], "shared_refinement_parameters": original["lighting"]})
    write(scene_dir / "cameras.json", {"width": 320, "height": 240, "fps": 30, "cameras": original["cameras"],
          "axes": "MuJoCo camera +X right, +Y up, -Z forward; all world positions in meters", "extrinsics": "Wrist cameras move with their parent links. env.camera_calibration() returns current world transforms."})
    for name in ("episodes", "reference", "provenance", "preview"):
        (out / name).mkdir()
    lengths = {}
    for eid in range(30):
        with np.load(current / f"rollouts/episode_{eid:06d}/rollout.npz", allow_pickle=False) as z:
            initial = {"initial_" + k: z[k][0] for k in ["qpos", "qvel", "ctrl", "position", "quaternion"]}
            initial.update(link_present=z["link_present"], reference_frames=len(z["time"]))
            np.savez_compressed(out / f"episodes/episode_{eid:06d}.npz", **initial)
            np.savez_compressed(out / f"reference/episode_{eid:06d}.npz",
                               **{"reference_" + k: z[k] for k in ["actions", "qpos", "qvel", "ctrl", "position", "quaternion", "camera_position", "camera_rotation"]})
            lengths[str(eid)] = len(z["time"])
    config = {"scene_revision": state["accepted_revision"], "mujoco_version": "3.8.1",
              "instruction": "Pick up the pink-labelled test tube.", "world_frame": original["world_frame"],
              "controller": original["controller"], "control_hz": 30,
              "action": {"shape": [7], "joint_order": [f"right_joint{i}" for i in range(1, 7)],
                         "joint_units": "absolute radians", "gripper": "index 6: 0=open, 1=closed",
                         "inactive_arm": "left arm held at original shared seed prior",
                         "interpolation": "linear position targets over 32 finite-force physics substeps"},
              "episode_ids": list(range(30)), "reference_frame_counts": lengths,
              "link_names": [l["id"] for l in original["links"]],
              "success_proxy": {"lift_m": .08, "hold_control_steps": 15, "requires_bilateral_finger_contact": True,
                                "validated_against_real_success": False},
              "split": "development episodes used during scene refinement; no held-out test set"}
    write(out / "runtime_config.json", config)
    shutil.copy2(current / "scene.json", out / "provenance/source_scene_parameters.json")
    shutil.copy2(current / "asset_bindings.json", out / "provenance/source_asset_bindings.json")
    for file in sorted((src / "reports").iterdir()):
        if file.is_file() and file.suffix in {".json", ".md"}:
            shutil.copy2(file, out / "provenance" / file.name)
    selection_path = src / "reports/selection_review.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        gate = selection["automatic_gate"]
        before, after = selection["roi_before"], selection["roi_after"]
        details = ["\n## 本次后排试管定向修改\n",
                   "从正面画面左到右的管径如下；修改前指自动基线。高度和初始 pose 保持原值，单位为 mm。\n",
                   "| 顺序 / link | 修改前 | 修改后 |\n|---|---:|---:|"]
        for i, change in enumerate(selection["changes_front_left_to_right"], 1):
            details.append(f"| {i} / {change['link']} | {change['diameter_before_mm']:.2f} | {change['diameter_after_mm']:.2f} |")
        details.extend(["\n第三根下部蓝标中心由世界高度 62.5 mm 移到 87.5 mm，标记高 14 mm，使用青蓝色材质。"
                        "碰撞几何同步增粗，后排管壁使用 4 ms / 1.5 的接触参数先验。",
                        f"\n30 个首帧的后排区域 PSNR：{before['psnr']:.4f} → {after['psnr']:.4f}；"
                        f"SSIM：{before['ssim']:.4f} → {after['ssim']:.4f}。这是局部外观诊断。",
                        f"\n原综合 loss：{gate['mean_loss_before']:.6f} → {gate['mean_loss_after']:.6f}（越低越好）。"
                        f"原自动 gate 通过：{gate['accepted']}；原因：{', '.join(gate['reasons']) or '无'}。",
                        "详见 provenance/selection_review.json。\n"])
        if selection.get("exported_for_testing"):
            details.append("**这是指定管径的测试候选，未采用为通过物理 gate 的版本。** 未通过的退化约束："
                           + ", ".join(selection["remaining_guardrail_failures"]) + "。运行接口验证不等于物理真实性验证。")
        else:
            details.append("本包依据用户指定的几何与蓝标修改选择。原物理、逐 episode、最差片段等退化约束均通过；"
                           "局部外观改善不代表原综合目标改善。自动最佳版本和原 gate 判定保持留存。")
        comparison = selection.get("comparison_to_previous_requested_version")
        if comparison:
            compared = comparison["regression_gate"]
            details.append(f"\n相对上一指定几何版本 {comparison['previous_revision'][:12]}，综合 loss："
                           f"{compared['mean_loss_before']:.6f} → {compared['mean_loss_after']:.6f}。")
        with readme.open("a", encoding="utf-8") as f:
            f.write("\n".join(details))
    for name in ["real_mujoco.mp4", "preview.jpg", "manifest.json"]:
        shutil.copy2(src / "video" / name, out / "preview" / name)
    for name in ["rear_tubes_before_after.jpg", "contact_frame_129.jpg"]:
        comparison = src / "video" / name
        if comparison.exists():
            shutil.copy2(comparison, out / "preview" / comparison.name)
    write(out / "provenance/build.json", {"revision": state["accepted_revision"], "packaged_mjcf_sha256": sha(scene_dir / "scene.xml"),
          "source_portable_mjcf_sha256": sha(current / "scene.xml"), "runtime_requires_source_repository": False,
          "geometry_references_remapped": remapped,
          "refinement_scope": state.get("refinement_scope", "paused_scene_snapshot")})
    print("PACKAGE_STAGED", out, flush=True)


if __name__ == "__main__":
    main()
