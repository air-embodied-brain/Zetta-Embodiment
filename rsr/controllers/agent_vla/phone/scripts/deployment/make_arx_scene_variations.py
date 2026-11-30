#!/usr/bin/env python3
"""Create deterministic visual-domain variations of prepared ARX tube scenes."""
import argparse
import colorsys
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/zetta-arx-cache")
import imageio.v2 as imageio
import mujoco
import numpy as np

from robots.arx.environment import ArxMujocoEnv


LABELS = {
    "pink_external_band_material": "decrease",
    "green_external_band_material": "increase",
    "blue_external_band_material": "increase",
}


def fmt(values):
    return " ".join(f"{float(value):.8g}" for value in values)


def adjust_saturation(rgba, factor, direction):
    r, g, b, a = map(float, rgba.split())
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    changed = s * factor if direction == "decrease" else s + (1.0 - s) * factor
    r, g, b = colorsys.hsv_to_rgb(h, float(np.clip(changed, 0.0, 1.0)), v)
    return [r, g, b, a], s, changed


def replace_file(path, writer):
    """Write then rename so source hardlinks are never modified in place."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp = Path(temporary.name)
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/arx_pickup_test_tube_10_new"))
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261010)
    parser.add_argument("--output-prefix", default="runs/arx_pickup_test_tube_10_variation_")
    args = parser.parse_args()
    source = args.source.resolve()
    root = Path.cwd().resolve()
    summaries = []

    for variation in range(1, args.count + 1):
        output = (root / f"{args.output_prefix}{variation}").resolve()
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        shutil.copytree(source / "assets", output / "assets", copy_function=os.link)
        (output / "trajectories").mkdir()
        records, parameters = [], []
        for episode in range(10):
            name = f"episode_{episode:06d}"
            src, dest = source / name, output / name
            shutil.copytree(src, dest, copy_function=os.link)
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, variation, episode]))
            tree = ET.parse(src / "scene.xml")
            xml_root = tree.getroot()

            saturation = {}
            pink_factor = rng.uniform(0.48, 0.82)
            other_factor = rng.uniform(0.18, 0.52)
            for material in xml_root.find("asset").iter("material"):
                material_name = material.get("name")
                if material_name not in LABELS:
                    continue
                direction = LABELS[material_name]
                factor = pink_factor if direction == "decrease" else other_factor
                rgba, old_s, new_s = adjust_saturation(material.get("rgba"), factor, direction)
                material.set("rgba", fmt(rgba))
                saturation[material_name] = {"original": old_s, "modified": new_s}

            ambient = rng.uniform(0.34, 0.46)
            headlight_scale = rng.uniform(0.80, 0.95)
            headlight = xml_root.find("visual/headlight")
            headlight.set("ambient", fmt([ambient] * 3))
            headlight.set("diffuse", fmt([0.58125 * headlight_scale] * 3))

            light = next(xml_root.iter("light"))
            pos = [rng.uniform(-0.72, -0.12), rng.uniform(0.12, 0.72), rng.uniform(1.38, 1.85)]
            light_scale = rng.uniform(0.78, 0.94)
            light.set("pos", fmt(pos))
            light.set("diffuse", fmt([0.7 * light_scale] * 3))
            light.set("specular", fmt([0.6 * light_scale] * 3))
            replace_file(dest / "scene.xml", lambda path: tree.write(path, encoding="utf-8", xml_declaration=True))

            model = mujoco.MjModel.from_xml_path(str(dest / "scene.xml"))
            replace_file(dest / "model.mjb", lambda path: mujoco.mj_saveModel(model, str(path)))
            env = ArxMujocoEnv(
                prepared_scene_bundle=str(dest), mapping_path=str(dest / "mapping.json"),
                task_manifest=str(dest / "task.yaml"),
                camera_names={n: n for n in ("front_rgb", "left_rgb", "right_rgb")})
            try:
                obs, info = env.reset(seed=17)
                frame = np.concatenate([obs[n] for n in ("front_rgb", "left_rgb", "right_rgb")], axis=1)
                replace_file(dest / "three_view_frame0.png", lambda path: imageio.imwrite(path, frame, format="png"))
                assert np.isfinite(env.data.qacc).all()
            finally:
                env.close()

            xml_hash = hashlib.sha256((dest / "scene.xml").read_bytes()).hexdigest()
            metadata = json.loads((dest / "metadata.json").read_text())
            metadata.update(variation=variation, variation_seed=args.seed,
                            variation_source=str(source), source_sha256=xml_hash)
            replace_file(dest / "metadata.json", lambda path: path.write_text(json.dumps(metadata, indent=2) + "\n"))
            validation = json.loads((dest / "validation.json").read_text())
            validation.update(source_sha256=xml_hash, visual_variation_verified=True, reset_info=info)
            replace_file(dest / "validation.json", lambda path: path.write_text(json.dumps(validation, indent=2) + "\n"))
            records.append({"episode": episode, "scene": str(dest),
                            "mapping": str(dest / "mapping.json"), "task": str(dest / "task.yaml")})
            parameters.append({"episode": episode, "saturation": saturation, "ambient": ambient,
                               "headlight_strength_scale": headlight_scale,
                               "light_position": pos, "light_strength_scale": light_scale})
            print(f"variation {variation}/{args.count}, episode {episode}/9", flush=True)

        (output / "scenes.json").write_text(json.dumps(records, indent=2) + "\n")
        manifest = {"schema_version": 1, "source": str(source), "seed": args.seed,
                    "variation": variation, "parameters": parameters}
        (output / "variation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        summaries.append(str(output))
    print(json.dumps({"created": summaries}, indent=2))


if __name__ == "__main__":
    main()
