"""ARX-only chronological visual evidence materialization."""
from __future__ import annotations
import json
from pathlib import Path
from PIL import Image, ImageDraw


def materialize_contact_sheets(attempt: Path, *, source_fps: int = 15) -> dict[str, Path]:
    manifest = json.loads((attempt / "visual-timestep-manifest.json").read_text())
    frames = {int(x["step_index"]): x for x in manifest["timesteps"]}
    steps = sorted(frames)
    if not steps: raise ValueError("empty ARX visual manifest")
    overview = steps[::max(1, int(source_fps))] or steps[:1]
    event = steps[-31:]
    sidecar = attempt / "privileged_observations.jsonl"
    if sidecar.is_file():
        for line in sidecar.read_text().splitlines():
            if not line.strip(): continue
            row = json.loads(line)
            interaction = row.get("privileged", {}).get("interaction", {})
            if interaction.get("gripper_closed"):
                center = int(row["step_index"])
                event = [step for step in steps if center - 10 <= step <= center + 20]
                break
    root = attempt / "analysis-visuals"; root.mkdir(exist_ok=True)
    def write(selected: list[int], path: Path) -> None:
        rows = []
        for step in selected:
            item = frames[step]; images = []
            for camera in ("front_rgb", "left_rgb", "right_rgb"):
                view = next(v for v in item["views"] if v["camera"] == camera)
                images.append(Image.open(attempt / view["path"]).convert("RGB"))
            w, h = images[0].size; row = Image.new("RGB", (w * 3, h + 18), "black")
            for i, image in enumerate(images):
                row.paste(image, (i * w, 18)); ImageDraw.Draw(row).text((i*w+4,2), ("front","left","right")[i], fill="white")
            rows.append(row)
        out = Image.new("RGB", rows[0].size[:1] + (sum(r.height for r in rows),), "black")
        y = 0
        for row in rows: out.paste(row, (0,y)); y += row.height
        out.save(path)
    overview_path = root / "overview-three-camera-contact-sheet.png"
    event_path = root / "event-00-three-camera-contact-sheet.png"
    write(overview, overview_path); write(event, event_path)
    return {"episode_overview": overview_path, "event_window": event_path}
