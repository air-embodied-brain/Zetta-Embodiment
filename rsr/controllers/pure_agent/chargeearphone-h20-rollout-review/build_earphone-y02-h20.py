from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
from imageio_ffmpeg import get_ffmpeg_exe

site = Path(sys.argv[1])
(site / "clips").mkdir(parents=True, exist_ok=True)
cameras = ("front_rgb", "left_rgb", "right_rgb")
fps = 8
runs = [("earphone-y02-h20", "Collection", "batch")]
records = []
excluded = Counter()
for name, title, group in runs:
    batch = Path(f"artifacts/chargeearphone-collection-{name}")
    summary = json.loads((batch / "summary.json").read_text())
    for result in summary["results"]:
        if result["outcome"] == "blocked":
            excluded[group] += 1
            continue
        key = f'{result["slot"]:03d}-{result["attempt"]:02d}'
        root = Path(result["root"])
        frames_root = root / "agent-workspace/runtime/frames"
        frames = [d for d in sorted(frames_root.iterdir()) if d.is_dir() and
                  all((d / (camera + ".png")).is_file() for camera in cameras)] if frames_root.exists() else []
        reason = (result.get("controller") or {}).get("why", "")
        score_path = batch / key / "offline-score.json"
        score = {}
        if score_path.is_file():
            score = json.loads(score_path.read_text())
        if not frames:
            log = batch / key / "launcher.log"
            lines = log.read_text().strip().splitlines() if log.is_file() else []
            reason = result.get("startup_detail") or (lines[-1] if lines else result["outcome"])
        records.append((dict(id=f"{name}-{key}", label=key, scene=result["source"], group=group,
                             run=title, outcome=result["outcome"], reason=reason, frames=len(frames),
                             orientation=score.get("local_y_up_cos"), gap=score.get("case_bottom_to_tray_m"),
                             manually_accepted=(result.get("adjudication") or {}).get("source") == "user_review"),
                        frames))

def strip(frame, sizes=None):
    images = []
    for camera in cameras:
        with Image.open(frame / f"{camera}.png") as raw:
            images.append(raw.convert("RGB"))
    if sizes is None:
        sizes = [image.size for image in images]
    if [image.size for image in images] != sizes:
        raise ValueError(f"Camera dimensions changed in {frame}")
    combined = Image.new("RGB", (sum(w for w, _ in sizes), max(h for _, h in sizes)))
    offset = 0
    for image in images:
        combined.paste(image, (offset, 0))
        offset += image.width
    return combined, sizes

def encode(pair):
    record, frames = pair
    if not frames:
        return record
    base = site / "clips" / record["id"]
    if all(base.with_suffix(suffix).is_file() for suffix in (".mp4", ".start.jpg", ".end.jpg")):
        return record
    first, sizes = strip(frames[0])
    first.save(base.with_suffix(".start.jpg"), quality=83, optimize=True)
    strip(frames[-1], sizes)[0].save(base.with_suffix(".end.jpg"), quality=85, optimize=True)
    width, height = first.size
    video = base.with_suffix(".mp4")
    command = [get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
               "-i", "pipe:0", "-threads", "1", "-vcodec", "libx264", "-preset", "veryfast",
               "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        process.stdin.write(first.tobytes())
        for frame in frames[1:]:
            process.stdin.write(strip(frame, sizes)[0].tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg could not encode {video}")
    if video.stat().st_size <= 0:
        raise RuntimeError(f"Empty video for {record['id']}")
    print(record["id"], len(frames), flush=True)
    return record

with ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(encode, records))
(site / "review.json").write_text(json.dumps({"playback_fps": fps, "excluded": excluded,
                                               "records": results}, indent=2)+"\n")
recorded = [entry for entry in results if entry["frames"]]
startup = [entry for entry in results if not entry["frames"]]
production = [entry for entry in recorded if entry["group"] == "batch"]
counts = Counter(entry["outcome"] for entry in production)
assert len(recorded) == len(list((site/"clips").glob("*.mp4")))
batch_report = json.loads(Path("artifacts/chargeearphone-collection-earphone-y02-h20/summary.json").read_text())
approved = sum(entry["manually_accepted"] for entry in production)
pruned = len(batch_report.get("curation", {}).get("removed", []))
if pruned:
    overview = (f"{counts['success']} successful collection attempts, including {approved} accepted by manual review. "
                f"{pruned} unsuccessful collection attempts were removed.")
else:
    overview = (f"{len(production)} recorded attempts, with {counts['success']} successes, "
                f"{counts['independent_check_failed']} evaluator rejections and "
                f"{counts['needs_agent']} controller checkpoints. "
                f"{excluded['batch']} blocked attempts are excluded.")

def card(entry):
    outcome = entry["outcome"]
    outcome_label = {"success": "Successful", "independent_check_failed": "Evaluator rejected",
                     "needs_agent": "Controller checkpoint"}.get(outcome, outcome)
    if entry["manually_accepted"]:
        outcome_label = "Successful · reviewed"
    tag = escape(entry["id"])
    meta = f'{entry["frames"]} frames · {entry["frames"]/fps:.1f} s playback'
    note = escape(entry["reason"])
    if entry["orientation"] is not None and entry["gap"] is not None:
        note = f'Placement upright cosine {entry["orientation"]:.3f} · tray gap {entry["gap"]*1000:+.1f} mm'
    return f"""
<article data-scene="{escape(entry['scene'])}" data-outcome="{escape(outcome)}" data-group="{entry['group']}">
  <header><h2>Scene {escape(entry['scene'])} <span>· {escape(entry['label'])}</span></h2>
  <span class="badge {escape(outcome)}">{escape(outcome_label)}</span></header>
  <div class="views"><span>Front</span><span>Left wrist</span><span>Right wrist</span></div>
  <video controls playsinline preload="none" poster="clips/{tag}.end.jpg" aria-label="Scene {escape(entry['scene'])}, {escape(outcome_label)}"><source src="clips/{tag}.mp4" type="video/mp4"></video>
  <div class="meta">{escape(entry['run'])} · {meta} <a href="clips/{tag}.start.jpg">Initial frame</a></div>
  <p>{note}</p>
</article>"""

row_html = "".join(f"<tr><td>{escape(e['label'])}</td><td>{escape(e['scene'])}</td><td>{escape(e['reason'])}</td></tr>" for e in startup)
startup_section = ""
if startup:
    startup_section = (f"<details><summary>{len(startup)} attempts with no camera frames</summary>"
                       "<table><thead><tr><th>Attempt</th><th>Scene</th><th>Launcher result</th></tr>"
                       f"</thead><tbody>{row_html}</tbody></table></details>")
scene_html = ""
for scene in ("074", "115", "135", "199"):
    subset = Counter(e["outcome"] for e in production if e["scene"] == scene)
    scene_html += (f"<tr><td>{scene}</td><td>{subset['success']}</td>"
                   f"<td>{subset['independent_check_failed']}</td><td>{subset['needs_agent']}</td></tr>")
page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ChargeEarphone H20 rollout review</title>
<style>
:root{color-scheme:dark;background:#13181d;color:#edf1f4;font:16px system-ui,sans-serif}
body{margin:0 auto;padding:32px 24px 50px;max-width:1480px} h1{font-size:2rem;margin:0 0 8px} p{line-height:1.5}
a{color:#a4d3f9} .intro,.meta,.views,h2 span{color:#bfc8d2}
summary{cursor:pointer} details{margin:18px 0 26px}
table{border-collapse:collapse;margin-top:12px;text-align:left}
th,td{padding:8px 12px;border-bottom:1px solid #37424d}
nav{display:flex;flex-wrap:wrap;gap:16px;align-items:center;margin:22px 0}
label{display:flex;gap:8px;align-items:center} select{font:inherit;padding:7px;border-radius:5px;background:#232c34}
main{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr))}
article{background:#222a32;border:1px solid #37424d;border-radius:10px;padding:12px;min-width:0}
article header{display:flex;gap:8px;align-items:center;justify-content:space-between;margin-bottom:8px}
h2{margin:0;font-size:1.1rem}.badge{font-size:.81rem;padding:4px 6px;border-radius:5px;white-space:nowrap}
.success{background:#28483b;color:#c1eed4}.independent_check_failed{background:#5d392c;color:#ffd7c5}.needs_agent{background:#494b2f;color:#f2ecbd}
video{display:block;width:100%;aspect-ratio:4/1;background:#101418}.views{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;font-size:.82rem;margin-bottom:4px}
.meta{margin-top:8px;font-size:.82rem}.meta a{margin-left:8px} article p{margin:6px 0 0;font-size:.85rem}
</style>
<h1>ChargeEarphone · H20 batch earphone-y02-h20</h1>
<p class="intro">__OVERVIEW__</p>
<details><summary>Collection outcomes by scene</summary>
<table><thead><tr><th>Scene</th><th>Successful</th><th>Evaluator rejected</th><th>Controller checkpoint</th></tr></thead><tbody>__SCENES__</tbody></table>
</details>
<nav aria-label="Filter rollouts">
<label>Scene <select id="scene"><option value="">All</option><option>074</option><option>115</option><option>135</option><option>199</option></select></label>
<label>Outcome <select id="outcome"><option value="">All</option><option value="success">Successful</option><option value="independent_check_failed">Evaluator rejected</option><option value="needs_agent">Controller checkpoint</option></select></label>
<span id="shown" role="status"></span>
</nav>
<p class="intro">Playback uses 8 recorded frames per second. These clips compress time and do not represent wall-clock duration. The poster shows the final recorded frame.</p>
<main>__CARDS__</main>
__STARTUP_SECTION__
<p><a href="review.json">Export the rollout index as JSON</a></p>
<script>
const keys=['scene','outcome'];
const widgets=keys.map(key=>document.getElementById(key));
const cards=[...document.querySelectorAll('article')];
function filter() {
  let shown=0;
  for(const card of cards) {
    card.hidden=keys.some((key,i)=>widgets[i].value && widgets[i].value!==card.dataset[key]);
    if(!card.hidden) shown++;
    else card.querySelector('video').pause();
  }
  document.getElementById('shown').textContent=shown+' clips';
}
for(const widget of widgets) widget.addEventListener('change',filter);
filter();
</script></html>"""
(site / "index.html").write_text(page.replace("__CARDS__", "".join(map(card, recorded)))
    .replace("__SCENES__", scene_html).replace("__STARTUP_SECTION__", startup_section)
    .replace("__OVERVIEW__", escape(overview)), encoding="utf-8")
print(f"{len(recorded)} clips, {len(startup)} startup reports, excluded {dict(excluded)}")
