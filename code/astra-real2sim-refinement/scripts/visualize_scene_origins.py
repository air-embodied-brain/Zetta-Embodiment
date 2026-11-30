"""Run with Blender Python (pxr available); generate measured USD XY schematics."""
from pathlib import Path
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
SCENES = [
    ('Room', 'assets/room_edited.usdc', '/World/Room/desk', '/World/Room/floor'),
    ('Pen task', 'runs/pen-episode000-physical-test/body-filter-lift-lock-tracked-full-no-gripper-pads/artifacts/scene.usd', '/World/Bodies/table', '/World/Bodies/base_link'),
    ('Close-computer task', 'runs/close-computer-episode009-foundationpose/tasks/CloseComputerEpisode009FoundationPose/workspace/artifacts/scene.usd', '/World/Bodies/table', '/World/Bodies/base_link'),
    ('Water task', 'runs/water-episode001-physics-correction-v5/artifacts/scene.usd', '/World/Bodies/table', '/World/Bodies/base_link'),
]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="820" viewBox="0 0 1040 820">',
       '<rect width="1040" height="820" fill="#fafafa"/>',
       '<style>text{font-family:sans-serif;fill:#243041} .small{font-size:13px}</style>',
       '<text x="24" y="29" font-size="19">Scene origins — measured world XY footprints (top view)</text>',
       '<text x="24" y="51" class="small">Z points out of the page. Panels use different scales; rectangles are axis-aligned bounds.</text>']
for i, (title, filename, table_path, reference_path) in enumerate(SCENES):
    s = Usd.Stage.Open(str(ROOT / filename))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=False)
    table = cache.ComputeWorldBound(s.GetPrimAtPath(table_path)).ComputeAlignedBox()
    reference = cache.ComputeWorldBound(s.GetPrimAtPath(reference_path)).ComputeAlignedBox()
    for label, path in [('reference', reference_path)]:
        print(title, label, UsdGeom.Xformable(s.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    x0, y0 = 20 + (i % 2)*510, 70 + (i // 2)*370
    lo = [min(0, table.GetMin()[j], reference.GetMin()[j])-.25 for j in range(2)]
    hi = [max(.35, table.GetMax()[j], reference.GetMax()[j])+.25 for j in range(2)]
    scale = min(450/(hi[0]-lo[0]), 265/(hi[1]-lo[1]))
    def xy(x, y):
        return x0+25+(x-lo[0])*scale, y0+315-(y-lo[1])*scale
    svg.append(f'<rect x="{x0}" y="{y0}" width="490" height="350" rx="8" fill="white" stroke="#cbd5e1"/>')
    svg.append(f'<text x="{x0+16}" y="{y0+25}" font-size="17">{title}</text>')
    for box, color, label in [(reference, '#e2e8f0', 'Floor' if i == 0 else 'Robot bounds'), (table, '#e8c998', 'Table')]:
        a, b = box.GetMin(), box.GetMax()
        x, y = xy(a[0], b[1])
        svg.append(f'<rect x="{x}" y="{y}" width="{(b[0]-a[0])*scale}" height="{(b[1]-a[1])*scale}" fill="{color}" stroke="#64748b" fill-opacity="0.8"/>')
        tx, ty = xy((a[0]+b[0])/2, (a[1]+b[1])/2)
        svg.append(f'<text x="{tx}" y="{ty}" class="small" text-anchor="middle">{label}</text>')
    x, y = xy(0, 0)
    svg += [f'<circle cx="{x}" cy="{y}" r="5" fill="#111827"/>',
            f'<path d="M{x},{y} h40" stroke="#dc2626" stroke-width="3"/>',
            f'<path d="M{x},{y} v-40" stroke="#15803d" stroke-width="3"/>',
            f'<text x="{x+43}" y="{y+4}" class="small">+X</text>',
            f'<text x="{x+5}" y="{y-41}" class="small">+Y</text>',
            f'<text x="{x+7}" y="{y+18}" class="small">(0,0,0)</text>',
            f'<text x="{x0+16}" y="{y0+337}" class="small">Origin: {"near floor center" if i == 0 else "robot base_link frame"}</text>']
svg.append('</svg>')
out = ROOT / 'renders/scene_origins.svg'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text('\n'.join(svg))
print(out)
