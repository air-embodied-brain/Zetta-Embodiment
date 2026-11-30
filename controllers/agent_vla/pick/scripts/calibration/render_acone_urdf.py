"""Render AC one meshes and all link origins at URDF zero configuration."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/acone-matplotlib')
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import argparse
import zipfile
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--lift', action='store_true', help='Render original LIFT archive instead of AC one')
parser.add_argument('--head-detail', action='store_true', help='LIFT links 4,5,8,9 only, with a tight view')
args = parser.parse_args()
if args.head_detail:
    args.lift = True
ROOT = Path('/opt/external/ARX_Model/AC one/URDF/extracted/acone')
OUT = Path('outputs/acone_urdf_views')
title = 'AC one original URDF'
urdf_path = ROOT / 'urdf/acone.urdf'
if args.lift:
    ROOT = Path('/tmp/arx_lift_urdf')
    with zipfile.ZipFile('/opt/external/ARX_Model/LIFT/lift_urdf.zip') as archive:
        archive.extractall(ROOT)
    urdf_path = ROOT / 'lift.urdf'
    OUT = Path('outputs/lift_urdf_views')
    title = 'LIFT original URDF'
OUT.mkdir(parents=True, exist_ok=True)
urdf = ET.parse(urdf_path).getroot()


def origin(element):
    t = np.eye(4)
    if element is not None:
        t[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        r, p, y = np.fromstring(element.get('rpy', '0 0 0'), sep=' ')
        t[:3, :3] = trimesh.transformations.euler_matrix(r, p, y)[:3, :3]
    return t


poses = {'base_link': np.eye(4)}
joints = urdf.findall('joint')
while len(poses) < len(urdf.findall('link')):
    previous = len(poses)
    for j in joints:
        parent, child = j.find('parent').get('link'), j.find('child').get('link')
        if parent in poses:
            poses[child] = poses[parent] @ origin(j.find('origin'))
    if len(poses) == previous:
        raise ValueError('Disconnected URDF tree')

geometry = []
for link in urdf.findall('link'):
    name = link.get('name')
    for visual in link.findall('visual'):
        mesh = visual.find('geometry/mesh')
        if mesh is None:
            continue
        path = ROOT / mesh.get('filename').removeprefix('package://acone/')
        if args.lift:
            path = ROOT / mesh.get('filename').removeprefix('../')
        obj = trimesh.load_mesh(path, process=False)
        vertices = obj.vertices * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
        t = poses[name] @ origin(visual.find('origin'))
        vertices = vertices @ t[:3, :3].T + t[:3, 3]
        faces = obj.faces
        # Limit dense CAD surfaces to keep static multi-view figures practical.
        stride = max(1, int(np.ceil(len(faces) / 16000)))
        geometry.append((name, vertices, faces[::stride]))

indices = {name: i for i, name in enumerate(poses)}
if args.head_detail:
    selected = {'lift_1', 'h_base_link', 'h_link1_1', 'h_link2_1'}
    geometry = [g for g in geometry if g[0] in selected]
    poses = {name: value for name, value in poses.items() if name in selected}
    joints = [j for j in joints if j.find('parent').get('link') in selected
              and j.find('child').get('link') in selected]
    OUT = Path('outputs/lift_head_detail')
    OUT.mkdir(parents=True, exist_ok=True)
    title = 'LIFT lift/head detail (links 4, 5, 8, 9)'

all_vertices = np.concatenate([v for _, v, _ in geometry])
if args.head_detail:
    # The lift mesh includes the entire mast; clip it to the selected origins' neighborhood.
    points = np.array([t[:3, 3] for t in poses.values()])
    crop_low, crop_high = points.min(0) - .12, points.max(0) + .12
    clipped = []
    for name, vertices, faces in geometry:
        triangles = vertices[faces]
        keep = ((triangles.max(1) >= crop_low) & (triangles.min(1) <= crop_high)).all(1)
        clipped.append((name, vertices, faces[keep]))
    geometry = clipped
    all_vertices = np.concatenate([v[f].reshape(-1, 3) for _, v, f in geometry if len(f)])
    all_vertices = np.clip(all_vertices, crop_low, crop_high)
low, high = all_vertices.min(0), all_vertices.max(0)
center = (low + high) / 2
radius = max(high-low) * .55
colors = lambda n: '#287bb5' if n.startswith('left') else '#df8232' if n.startswith('right') else '#89929a'
views = [('Perspective', 23, -55), ('Front (looking along -X)', 0, 0),
         ('Side (looking along -Y)', 0, -90), ('Top (looking along -Z)', 90, -90)]


def draw(ax, title, elev, azim):
    for name, vertices, faces in geometry:
        ax.add_collection3d(Poly3DCollection(vertices[faces], facecolor=colors(name),
                                            edgecolor='none', alpha=.22, rasterized=True))
    for j in joints:
        a = poses[j.find('parent').get('link')][:3, 3]
        b = poses[j.find('child').get('link')][:3, 3]
        ax.plot(*np.array([a, b]).T, color='#333333', linewidth=1)
    for name, t in poses.items():
        index = indices[name]
        p = t[:3, 3]
        ax.scatter(*p, color=colors(name), s=18, depthshade=False)
        ax.text(*p, f' {index}', fontsize=12 if args.head_detail else 8, color='black', zorder=20)
    for axis, color in enumerate(['red', 'green', 'blue']):
        v = np.eye(3)[axis] * .12
        if not args.head_detail:
            ax.quiver(0, 0, 0, *v, color=color, arrow_length_ratio=.15)
    ax.set(xlim=(center[0]-radius, center[0]+radius),
           ylim=(center[1]-radius, center[1]+radius), zlim=(center[2]-radius, center[2]+radius),
           xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)', title=title)
    ax.set_box_aspect([1, 1, 1])
    ax.set_proj_type('ortho')
    ax.view_init(elev=elev, azim=azim)
    if elev == 90:
        ax.set_zticks([])
        ax.set_zlabel('')
    elif elev == 0 and azim == 0:
        ax.set_xticks([])
        ax.set_xlabel('')
    elif elev == 0 and azim == -90:
        ax.set_yticks([])
        ax.set_ylabel('')


legend = '\n'.join(f'{indices[n]:2}: {n}' for n in poses)
fig = plt.figure(figsize=(18, 14))
for i, view in enumerate(views):
    draw(fig.add_subplot(2, 2, i+1, projection='3d'), *view)
subtitle = 'Arms hidden; numbered dots: link origins; coordinates in base_link (m)' if args.head_detail else 'Blue: left arm; orange: right arm; gray: body/head; numbered dots: link origins'
fig.suptitle(title + ' — all joint positions = 0\n' + subtitle, fontsize=16)
fig.subplots_adjust(right=.79, top=.91, hspace=.12, wspace=.05)
fig.text(.80, .76, legend, family='monospace', fontsize=10, va='top')
fig.savefig(OUT / 'all_views.png', dpi=170)
plt.close(fig)
for view in views:
    fig = plt.figure(figsize=(12, 9))
    draw(fig.add_subplot(111, projection='3d'), *view)
    fig.subplots_adjust(right=.76)
    fig.text(.77, .85, legend, family='monospace', fontsize=9, va='top')
    fig.savefig(OUT / (view[0].split(' ')[0].lower() + '.png'), dpi=170)
    plt.close(fig)
data = {n: {'index': indices[n], 'position_m': t[:3, 3].tolist(), 'T_base_from_link': t.tolist()}
        for n, t in poses.items()}
(OUT / 'link_poses.json').write_text(json.dumps(data, indent=2) + '\n')
lines = ['# ' + title + ': zero configuration', '',
         'All joint coordinates are zero (including lift displacement where present). Coordinates are relative to the URDF base_link, not the pickup MuJoCo world. Meshes are translucent; dots mark actual link-frame origins, not mesh centers. Red/green/blue arrows indicate base X/Y/Z. Dense mesh triangles are subsampled for visualization.', '',
         '![Four views](all_views.png)', '', '| Index | Link | X (m) | Y (m) | Z (m) |', '|---:|---|---:|---:|---:|']
for name, item in data.items():
    x,y,z = item['position_m']
    lines.append(f"| {item['index']} | {name} | {x:.7f} | {y:.7f} | {z:.7f} |")
lines += ['', 'Full transforms: [link_poses.json](link_poses.json).', '',
          'Individual views: [perspective](perspective.png), [front](front.png), [side](side.png), [top](top.png).']
(OUT / 'README.md').write_text('\n'.join(lines)+'\n')
print(f'Rendered {len(poses)} link origins and {len(geometry)} meshes into {OUT}')
