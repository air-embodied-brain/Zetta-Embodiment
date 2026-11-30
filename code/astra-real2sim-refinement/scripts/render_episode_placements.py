"""Infer episode-specific reset placements, then solve and render ten rollouts.

The geometry/materials/cameras/physics are held fixed. Only first-frame evidence
is used to fit the rack transform and independently identify the two label slots.
No future object pose is prescribed to the simulator.
"""
import argparse
import copy
import json
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import av
import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from modeling_agent.refinement.data import read_episodes, frames, sha_file, VIEWS
from modeling_agent.refinement.evaluation import Video, renderer_for, render_view
from modeling_agent.refinement.observations import color_masks, geom_ids, world_points
from modeling_agent.refinement.runtime import Simulator, project
from modeling_agent.refinement.scene import compile_scene, digest
from modeling_agent.storage import atomic_json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/pickup_refinement_30_v5_active'
BASE = '25a412918da78ce582ef6567002ddeab2e099167375621e50ee6acec6b2d7eb3'
OUT = ROOT / 'reports/pickup_episode_placement_10'
START = '2026-09-17T13:35:51.692585+08:00'
RACK = 'yellow_test_tube_rack'
GREEN = 'green_labelled_tube'
PINK = 'pink_labelled_target_tube'
REAR = ['other_test_tube_0', 'other_test_tube_1', 'other_test_tube_3', 'other_test_tube_2']
SLOTS = np.linspace(-.09, .09, 6)
# Independently inspected real front first frames, one-based left-to-right.
MANUAL_GREEN = [1, 1, 1, 1, 1, 2, 2, 2, 3, 3]
MANUAL_PINK = [4, 6, 5, 4, 3, 6, 5, 4, 6, 5]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def inputs():
    return read_episodes(read(RUN / 'config.json')['dataset'], list(range(10)))


def rotation(pose):
    return Rotation.from_quat(pose['quaternion_wxyz'], scalar_first=True)


def summary(mask):
    y, x = np.nonzero(mask)
    if len(x) < 4:
        return None
    return np.array([x.mean(), y.mean(), x.min(), y.min(), x.max(), y.max()])


def initial_images(eid):
    return {v: np.load(RUN / 'observations' / f'episode_{eid:06d}' /
                       f'{v}_observations.npz')['initial_rgb'] for v in VIEWS}


def observations(rgb):
    pink, rack = color_masks(rgb)
    rs = summary(rack)
    assert rs is not None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    green = ((hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 85) &
             (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 50))
    yy, xx = np.indices(green.shape)
    region = ((xx >= rs[2] - 15) & (xx <= rs[4] + 15) &
              (yy >= max(0, rs[3] - 100)) & (yy < rs[3] - 5))
    green &= region
    count, labels, stats, _ = cv2.connectedComponentsWithStats(green.astype('uint8'), 8)
    if count > 1:
        green = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return {RACK: rack, GREEN: green, PINK: pink & region}


def reset_pose(sim, name, pose):
    bid = sim.model.body(name).id
    j = int(sim.model.body_jntadr[bid])
    if j >= 0 and sim.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        a = int(sim.model.jnt_qposadr[j])
        sim.data.qpos[a:a+7] = [*pose['position'], *pose['quaternion_wxyz']]
    else:
        sim.model.body_pos[bid] = pose['position']
        sim.model.body_quat[bid] = pose['quaternion_wxyz']


def cameras(sim):
    return {v: (sim.data.cam_xpos[sim.model.camera(v + '_cam').id].copy(),
                sim.data.cam_xmat[sim.model.camera(v + '_cam').id].reshape(3, 3).copy(),
                float(sim.model.cam_fovy[sim.model.camera(v + '_cam').id])) for v in VIEWS}


def fit_rack(sim, renderer, option, real_masks, refpose):
    """Fit a distinct planar rack pose per episode against all three real masks."""
    camera = cameras(sim)
    scope = {'geom_prefix': 'v_rack_'}
    ids = geom_ids(sim.model, scope)
    points = world_points(sim, scope)
    origin = np.array(refpose['position'])
    base_r = rotation(refpose)
    relative = points - origin
    weights = {'front': 2., 'left': .6, 'right': 1.}
    targets = {v: summary(real_masks[v][RACK])[2:] for v in VIEWS}

    def pose(x):
        return {'position': (origin + [x[0], x[1], 0]).tolist(),
                'quaternion_wxyz': (Rotation.from_euler('z', x[2]) * base_r).as_quat(scalar_first=True).tolist()}

    def residual(x):
        pp = Rotation.from_euler('z', x[2]).apply(relative) + origin + [x[0], x[1], 0]
        errors = []
        for v in VIEWS:
            uv, _ = project(pp, *camera[v])
            errors.extend((np.r_[uv.min(axis=0), uv.max(axis=0)] - targets[v]) * weights[v])
        return errors

    lower = np.array([-.02, -.02, -.15]); upper = -lower
    x0 = least_squares(residual, np.zeros(3), bounds=(lower, upper),
                       loss='soft_l1', f_scale=3, max_nfev=100).x
    real_dist = {v: cv2.distanceTransform((~real_masks[v][RACK]).astype('uint8'), cv2.DIST_L2, 3) for v in VIEWS}

    def score(x, details=False):
        reset_pose(sim, RACK, pose(x)); mujoco.mj_forward(sim.model, sim.data)
        loss = 0.; detail = {}
        renderer.enable_segmentation_rendering()
        for v in VIEWS:
            renderer.update_scene(sim.data, camera=v + '_cam', scene_option=option)
            seg = renderer.render()
            mask = np.isin(seg[:, :, 0], ids) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            real = real_masks[v][RACK]
            iou = float((mask & real).sum() / max(1, (mask | real).sum()))
            dist = cv2.distanceTransform((~mask).astype('uint8'), cv2.DIST_L2, 3)
            chamfer = float(real_dist[v][mask].mean() + dist[real].mean())
            loss += weights[v] * (2 * (1 - iou) + .15 * chamfer)
            detail[v] = {'iou': iou, 'symmetric_distance_px': chamfer}
        renderer.disable_segmentation_rendering()
        return (loss, detail) if details else loss

    baseline = score(np.zeros(3), True)
    x = min([np.zeros(3), x0], key=score).copy(); best = score(x)
    for step in [(0.003, .03), (.0015, .015), (.00075, .0075), (.0003, .003)]:
        for _ in range(2):
            improved = False
            for axis, amount in enumerate([step[0], step[0], step[1]]):
                for direction in [-1, 1]:
                    candidate = x.copy(); candidate[axis] += direction * amount
                    if np.any(candidate < lower) or np.any(candidate > upper):
                        continue
                    value = score(candidate)
                    if value < best - 1e-7:
                        x, best, improved = candidate, value, True
            if not improved:
                break
    final = score(x, True)
    return pose(x), {'delta_xy_yaw': x.tolist(), 'before': baseline[1], 'after': final[1],
                     'objective_before': baseline[0], 'objective_after': final[0],
                     'method': 'three-view first-frame rack masks; fixed geometry and cameras; planar rigid transform'}


def place_labels(sim, pose, obs, eid):
    camera = cameras(sim); result = {}; evidence = {}
    r = rotation(pose); p = np.array(pose['position'])
    slot_points = r.apply(np.c_[SLOTS, np.zeros(6), np.full(6, .011)]) + p
    for name, geom, audited_slot in [(GREEN, 'v_green_external_band', MANUAL_GREEN[eid]),
                                      (PINK, 'v_pink_external_band', MANUAL_PINK[eid])]:
        h = sim.model.geom_pos[sim.model.geom(geom).id, 2]
        uv = {v: project(slot_points + [0, 0, h], *camera[v])[0] for v in VIEWS}
        real = {v: summary(obs[v][name]) for v in VIEWS}
        assert real['front'] is not None, (eid, name, 'no label evidence')
        # Lateral front position is a stable discrete-slot cue. Side views are
        # reported separately to reveal camera/shape or tilt residuals.
        distances = np.abs(uv['front'][:, 0] - real['front'][0])
        slot = int(np.argmin(distances))
        assert slot + 1 == audited_slot, (eid, name, distances.tolist(), audited_slot)
        result[name] = {'position': slot_points[slot].tolist(), 'quaternion_wxyz': [1, 0, 0, 0]}
        evidence[name] = {'slot_left_to_right_one_based': slot + 1,
                          'rack_local_position_m': [float(SLOTS[slot]), 0, .011],
                          'front_slot_distance_px': distances.tolist(),
                          'real_label_centers_px': {v: None if real[v] is None else real[v][:2].tolist() for v in VIEWS},
                          'predicted_label_centers_px': {v: uv[v][slot].tolist() for v in VIEWS},
                          'independent_real_image_slot_audit': audited_slot,
                          'orientation_prior': 'upright at reset; no future pose injection'}
    assert evidence[GREEN]['slot_left_to_right_one_based'] != evidence[PINK]['slot_left_to_right_one_based']
    return result, evidence


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    base = read(RUN / 'revisions' / BASE / 'scene.json')
    scene = copy.deepcopy(base)
    model_path = RUN / 'revisions' / BASE / 'scene.xml'
    all_evidence = []
    for episode in inputs():
        eid = episode['index']; sim = Simulator(base, model_path)
        initial = read(RUN / 'observations' / f'episode_{eid:06d}' / 'initial_state.json')['poses']
        sim.reset(episode['state'][0], initial, episode_index=eid)
        rgb = initial_images(eid); obs = {v: observations(rgb[v]) for v in VIEWS}
        original_poses = {name: {'position': sim.data.xpos[sim.model.body(name).id].tolist(),
                                'quaternion_wxyz': sim.data.xquat[sim.model.body(name).id].tolist()} for name in [RACK, GREEN, PINK, *REAR]}
        renderer, option = renderer_for(sim)
        old_rgb = {v: render_view(renderer, option, sim, v, [[]])[0] for v in VIEWS}
        rack, diagnostic = fit_rack(sim, renderer, option, obs, original_poses[RACK])
        poses = copy.deepcopy(base['episode_initialization'][str(eid)]['poses'])
        oldrack = original_poses[RACK]; delta = rotation(rack) * rotation(oldrack).inv()
        poses[RACK] = rack
        for name in REAR:
            old = original_poses[name]
            poses[name] = {'position': (delta.apply(np.array(old['position']) - oldrack['position']) + rack['position']).tolist(),
                           'quaternion_wxyz': (delta * rotation(old)).as_quat(scalar_first=True).tolist()}
        label_poses, labels = place_labels(sim, rack, obs, eid)
        poses.update(label_poses)
        for name in [RACK, *REAR, GREEN, PINK]: reset_pose(sim, name, poses[name])
        mujoco.mj_forward(sim.model, sim.data)
        new_rgb = {v: render_view(renderer, option, sim, v, [[]])[0] for v in VIEWS}
        renderer.close()
        entry = {'episode': eid, 'source_frames': [0], 'rack_fit': diagnostic,
                 'labels': labels, 'poses': poses, 'old_poses': original_poses,
                 'rear_support_rule': 'rear tubes retain their individual measured peg-relative transforms and follow this episode rack pose',
                 'input_image_sha256': {v: sha_file(RUN / 'observations' / f'episode_{eid:06d}' / f'{v}_observations.npz') for v in VIEWS}}
        dest = OUT / 'calibration' / f'episode_{eid:06d}'; dest.mkdir(parents=True, exist_ok=True)
        atomic_json(dest / 'placement.json', entry)
        rows = []
        for title, ims in [('REAL frame 0', rgb), ('PREVIOUS fixed rack / heuristic slots', old_rgb), ('NEW episode rack / observed slots', new_rgb)]:
            row = np.concatenate([ims[v] for v in VIEWS], axis=1)
            cv2.rectangle(row, (0, 0), (959, 20), (10, 10, 10), -1)
            cv2.putText(row, f'ep {eid:02d} | {title} | front / left / right', (6, 15), 0, .43, (255, 255, 255), 1)
            rows.append(row)
        cv2.imwrite(str(dest / 'placement_comparison.jpg'), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR))
        scene['episode_initialization'][str(eid)] = {'source_frames': [0], 'evidence': str(dest / 'placement.json'), 'poses': poses}
        all_evidence.append(entry)
        print('PLACEMENT', eid, 'green', labels[GREEN]['slot_left_to_right_one_based'], 'pink', labels[PINK]['slot_left_to_right_one_based'],
              'rack_loss', round(diagnostic['objective_before'], 4), round(diagnostic['objective_after'], 4), flush=True)
    assert scene['links'] == base['links']
    assert {k:v for k,v in scene.items() if k != 'episode_initialization'} == {k:v for k,v in base.items() if k != 'episode_initialization'}
    compile_scene(scene, OUT / 'scene')
    atomic_json(OUT / 'placements.json', {'base_revision': BASE, 'revision': digest(scene), 'episodes': all_evidence,
        'geometry_unchanged': True, 'rear_diameters_mm': [13,13,16.2,15], 'calibration_frames': [0],
        'limitations': 'First-frame image-based pose estimates with fixed approximate cameras/geometry. Rear peg assignments retained where no relocation is visible. These are development episodes, not pose ground truth.'})
    print('PLACEMENTS_READY', digest(scene), flush=True)


def replay(eid):
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(eid % 2)
    scene = read(OUT / 'scene/scene.json')
    e = next(e for e in inputs() if e['index'] == eid)
    sim = Simulator(scene, OUT / 'scene/scene.xml')
    initial = read(RUN / 'observations' / f'episode_{eid:06d}' / 'initial_state.json')['poses']
    dest = OUT / 'rollouts' / f'episode_{eid:06d}'
    rollout, physics = sim.rollout(e, dest, initial)
    assert physics['object_pose_reset_only'] and not physics['warnings']
    assert physics['actuator_force_within_limits']
    renderer, option = renderer_for(sim)
    readers = {v: iter(frames(e, v)) for v in VIEWS}
    video_dir = OUT / 'videos'; video_dir.mkdir(exist_ok=True)
    path = video_dir / f'episode_{eid:06d}_real_mujoco.mp4'
    writer = Video(path, 960, 528, e['fps'])
    selected = []
    try:
        for i in range(e['length']):
            sim.data.qpos[:] = rollout['qpos'][i]; sim.data.qvel[:] = rollout['qvel'][i]
            mujoco.mj_forward(sim.model, sim.data)
            real = []; rendered = []
            for v in VIEWS:
                j, rgb = next(readers[v]); assert j == i
                renderer.update_scene(sim.data, camera=v + '_cam', scene_option=option)
                real.append(rgb); rendered.append(renderer.render().copy())
            rows = []
            for panels, title in [(real, 'REAL'), (rendered, 'MUJOCO action replay; episode-specific reset')]:
                header = np.full((24,960,3), 10, dtype=np.uint8)
                cv2.putText(header, f'{title} | ep {eid:02d} | frame {i:03d} | {e["time"][i]:.3f}s | front / left / right', (6,17), 0,.41,(255,255,255),1,cv2.LINE_AA)
                rows.extend([header, np.concatenate(panels, axis=1)])
            combined = np.concatenate(rows)
            writer.write(combined)
            if i in {0, e['length']//2, e['length']-1}: selected.append(combined)
    finally:
        writer.close(); renderer.close()
    with av.open(str(path)) as container:
        decoded = sum(1 for _ in container.decode(video=0))
    assert decoded == e['length']
    cv2.imwrite(str(video_dir / f'episode_{eid:06d}_contact_sheet.jpg'), cv2.cvtColor(np.concatenate(selected, axis=1), cv2.COLOR_RGB2BGR))
    record = {'episode': eid, 'frames': decoded, 'fps': e['fps'], 'rows':['real','mujoco'], 'columns': list(VIEWS),
              'width': 960, 'height':528, 'scene_revision': digest(scene), 'video_sha256': sha_file(path),
              'rollout_sha256': sha_file(dest / 'rollout.npz'), 'placement_sha256': sha_file(OUT / 'calibration' / f'episode_{eid:06d}' / 'placement.json'),
              'physics':physics, 'alignment': 'Identical dataset frame index/timestamp in each column; state from a fresh action-driven physics rollout; episode-specific reset only.'}
    atomic_json(video_dir / f'episode_{eid:06d}_manifest.json', record)
    print('VIDEO_VERIFIED', eid, decoded, 'penetration_mm', physics['max_contact_penetration_m'] * 1000, flush=True)
    return record


def package():
    dest = ROOT / 'deliverables/pickup_10_episode_placements'
    if (dest / 'placements.json').exists():
        assert read(dest / 'placements.json')['revision'] == read(OUT / 'placements.json')['revision']
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(OUT / 'videos', dest / 'videos', dirs_exist_ok=True)
    shutil.copytree(OUT / 'calibration', dest / 'calibration', dirs_exist_ok=True)
    shutil.copy2(OUT / 'placements.json', dest / 'placements.json')
    shutil.copy2(Path(__file__), dest / 'render_episode_placements.py')
    records = [read(dest / 'videos' / f'episode_{i:06d}_manifest.json') for i in range(10)]
    evidence = read(OUT / 'placements.json')
    residuals = {}
    for name in [GREEN, PINK]:
        errors = np.array([np.array(e['labels'][name]['predicted_label_centers_px']['front']) -
                           e['labels'][name]['real_label_centers_px']['front'] for e in evidence['episodes']])
        residuals[name] = {'mean_absolute_xy_error_px': np.abs(errors).mean(axis=0).tolist(),
                           'max_absolute_xy_error_px': np.abs(errors).max(axis=0).tolist()}
    atomic_json(dest / 'placement_residuals.json', residuals)
    if (OUT / 'model_verification.json').exists():
        shutil.copy2(OUT / 'model_verification.json', dest / 'model_verification.json')
    rows = []
    cards = []
    for i, rec in enumerate(records):
        e = evidence['episodes'][i]
        g = e['labels'][GREEN]['slot_left_to_right_one_based']
        p = e['labels'][PINK]['slot_left_to_right_one_based']
        rows.append(f'| {i:02d} | {g} | {p} | {rec["frames"]} | {rec["physics"]["max_contact_penetration_m"]*1000:.3f} |')
        cards.append(f'<article><h2>Episode {i:02d} · green slot {g} · pink slot {p}</h2><video controls preload="metadata" src="videos/episode_{i:06d}_real_mujoco.mp4"></video></article>')
    report = '''# ten real / mujoco comparison videos

Rear tubes from front-view left to right: **13 / 13 / 16.2 / 15 mm**. Shared geometry, blue appearance, mass, contact parameters, lighting, cameras and controller are unchanged from the supplied scene package.

Each video has real footage on top and MuJoCo below; columns are front / left / right. Headers are outside the images. Every source timestamp is matched without time warp. All simulation frames come from freshly solved recorded actions after an episode-specific reset; future object poses are never injected.

The old scene replaced per-episode rack estimates with one fixed rack transform and guessed the green slot from the pink slot. This delivery fits each rack's planar transform to its own three real first-frame masks, identifies the two labels independently and checks the front-image slot assignments. Rear tubes keep their individual peg-relative transforms and move with that episode's rack. No rear peg reassignment was visible in these ten first frames.

Slot numbers are one-based, left-to-right in the front view. This dataset's first ten complete episodes have IDs 0–9.

| episode | green slot | pink slot | frames | max contact penetration (mm) |
|---|---:|---:|---:|---:|
''' + '\n'.join(rows) + '''

These are image-based initial pose estimates with approximate fixed geometry and camera calibration, not measured 3D pose ground truth. Upright colored tubes at reset and rear peg-relative transforms remain priors. Rack-mask fitting cannot resolve all transparent-surface ambiguity. New reset conditions require fresh physics review; standalone rendering/finite dynamics do not certify sim-to-real physical equivalence. Previous gate verdicts remain unchanged and are not claimed as passed by this delivery.

Slot identity is checked separately from subpixel pose accuracy. With the original assets held fixed, the green label's mean front-view center residual is about1.36 px horizontally and9.66 px vertically; the pink label's is about3.62/0.38 px. These appearance/tilt residuals are retained rather than shifting a tube off its physical support to force label alignment. See placement_residuals.json. Geometry/camera invariant checks and additional episode1 contact diagnosis are in model_verification.json when present.

Source actions are next-state proxies in this dataset. All ten episodes are development data. No trained VLA has been evaluated.

Open index.html locally, or play the ten MP4 files in videos/. The calibration/ folder contains real / previous / corrected first-frame comparisons and exact per-episode world poses. placements.json identifies the base scene and resulting revision. Full corrected scene, solver rollouts, inputs and scripts remain on the server under /home/user/gkj/astra_modeling_agent/reports/pickup_episode_placement_10.
'''
    (dest / 'readme.md').write_text(report, encoding='utf-8')
    (dest / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PickUpTestTube · 10 episode comparisons</title><style>body{background:#111;color:#eee;font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px}video{width:100%;background:#000}article{margin:32px 0}h2{font-size:18px}p{color:#bbb}</style><h1>PickUpTestTube · real / MuJoCo</h1><p>13 / 13 / 16.2 / 15 mm · episode-specific rack and tube slots · top real / bottom MuJoCo · front / left / right</p>' + ''.join(cards), encoding='utf-8')
    summary = {'base_revision':BASE, 'revision':evidence['revision'], 'episodes':records,
               'all_finite_no_warnings':all(not r['physics']['warnings'] for r in records),
               'all_actuator_limits_passed':all(r['physics']['actuator_force_within_limits'] for r in records),
               'total_frames':sum(r['frames'] for r in records), 'objects_reset_only':True,
               'automatic_gate_recomputed':False, 'geometry_and_cameras_unchanged':True,
               'completed_at':datetime.now().astimezone().isoformat()}
    atomic_json(dest / 'validation.json', summary)
    atomic_json(OUT / 'validation.json', summary)
    elapsed = (datetime.now().astimezone() - datetime.fromisoformat(START)).total_seconds()/60
    progress = '\n- Started '+START+'; completed '+summary['completed_at']+f'; elapsed {elapsed:.1f} min. Fitted first-frame rack poses and independently audited green/pink slots for episodes0-9 with fixed13/13/16.2/15 mm scene assets. Recomputed all10 action rollouts, verified every encoded frame and saved synchronized3-view real/MuJoCo videos plus before/after calibration and manifests. Total frames '+str(summary['total_frames'])+'. No numerical warnings or actuator-limit violations; contact penetrations and remaining label projection residuals reported without claiming physical gate acceptance. Full source/results retained remotely.\n'
    (dest / 'task_progress.md').write_text('# task progress\n'+progress,encoding='utf-8')
    with (ROOT / 'task_progress.md').open('a',encoding='utf-8') as f:f.write(progress)
    manifest = {'files':[{'path':str(f.relative_to(dest)), 'bytes':f.stat().st_size, 'sha256':sha_file(f)} for f in sorted(dest.rglob('*')) if f.is_file() and f != dest / 'manifest.json']}
    atomic_json(dest / 'manifest.json',manifest)
    archive = dest.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.rglob('*')):
            if f.is_file():z.write(f, str(Path(dest.name) / f.relative_to(dest)))
    atomic_json(OUT / 'delivery_receipt.json', {'archive':str(archive), 'bytes':archive.stat().st_size, 'sha256':sha_file(archive)})
    print('TEN_VIDEOS_READY', archive, archive.stat().st_size, sha_file(archive),flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['fit','replay','replay-all','package']); p.add_argument('--episode', type=int)
    a = p.parse_args()
    if a.mode == 'fit': fit()
    elif a.mode == 'replay': replay(a.episode)
    elif a.mode == 'package': package()
    else:
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(replay, range(10)))
        package()


if __name__ == '__main__':
    main()
