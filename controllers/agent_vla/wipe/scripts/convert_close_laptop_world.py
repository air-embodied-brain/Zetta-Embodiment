"""Export a provisional CAD-mounted real trajectory into the simulation world.

R5-to-native-base Rx(pi) is an explicit mounting assumption, not a measured
real-to-simulation registration. Original object coordinates are retained.
"""
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'real_rollouts/close_computer/CloseLaptop-episode009-foundationpose-20261023'
SCENE = ROOT / 'runs/pi05_fresh_test_20261023/episode_000000/model.xml'
OUT = ROOT / 'runs/pi05_fresh_test_20261023/real_pose_world_provisional'


def mul(a, b):
    return [[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def transform(element):
    x, y, z = map(float, element.get('pos', '0 0 0').split())
    w, a, b, c = map(float, element.get('quat', '1 0 0 0').split())
    n = math.sqrt(w*w+a*a+b*b+c*c)
    w, a, b, c = [v/n for v in (w, a, b, c)]
    return [[1-2*(b*b+c*c), 2*(a*b-c*w), 2*(a*c+b*w), x],
            [2*(a*b+c*w), 1-2*(a*a+c*c), 2*(b*c-a*w), y],
            [2*(a*c-b*w), 2*(b*c+a*w), 1-2*(a*a+b*b), z], [0, 0, 0, 1]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(SCENE)
    lift = tree.find(".//body[@name='lift_1']")
    mounting = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
    count = 0
    with (OUT/'trajectory.jsonl').open('w') as js, (OUT/'pose6d.csv').open('w', newline='') as cs:
        writer = csv.writer(cs)
        writer.writerow(['frame_index', 'host_monotonic_ns', 'source_base', 'valid', 'x_m', 'y_m', 'z_m', 'roll_rad', 'pitch_rad', 'yaw_rad'])
        for line in (SOURCE/'aligned/frames.jsonl').open():
            frame = json.loads(line)
            # Use the body sample actually used for the selected camera conversion.
            # Exact conversion-time samples are resolved below from raw state records.
            for obj in frame['objects']:
                poses = {}
                camera = obj.get('selected_camera') or 'head'
                stamp = frame['cameras'][camera]['state_sample_ns_used_for_base_conversion']['body']
                body = BODY_SAMPLES[stamp]
                height = body['height'] * .01
                world_lift = transform(lift)
                world_lift[2][3] += height
                for arm in ('left', 'right'):
                    key = arm+'_r5_base_link'
                    world_base = mul(mul(world_lift, transform(lift.find("body[@name='%s_base_link']" % arm))), mounting)
                    source = (obj.get('base_poses') or {}).get(key)
                    matrix = mul(world_base, source['matrix']) if source and source.get('matrix') else None
                    pose = None
                    if matrix:
                        r = matrix
                        pose = [r[i][3] for i in range(3)] + [math.atan2(r[2][1], r[2][2]), math.atan2(-r[2][0], math.hypot(r[0][0], r[1][0])), math.atan2(r[1][0], r[0][0])]
                        if arm == 'right':
                            count += 1
                    poses[key] = dict(matrix=matrix, pose6d_m_rad=pose, world_from_source_base=world_base)
                    writer.writerow([frame['frame_index'], frame['source']['host_monotonic_ns'], key, bool(matrix)] + (pose or ['']*6))
                js.write(json.dumps(dict(frame_index=frame['frame_index'], source=frame['source'], asset_id=obj['asset_id'], valid=obj['valid'], frame_id='simulation_world_provisional', body_sample_ns=stamp, lift_m=height, world_poses_by_source=poses))+'\n')
    metadata = dict(status='provisional_CAD_mounting_not_measured_registration', source=str(SOURCE), scene=str(SCENE), valid_frames=count,
                    formula='T_world_object = T_world_lift(height) @ T_lift_native_base @ Rx(pi) @ T_r5_base_object',
                    assumptions=['R5 base and native base origins coincide; native_from_R5 = Rx(pi).', 'Lift SDK height * 0.01 is meters (provisional scene convention).', 'Chassis fixed at simulation world origin; no measured chassis trajectory.', 'Each arm produces a separate estimate; no averaging or gap filling.'],
                    object_frame='Original real laptop canonical frame retained; not the simulated hinge-origin body frame.',
                    units='m/rad', rotation='Rz(yaw) @ Ry(pitch) @ Rx(roll)')
    (OUT/'provenance.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2))


BODY_SAMPLES = {}
if __name__ == '__main__':
    for line in (SOURCE/'aligned/frames.jsonl').open():
        sample = json.loads(line)['feedback_at_anchor']['body']['sample']
        BODY_SAMPLES[sample['sample_monotonic_ns']] = sample
    for line in (SOURCE/'raw/states.jsonl').open():
        record = json.loads(line)
        # Raw structure is traversed so nested body samples retain their original stamps.
        def visit(value):
            if isinstance(value, dict):
                if 'height' in value and 'sample_monotonic_ns' in value:
                    BODY_SAMPLES[value['sample_monotonic_ns']] = value
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
        visit(record)
    main()
