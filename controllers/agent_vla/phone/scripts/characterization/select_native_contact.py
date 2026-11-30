"""Instrument the source replay to recover its first native PhysX contact point.

Uses the source's original replay algorithm without editing its artifacts.
"""
import argparse
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    source = a.artifacts.resolve()/'scripts/native_episode.py'
    output = a.output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    os.environ['WARP_CACHE_PATH'] = '/tmp/pickup-contact-warp'
    text = source.read_text()
    # Load the existing USD rather than rebuilding or exporting it.
    text = text.replace("if mode=='simulate':", 'if False:', 1)
    text = text.replace("evidence=A/'evidence/isaac'", f'evidence=Path({str(output.parent)!r})')
    marker = "    contactrows.append("
    insertion = f'''    if any('/laptop_' in path for path in paths) and any('/right_link17/' in path or '/right_link18/' in path for path in paths):
     target_path=next(path for path in paths if '/laptop_' in path)
     target_body=target_path.split('/')[-2]
     datum=data[h.contact_data_offset]
     point=np.asarray(datum.position,dtype=float)
     simview.update_articulations_kinematic()
     native=laptop._articulation_view._physics_view.get_link_transforms()[0].copy()
     pose=native[laptop._articulation_view.body_names.index(target_body)]
     local=Rotation.from_quat(pose[3:]).inv().apply(point-pose[:3])
     result=dict(schema_version='pickup.contact_target.v1',target_body=target_body,
                 finger_bodies=['right_link17','right_link18'],target_local_position_m=local.tolist(),
                 target_local_pose=dict(position_m=local.tolist(),quaternion_wxyz=[1.,0.,0.,0.]),
                 simulation_time_s=float(t),replay_frame_index=k,contact_world_position_m=point.tolist(),
                 colliders=paths,contact_data_count=int(h.num_contact_data),
                 selection='first native PhysX target/finger report, first contact datum',
                 source_artifacts={str(a.artifacts.resolve())!r},source_replay_script={str(source)!r})
     write(Path({str(output)!r}),result)
     print('CONTACT_TARGET',json.dumps(result),flush=True)
     app.close()
     sys.exit(0)
'''
    if marker not in text:
        raise ValueError('Unsupported source replay script')
    text = text.replace(marker, insertion+marker)
    text = text.replace('  bp=np.asarray(bp);', "  raise RuntimeError('No native target/finger contact found')\n  bp=np.asarray(bp);")
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), 'simulate']
    exec(compile(text, str(source), 'exec'), {'__file__': str(source), '__name__': '__main__'})


if __name__ == '__main__':
    main()
