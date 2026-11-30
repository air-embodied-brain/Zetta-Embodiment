import contextlib
import io
import itertools
import json
from pathlib import Path
import runpy
import sys

import numpy as np

root = Path('/opt/zetta-rsr/code/rax/runtime')
dest = Path(__file__).parent
scorer = dest / 'verify_contact.py'
support = runpy.run_path(str(scorer))['upward_contact']
box = np.array(list(itertools.product((0, .04), repeat=3)))
upper = box + [.003, .008, .0402]
contact = support(upper, box)
assert contact and np.isclose(contact['gap_m'], .0002, rtol=.001) and contact['normal_z'] > .98, contact
assert support(upper + [0, 0, .004], box) is None
assert support(box + [.0402, 0, .021], box) is None
assert support(box + [0, 0, .0399], box) is None
assert support(box + [0, 0, -.0402], box) is None
print('Fixture PASS: elevated face support; reject separated, lateral, intersecting and inverted cases.')
results = []
for trial in sorted(root.glob('dt-native-1117-*')):
    workspace = trial / 'agent-workspace'
    output = workspace / 'output'
    for old_score in output.glob('*-physical.json'):
        baseline = json.loads(old_score.read_text())
        frames = workspace / 'runtime' / 'frames'
        ordinal = int(baseline['frame_id'].split(':')[-1])
        metadata = frames / f'{ordinal:08d}' / 'metadata.json'
        snapshots = [p for p in output.glob('end-scene-*.json')
                     if json.loads(p.read_text())['steps'] == baseline['steps']]
        snapshots.sort()
        if not snapshots or any(json.loads(p.read_text()) != json.loads(snapshots[0].read_text()) for p in snapshots[1:]):
            raise RuntimeError(f'No unique terminal state for {trial.name}, found {snapshots}')
        sys.argv = [str(scorer), str(snapshots[0]), str(metadata)]
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            runpy.run_path(str(scorer), run_name='__main__')
        revised = json.loads(capture.getvalue())
        assert revised['vertex_support_deposited'] == baseline['deposited'], trial.name
        for key in ('frame_id', 'steps', 'jaw_separation_m', 'clearance_m', 'released_and_clear'):
            assert revised[key] == baseline[key], (trial.name, key)
        for paper, data in baseline['papers'].items():
            for key in ('wall_margin_m','min_z_m','max_z_m','contained','stable','floor_supported'):
                assert revised['papers'][paper][key] == data[key], (trial.name, paper, key)
        results.append({'trial':trial.name,'snapshot':str(snapshots[0]),
                        'metadata':str(metadata),'original_score':str(old_score),'revised':revised})
        if any(revision in trial.name for revision in ('r06', 'r07')):
            path = old_score.with_name(old_score.name.replace('-physical.json','-contact.json'))
            path.write_text(json.dumps(revised,indent=2)+'\n')
        print(f'{trial.name}: {baseline["deposited"]} -> {revised["deposited"]}')
(dest/'CONTACT_RESULTS.json').write_text(json.dumps(results, indent=2)+'\n')

