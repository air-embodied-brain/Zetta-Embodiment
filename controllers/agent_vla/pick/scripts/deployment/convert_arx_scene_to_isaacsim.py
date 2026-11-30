#!/usr/bin/env python3
"""Convert an ARX pickup episode into a self-contained native Isaac scene bundle.

MuJoCo is used only offline to resolve source assets/defaults/keyframes. Isaac
runtime uses the authored USD and manifest, with no MJCF or URDF importer.
Existing MuJoCo scene artifacts are preserved; Isaac files are published only
when native authoring has produced its explicit completion report.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--episode-index',type=int,default=0)
    p.add_argument('--contract-bundle',type=Path,help='prepared episode supplying mapping.json and task.yaml; defaults to output or source')
    p.add_argument('--mujoco-python',default=os.environ.get('ARX_MUJOCO_PYTHON','python'))
    p.add_argument('--isaac-python',required=True)
    a=p.parse_args();source=a.source.resolve(strict=True);out=a.output.resolve()
    xml=source if source.is_file() else source/f'episodes/episode_{a.episode_index:06d}.xml'
    if not xml.is_file():xml=source/'scene.xml'
    if not xml.is_file():raise ValueError('source must identify an episode XML or ARX scene tree')
    contract=a.contract_bundle.resolve() if a.contract_bundle else out if (out/'mapping.json').is_file() else source
    for name in ('mapping.json','task.yaml'):
        if not (contract/name).is_file():raise ValueError(f'missing {name}; provide --contract-bundle')
    out.mkdir(parents=True,exist_ok=True);scripts=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='.isaac-convert-',dir=out) as tmp:
        build=Path(tmp)
        for name in ('mapping.json','task.yaml','metadata.json'):
            if (contract/name).exists():shutil.copy2(contract/name,build/name)
        # Preserve measured initial robot/jaw state for native authoring.  The
        # source XML may carry zero defaults even when the episode starts posed.
        if (source.parent/'trajectory.npz').is_file():
            shutil.copy2(source.parent/'trajectory.npz', build/'trajectory.npz')
        subprocess.run([a.mujoco_python,str(scripts/'export_arx_physics_scene.py'),'--source',str(xml),'--output',str(build)],check=True)
        env=os.environ.copy();env.setdefault('OMNI_KIT_ACCEPT_EULA','Y')
        subprocess.run([a.isaac_python,str(scripts/'author_arx_physics_scene.py'),'--bundle',str(build)],env=env,check=True)
        report=build/'conversion_report.json'
        if not report.is_file() or not (build/'scene.usd').is_file():
            error=(build/'conversion_error.txt').read_text() if (build/'conversion_error.txt').exists() else 'Isaac exited without completion report'
            (out/'conversion_failure.txt').write_text(error)
            raise RuntimeError(error)
        validation=json.loads(report.read_text());validation['source_xml']=str(xml);validation['source_xml_sha256']=hashlib.sha256(xml.read_bytes()).hexdigest()
        validation['sha256']={name:hashlib.sha256((build/name).read_bytes()).hexdigest() for name in ('scene.usd','physics_geometry.json','physics_geometry.npz')}
        report.write_text(json.dumps(validation,indent=2)+'\n')
        for file in build.iterdir():
            if file.is_file() and file.name != 'metadata.json':os.replace(file,out/file.name)
    (out/'conversion_failure.txt').unlink(missing_ok=True)
    print(json.dumps({'bundle':str(out),'stage':str(out/'scene.usd'),'status':'converted'}))

if __name__=='__main__':main()
