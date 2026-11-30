"""Package the ten corrected resets with full assets and standalone MJCFs."""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/pickup_episode_placement_10'
BASE = ROOT / 'deliverables/pickup_13_13_16p2_15_current_blue'
OUT = ROOT / 'deliverables/pickup_10_episode_scene_bundle'
EPISODES = list(range(10))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def numbers(x):
    return ' '.join(format(float(v), '.17g') for v in np.asarray(x).ravel())


def build():
    if OUT.exists():
        raise ValueError('Refusing to mix this bundle with an existing output directory')
    OUT.mkdir(parents=True)
    started = datetime.now().astimezone().isoformat()
    write(OUT / 'provenance/build_started.json', {'started_at': started})
    for name in ['bench_env.py', 'policies.py', 'evaluate.py', 'verify.py', 'requirements.txt',
                 'load_scene.py', 'verify_scene_bundle.py']:
        shutil.copy2(ROOT / 'packaging/pickup_refined_vla' / name, OUT / name)
    shutil.copytree(BASE / 'scene', OUT / 'scene')
    for name in ['episodes', 'reference', 'validation']:
        (OUT / name).mkdir()
    for name in ['placements.json', 'model_verification.json']:
        shutil.copy2(SOURCE / name, OUT / 'provenance' / name)
    shutil.copytree(SOURCE / 'calibration', OUT / 'provenance/calibration')
    shutil.copy2(ROOT / 'scripts/render_episode_placements.py', OUT / 'provenance/render_episode_placements.py')
    shutil.copy2(Path(__file__), OUT / 'provenance/build_ten_episode_scene_bundle.py')
    evidence = read(SOURCE / 'placements.json')
    original = read(SOURCE / 'scene/scene.json')
    parameters = read(OUT / 'scene/parameters.json')
    parameters['episode_initialization'] = {str(i):copy.deepcopy(original['episode_initialization'][str(i)]) for i in EPISODES}
    for i in EPISODES:
        parameters['episode_initialization'][str(i)]['evidence'] = f'../provenance/calibration/episode_{i:06d}/placement.json'
    parameters['package_note'] = 'Shared editable metadata for ten corrected resets. Runtime uses scene.xml plus episodes/*.npz; standalone episodes/*.xml contain complete reset keyframes. No recompilation is required to run.'
    write(OUT / 'scene/parameters.json', parameters)
    config = read(BASE / 'runtime_config.json')
    config.update(scene_revision=evidence['revision'], base_geometry_revision=evidence['base_revision'],
                  episode_ids=EPISODES, reference_frame_counts={},
                  split='10 development episodes with first-frame corrected resets; not a held-out test set')
    for eid in EPISODES:
        with np.load(SOURCE / f'rollouts/episode_{eid:06d}/rollout.npz', allow_pickle=False) as z:
            assert z['link_ids'].tolist() == config['link_names']
            initial = {'initial_' + k: z[k][0] for k in ['qpos','qvel','ctrl','position','quaternion']}
            initial.update(link_present=z['link_present'], reference_frames=len(z['time']))
            np.savez_compressed(OUT / f'episodes/episode_{eid:06d}.npz', **initial)
            np.savez_compressed(OUT / f'reference/episode_{eid:06d}.npz',
                                **{'reference_'+k:z[k] for k in ['actions','qpos','qvel','ctrl','position','quaternion','camera_position','camera_rotation']})
            config['reference_frame_counts'][str(eid)] = len(z['time'])
        shutil.copy2(SOURCE / f'rollouts/episode_{eid:06d}/physics.json', OUT / f'provenance/physics_episode_{eid:06d}.json')
    write(OUT / 'runtime_config.json', config)
    sys.path.insert(0, str(OUT))
    from bench_env import PickUpTestTubeEnv
    env = PickUpTestTubeEnv(image_observations=False)
    xml_source = ET.parse(OUT / 'scene/scene.xml').getroot()
    index = []
    try:
        for eid in EPISODES:
            env.reset(options={'episode_id':eid})
            root = copy.deepcopy(xml_source)
            root.set('model', f'pickup_episode_{eid:06d}')
            compiler = root.find('compiler')
            compiler.set('meshdir','../scene/assets'); compiler.set('texturedir','../scene/assets')
            # qpos alone cannot store a static rack transform or visibility.
            # Bake those into each XML before adding the robot/freejoint keyframe.
            for body in root.iter('body'):
                bid = env.model.body(body.get('name')).id
                if env.model.body_parentid[bid] == 0:
                    body.set('pos', numbers(env.data.xpos[bid]))
                    body.set('quat', numbers(env.data.xquat[bid]))
                body.set('gravcomp', format(float(env.model.body_gravcomp[bid]), '.17g'))
            for geom in root.iter('geom'):
                if not geom.get('name'):
                    continue
                gid = env.model.geom(geom.get('name')).id
                geom.set('rgba', numbers(env.model.geom_rgba[gid]))
                geom.set('contype', str(int(env.model.geom_contype[gid])))
                geom.set('conaffinity', str(int(env.model.geom_conaffinity[gid])))
            for old in list(root.findall('keyframe')):
                root.remove(old)
            keyframe = ET.SubElement(root,'keyframe')
            ET.SubElement(keyframe,'key',name='episode_initial_state',time='0',qpos=numbers(env.data.qpos),
                          qvel=numbers(env.data.qvel),ctrl=numbers(env.data.ctrl))
            ET.indent(root,space='  ')
            ET.ElementTree(root).write(OUT / f'episodes/episode_{eid:06d}.xml',encoding='utf-8',xml_declaration=True)
            assignment = evidence['episodes'][eid]
            links = []
            with np.load(OUT / f'episodes/episode_{eid:06d}.npz') as state:
                present = state['link_present'].copy()
            for i, name in enumerate(env.link_names):
                bid = env.bids[i]
                links.append({'id':name,'present':bool(present[i]),
                              'has_own_joint':bool(env.model.body_jntnum[bid]),
                              'parent_body':env.model.body(int(env.model.body_parentid[bid])).name,
                              'position_world_m':env.data.xpos[bid].tolist(),
                              'quaternion_world_wxyz':env.data.xquat[bid].tolist()})
            poses = {'episode_id':eid,'scene_revision':config['scene_revision'],
                     'world_frame':config['world_frame'],'units':{'length':'m','angle':'rad','quaternion':'wxyz'},
                     'rear_diameters_mm':[13,13,16.2,15],
                     'slot_assignments':{name:record['slot_left_to_right_one_based'] for name,record in assignment['labels'].items()},
                     'slot_numbering':'one-based left to right in front camera',
                     'links':links,
                     'all_body_world_transforms':[{'id':env.model.body(b).name,'position_m':env.data.xpos[b].tolist(),
                                                  'quaternion_wxyz':env.data.xquat[b].tolist()} for b in range(env.model.nbody)],
                     'controlled_joint_positions_rad_or_m':{env.model.joint(int(j)).name:float(env.data.qpos[int(env.model.jnt_qposadr[j])]) for j in range(env.model.njnt) if env.model.jnt_type[j] in [mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE]},
                     'actuator_controls':{env.model.actuator(i).name:float(env.data.ctrl[i]) for i in range(env.model.nu)},
                     'cameras_at_reset':env.camera_calibration(),
                     'runtime_state_file':f'episode_{eid:06d}.npz',
                     'standalone_mjcf':f'episode_{eid:06d}.xml','initial_keyframe':'episode_initial_state',
                     'source_frame':0,'note':'Image-estimated reset; future states are produced by the physical solver.'}
            write(OUT / f'episodes/episode_{eid:06d}.json',poses)
            index.append({'episode_id':eid,'xml':poses['standalone_mjcf'],'state':poses['runtime_state_file'],
                          'metadata':f'episode_{eid:06d}.json','slot_assignments':poses['slot_assignments']})
        physics = {'authoritative_model':'scene.xml','solver_options':xml_source.find('option').attrib,
                   'bodies':[{'name':env.model.body(i).name,'mass_kg':float(env.model.body_mass[i]),
                              'inertia_kg_m2':env.model.body_inertia[i].tolist(),'inertial_position_m':env.model.body_ipos[i].tolist(),
                              'inertial_quaternion_wxyz':env.model.body_iquat[i].tolist()} for i in range(env.model.nbody)],
                   'collision_parameters':[{'geom':env.model.geom(i).name,'friction':env.model.geom_friction[i].tolist(),
                                            'solref':env.model.geom_solref[i].tolist(),'solimp':env.model.geom_solimp[i].tolist(),
                                            'margin_m':float(env.model.geom_margin[i]),'condim':int(env.model.geom_condim[i])} for i in range(env.model.ngeom)],
                   'note':'Per-episode visibility/collision masks are baked into episode XMLs and reset NPZs. Estimated physics; no real-world certification.'}
        write(OUT / 'scene/physics.json',physics)
    finally:
        env.close()
    write(OUT / 'episodes/index.json',{'episode_ids':EPISODES,'episodes':index})
    (OUT / 'readme.md').write_text(README,encoding='utf-8')
    write(OUT / 'provenance/build.json',{'scene_revision':config['scene_revision'],'base_geometry_revision':evidence['base_revision'],
          'episode_ids':EPISODES,'runtime_requires_original_repository':False,'runtime_requires_original_dataset':False,
          'shared_asset_resources':len(list((OUT / 'scene/assets').iterdir())),
          'initialization_source':'Exact initial states used by the ten delivered real/MuJoCo videos',
          'source_video_bundle':'pickup_10_episode_placements.zip','started_at':started})
    (OUT / 'task_progress.md').write_text('# task progress\n\n- Started '+started+'. Packaged corrected episodes0-9 with full shared assets, NPZ resets, readable world poses, initial camera extrinsics and standalone per-episode MJCF/keyframes. Geometry/texture/physics/cameras unchanged. Verification pending.\n',encoding='utf-8')
    print('TEN_SCENE_BUNDLE_STAGED',OUT,flush=True)


README = '''# 十个 episode 的独立 MuJoCo 场景包

本包对应刚交付的10段真机/MuJoCo视频：episode0–9，包含这些视频使用的**实际初始状态**。后排管径从正面左到右为 **13、13、16.2、15 mm**，第三根现有蓝色标记保留。

试管架位姿及绿色/粉色试管槽位按每段首帧单独确定。完整网格、标量材质/透明度、集合关系、碰撞几何、质量/惯量/摩擦、求解器、光照、相机、机器人和控制器均包含；运行时无需原仓库、服务器、Blender或原数据集。安装Python依赖时需要包镜像。所有运行时模型资源均使用包内相对路径。

## 安装与按 episode 加载

使用Python3.12或3.13。Linux无桌面GPU渲染时先设置`MUJOCO_GL=egl`；Windows不要设置该环境变量。

```sh
python -m pip install -r requirements.txt
python load_scene.py --episode 8 --image outputs/episode_8.png
```

仅使用MuJoCo加载，不需要Gymnasium接口：

```python
from load_scene import load_scene
model, data = load_scene(8)
# data已恢复对应episode的完整初始状态，可在这里设置actuator controls并调用mj_step。
```

也可以直接加载`episodes/episode_000008.xml`，随后执行`mujoco.mj_resetDataKeyframe(model, data, 0)`和`mujoco.mj_forward(model, data)`。**必须恢复关键帧**，否则机器人关节不会自动处于记录的初始配置。每个独立XML已经写入该段静态试管架位置、根物体位姿、可见性/碰撞设置，关键帧保存机器人/自由关节qpos、qvel和ctrl。

## VLA/动作接口

```python
from bench_env import PickUpTestTubeEnv
env = PickUpTestTubeEnv(image_observations=True, max_steps=600)
obs, info = env.reset(options={"episode_id": 8})
# obs['images']: front/left/right，240x320 RGB uint8
# action: (7,)，右臂6关节绝对目标角(rad) + 夹爪闭合量(0张开，1闭合)
# obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

控制频率30Hz，每个控制步32次物理子步；未来物体状态只由action和solver产生。参考轨迹用于复现检查，不会注入物体位姿。原数据动作是下一帧关节状态代理。末端位姿或归一化模型输出需要自行适配到上述action语义；VLA模型权重未包含。

```sh
python verify_scene_bundle.py --render --output outputs/scene_checks.json
python verify.py --render --output outputs/replay_checks.json
python evaluate.py --policy recorded --episodes 8 --output outputs/recorded_8
```

`verify.py`默认验证全部10段，`evaluate.py`也从配置读取episode列表。`verify.py --allow-platform-drift`会显式报告跨平台严格回放差异；不会放宽阈值。Linux验证结果见validation/；Windows本次未重新验证。

## 文件布局

| 路径 | 内容 |
|---|---|
| scene/scene.xml、scene/assets/ | 完整共享MJCF和283个外部资源；另含内嵌几何 |
| scene/parameters.json | link级geometry、texture、physics及10段初始化的编辑元数据 |
| scene/materials.json、lighting.json、cameras.json、collections.json、physics.json | 材质、光照、相机安装、集合和物理参数 |
| episodes/episode_XXXXXX.xml | 每段可独立加载的MJCF，共享包内资产；关键帧名episode_initial_state |
| episodes/episode_XXXXXX.json | 所有link/body世界位姿、槽位、机器人配置、相机初始内外参 |
| episodes/episode_XXXXXX.npz | 环境精确重置状态，包括静态根节点与可见性 |
| reference/ | 这10段动作与新解算轨迹，仅用于复现和验证 |
| provenance/ | 首帧校准证据、接触报告、模型一致性证明及打包脚本 |
| validation/、manifest.json | 本包实际运行验证、文件哈希 |

世界坐标沿用原米制Z-up坐标系，四元数顺序wxyz。腕部相机随机器人运动；JSON中是reset时的外参，`env.camera_calibration()`可查询当前值。材质是MuJoCo标量颜色/透明度/反射参数，当前没有外部位图纹理引用。

槽位按正面左到右编号：绿色为1,1,1,1,1,2,2,2,3,3；粉色为4,6,5,4,3,6,5,4,6,5。完整JSON和NPZ是精确初始条件的依据。

本包保留原资产、相机及接触近似误差。初始位姿来自图像估计，并非测量真值；绿色标签仍有约9.66px平均竖直投影误差。Episode1在原动作回放时仍有约12.90mm瞬时夹爪延长件/试管架穿透。接口和轨迹复现通过不等于物理真实性gate通过。没有训练VLA或真机迁移效果的验证，10段均属于开发数据。
'''


def finish():
    reports = [read(OUT / 'validation/linux_scene_checks.json'), read(OUT / 'validation/linux_replay_checks.json')]
    assert all(r['passed'] for r in reports)
    assert reports[1]['strict_replay_passed'] and len(reports[1]['episodes']) == 10
    assert all(r['max_qpos_error'] == 0 for r in reports[1]['episodes'])
    for path in (OUT / 'validation').glob('*.png'):
        path.unlink()
    start = datetime.fromisoformat(read(OUT / 'provenance/build_started.json')['started_at'])
    now = datetime.now().astimezone()
    progress = f'\n- Completed {now.isoformat()}; started {start.isoformat()}; elapsed {(now-start).total_seconds()/60:.1f} min. Ten standalone episode MJCFs, complete reset/body/camera metadata and all283 resources verified. Clean Linux standalone resets/three-view rendering and all10 full recorded action replays passed with exact qpos reproduction. Contacts and original visual limitations preserved; no new physical-truth gate or trained VLA evaluation. Verification images removed, results retained in bundle and remote repository.\n'
    for path in [OUT / 'task_progress.md', ROOT / 'task_progress.md']:
        with path.open('a',encoding='utf-8') as f:f.write(progress)
    subprocess.run([sys.executable,'-B','-m','scripts.archive_refined_vla_package','--source',str(OUT),'--output',str(OUT.with_suffix('.zip'))],cwd=ROOT,check=True)
    print('TEN_SCENE_BUNDLE_READY',OUT.with_suffix('.zip'),flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode',choices=['build','finish','run']); a = p.parse_args()
    if a.mode == 'build': build()
    elif a.mode == 'finish': finish()
    else:
        build()
        runtime = ROOT / '.runtime/pickup_vla_verify/bin/python'
        clean = os.environ.copy(); clean.pop('PYTHONPATH',None); clean.pop('PYTHONHOME',None)
        for script, report in [('verify_scene_bundle.py','linux_scene_checks.json'),('verify.py','linux_replay_checks.json')]:
            subprocess.run([str(runtime),'-B',str(OUT/script),'--render','--output',str(OUT/'validation'/report)],
                           cwd=OUT,env=clean,check=True)
        finish()


if __name__ == '__main__':
    main()
