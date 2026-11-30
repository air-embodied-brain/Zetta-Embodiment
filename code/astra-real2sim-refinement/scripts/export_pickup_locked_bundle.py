"""Export audited standalone ten-episode scene, exact-time comparison videos and gates."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pickup_locked_refinement import (ROOT,RUN,BASE,read,write,env_class,load_initial,
    robot_lock,camera_lock,numbers,save_xml,evaluate,sha_file)
from build_arx_physics_bundle import physics_metadata

OUT=ROOT/'deliverables/pickup_no_scale_arx_refined_10'


def report_text(baseline,final,state):
    labels=['粉色标签','绿色标签','蓝色标签','试管架']
    lines=['# 本轮 refinement 报告','',
      '训练/拟合范围：PickUpTestTube 原始 episode0–20，共21段；原始前30段中的21–29含天平，已排除。交付原始episode0–9。所有21段参与开发和gate，不是独立测试集。','',
      '机器人使用 arx_physics.md 对应的既有参数和控制器，机器人几何、材质、质量惯量、关节、执行器、夹爪接触/映射/滤波/时序均锁定。相机提案0次。每段初始机器人姿态保留；物体初始摆放仅依赖该段真机首帧，后续状态由动作驱动物理求解。','',
      'Loss：0.8×四类有效mask的加权(1−IoU) + 0.2×图像项；类别权重粉/绿/蓝/架=0.30/0.25/0.20/0.25。图像项=0.65×MSE+0.35×(1−SSIM)/2。某视角帧无有效mask时只计算图像项。PSNR单独报告且受gate约束。','',
      '完整试管：SAM2.1 tiny在episode0/8/12/20的首、中、末帧共12张图上尝试六个实例；常连到试管架、漏掉透明管壁或只覆盖局部，人工审查未通过，因此未把这些结果当成六根完整管mask。sam_preview.jpg保留证据。四类标签/架mask是弱监督参考，分割误差仍可能影响分数。','',
      '| 指标（21段、三视角、全帧） | 基线 | 最终 |','|---|---:|---:|',
      f"| Loss ↓ | {baseline['mean_loss']:.6f} | {final['mean_loss']:.6f} |",
      f"| PSNR ↑ | {baseline['psnr']:.3f} dB | {final['psnr']:.3f} dB |",
      f"| SSIM ↑ | {baseline['ssim']:.6f} | {final['ssim']:.6f} |"]
    for k,n in enumerate(labels):lines.append(f"| {n} IoU ↑ | {baseline['mask_iou'][k]:.6f} | {final['mask_iou'][k]:.6f} |")
    lines+=['','## 已采纳修改','']
    for r in state['promotions']:
        p=r['proposal'];lines.append(f"- `{p['parameter']}`：{p['before']} → {p['after']}；全量Loss改善{r['full_gate']['mean_improvement']:.6f}；{p['reason']}。")
    if not state['promotions']:lines.append('- 没有候选通过完整gate，最终保留新基线。')
    status={}
    for r in state['reviewed']:status[r['status']]=status.get(r['status'],0)+1
    physics=final['episodes']
    warning_episodes=sum(bool(e['physics']['warnings']) for e in physics)
    max_penetration=max(e['physics']['max_contact_penetration_m'] for e in physics)
    lines+=['',f"共审查{len(state['reviewed'])}个候选；状态统计：{json.dumps(status,ensure_ascii=False)}。详见search.json。",'',
      f'21段最终回放最大接触穿透{max_penetration*1000:.3f}mm；有数值警告的episode数{warning_episodes}。穿透检查是相对基线的稳定性约束，不代表真实物理参数已验证。','',
      'gate覆盖全部21段的全部源帧及三视角。平均Loss至少改善0.0002；单episode回退≤0.015、最差一秒回退≤0.03、单类IoU回退≤0.01、PSNR回退≤0.15dB、SSIM回退≤0.003；无数值警告和力上限违规；每段最大穿透不超过基线/2mm较大值再加2mm。稀疏探测失败不进入promotion，全量gate通过才采纳。','',
      f"细化邻域是否已无可采纳候选：{state.get('fine_neighborhood_exhausted',False)}。停止结论只适用于已定义的有限参数邻域，不声称全局最优或真实物理参数被唯一辨识。固定机器人控制器可能产生明显的真机/仿真运动差异，本轮不会靠改机器人或相机消除这些差异。没有运行训练好的VLA，也没有宣称真实任务成功率。",'',
      '三列使用同名相机安装与同步时间戳。腕部相机跟随各自机器人轨迹，real/sim动作跟踪差异会体现为腕部视角差异。物体和机器人未来状态均由物理求解产生。','',
      '输入语义见action_semantics.json。数据集action被检测为下一帧state代理的片段，不应当作未经滤波的原始机器人控制命令；继续应用md规定的滤波与限幅可能产生额外跟踪滞后。本轮保持这些控制规则固定。接触参数没有通过当前gate，不能据此认定其已辨识为真实值。']
    return '\n'.join(lines)+'\n'


def export(args):
    state=read(RUN/'accepted.json');head=Path(state['head']);final=read(Path(state['full'])/'evaluation.json')
    baseline=read(RUN/'baseline/evaluation.json');locks=read(RUN/'locks.json')
    frozen=read(RUN/'protocol.json')['observations_sha256']
    assert all(sha_file(RUN/p)==expected for p,expected in frozen.items()),'Frozen real observations changed'
    if OUT.exists():raise FileExistsError(OUT)
    for folder in ('scene','episodes','reference','provenance','validation','refinement','videos','rollouts'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    shutil.copytree(head/'scene/assets',OUT/'scene/assets',symlinks=False)
    shutil.copy2(head/'scene/scene.xml',OUT/'scene/scene.xml')
    assets=list((BASE/'scene/assets').rglob('*'))
    assert all(sha_file(p)==sha_file(OUT/'scene/assets'/p.relative_to(BASE/'scene/assets')) for p in assets if p.is_file())
    for n in ('bench_env.py','policies.py','evaluate.py','verify.py','requirements.txt','load_scene.py','verify_scene_bundle.py'):
        shutil.copy2(BASE/n,OUT/n)
    for n in ('arx_physics.md','changes.json'):shutil.copy2(BASE/'provenance'/n,OUT/'provenance'/n)
    cfg=read(head/'runtime_config.json');cfg['episode_ids']=list(range(10))
    cfg['parent_scene_revision']=read(BASE/'runtime_config.json')['scene_revision']
    cfg['reference_frame_counts']={str(i):cfg['reference_frame_counts'][str(i)] for i in range(10)}
    cfg['source_reference_frame_counts']={str(i):cfg['source_reference_frame_counts'][str(i)] for i in range(10)}
    cfg['split']='Original episodes0-9; development subset of no-balance training/gate cohort0-20'
    cfg['robot_lock_sha256']=locks['robot'];cfg['camera_lock_sha256']=locks['cameras']
    cfg['refinement_protocol_sha256']=sha_file(RUN/'protocol.json');write(OUT/'runtime_config.json',cfg)
    for eid in range(10):
        for sub in ('episodes','reference'):shutil.copy2(head/f'{sub}/episode_{eid:06d}.npz',OUT/f'{sub}/episode_{eid:06d}.npz')
        shutil.copy2(Path(final['physics_cache'])/f'episode_{eid:06d}.npz',OUT/f'rollouts/episode_{eid:06d}.npz')
        shutil.copy2(Path(final['physics_cache'])/f'episode_{eid:06d}.json',OUT/f'rollouts/episode_{eid:06d}.json')
    Env=env_class();env=Env(root=OUT,image_observations=False);xml=ET.parse(OUT/'scene/scene.xml').getroot()
    placements=read(RUN/'placements.json');index=[];robot_initial_checks=[]
    for eid in range(10):
        env.reset(options={'episode_id':eid});r=copy.deepcopy(xml)
        r.set('model',f'pickup_locked_episode_{eid:06d}');compiler=r.find('compiler')
        compiler.set('meshdir','../scene/assets');compiler.set('texturedir','../scene/assets')
        for b in r.findall('.//body'):
            bid=env.model.body(b.get('name')).id
            if env.model.body_parentid[bid]==0 and env.model.body_jntnum[bid]==0:
                b.set('pos',numbers(env.model.body_pos[bid]));b.set('quat',numbers(env.model.body_quat[bid]))
        initial=load_initial(OUT/f'episodes/episode_{eid:06d}.npz')
        for li,bid in enumerate(env.bids):
            if initial['link_present'][li]:continue
            b=next(b for b in r.findall('.//body') if b.get('name')==env.model.body(bid).name);b.set('gravcomp','1')
            for g in b.findall('geom'):
                gid=env.model.geom(g.get('name')).id;g.set('rgba',numbers(env.model.geom_rgba[gid]));g.set('contype','0');g.set('conaffinity','0')
        for k in list(r.findall('keyframe')):r.remove(k)
        k=ET.SubElement(r,'keyframe');ET.SubElement(k,'key',name='episode_initial_state',time='0',
            qpos=numbers(env.data.qpos),qvel=numbers(env.data.qvel),ctrl=numbers(env.data.ctrl))
        save_xml(r,OUT/f'episodes/episode_{eid:06d}.xml')
        links=[dict(id=n,present=bool(initial['link_present'][i]),has_own_joint=bool(env.model.body_jntnum[bid]),
                    parent_body=env.model.body(int(env.model.body_parentid[bid])).name,
                    position_world_m=env.data.xpos[bid].tolist(),quaternion_world_wxyz=env.data.xquat[bid].tolist())
               for i,(n,bid) in enumerate(zip(env.link_names,env.bids))]
        record=dict(episode_id=eid,scene_revision=cfg['scene_revision'],world_frame=cfg['world_frame'],links=links,
            slot_assignments=dict(green=placements[eid]['green_slot'],pink=placements[eid]['pink_slot']),
            rear_diameters_mm=[13,13,16.2,15],cameras_at_reset=env.camera_calibration(),
            controlled_joint_positions_rad_or_m={env.model.joint(j).name:float(env.data.qpos[env.model.jnt_qposadr[j]])
                 for j in range(env.model.njnt) if env.model.jnt_type[j] in (2,3)},
            actuator_controls={env.model.actuator(j).name:float(env.data.ctrl[j]) for j in range(env.model.nu)},
            note='Initial image-estimated placement only. Future object poses are solved from robot actions.')
        write(OUT/f'episodes/episode_{eid:06d}.json',record)
        index.append(dict(episode_id=eid,mjcf=f'episode_{eid:06d}.xml',metadata=f'episode_{eid:06d}.json',reset=f'episode_{eid:06d}.npz'))
        old=load_initial(BASE/f'episodes/episode_{eid:06d}.npz')
        np.testing.assert_array_equal(env.data.qpos[env.qadr],old['initial_qpos'][env.qadr])
        robot_initial_checks.append(dict(episode=eid,right_joint_qpos_bitwise_preserved=True))
    write(OUT/'episodes/index.json',dict(episode_ids=list(range(10)),episodes=index))
    write(OUT/'scene/physics.json',physics_metadata(env.model,xml))
    write(OUT/'scene/materials.json',dict(materials=[dict(x.attrib) for x in xml.findall('asset/material')],textures=[dict(x.attrib) for x in xml.findall('asset/texture')]))
    write(OUT/'scene/lighting.json',dict(visual={x.tag:dict(x.attrib) for x in xml.find('visual')},lights=[dict(x.attrib) for x in xml.findall('.//light')]))
    write(OUT/'scene/cameras.json',dict(width=320,height=240,policy_fps=15,video_fps=30,cameras=[dict(x.attrib) for x in xml.findall('.//camera')],note='Mounts immutable; world extrinsics depend on robot pose; per-episode initial extrinsics in episodes/*.json'))
    meshes={x.get('name'):dict(x.attrib) for x in xml.findall('asset/mesh')};mats={x.get('name'):dict(x.attrib) for x in xml.findall('asset/material')}
    links=[]
    for b in xml.findall('.//body'):
        n=b.get('name');bid=env.model.body(n).id;gs=[dict(g.attrib) for g in b.findall('geom')]
        links.append(dict(id=n,robot_parameters_locked=n.startswith(('left_','right_')),body_attributes=dict(b.attrib),
            geometry=dict(geoms=gs,meshes={g['mesh']:meshes[g['mesh']] for g in gs if g.get('mesh')}),
            texture=dict(materials={g['material']:mats[g['material']] for g in gs if g.get('material')}),
            physics=dict(mass=float(env.model.body_mass[bid]),principal_inertia=env.model.body_inertia[bid].tolist(),inertial_attributes=None if b.find('inertial') is None else dict(b.find('inertial').attrib))))
    write(OUT/'scene/parameters.json',dict(scene_revision=cfg['scene_revision'],authoritative='scene.xml',links=links,refinement_parameters=state['params']))
    write(OUT/'scene/collections.json',dict(groups={category:[n for n in env.link_names if (n.startswith(('left_','right_')))==(category=='robot')] for category in ('robot','environment')},hierarchy=[dict(body=env.model.body(i).name,parent=env.model.body(int(env.model.body_parentid[i])).name) for i in range(1,env.model.nbody)]))
    assert robot_lock(OUT/'scene/scene.xml',cfg)==locks['robot'];assert camera_lock(OUT/'scene/scene.xml')==locks['cameras']
    write(OUT/'validation/immutable_contract.json',dict(passed=True,locks=locks,initial_robot=robot_initial_checks,
        controller_source_identical=sha_file(OUT/'bench_env.py')==sha_file(BASE/'bench_env.py'),robot_geometry_material_physics_control_unchanged=True))
    write(OUT/'validation/frozen_inputs.json',dict(passed=True,observations_verified=len(frozen),
        original_asset_files_bitwise_preserved=sum(p.is_file() for p in assets),geometry_refinement_location='MJCF mesh scale/geom transforms and nonrobot collision parameters'))
    env.close()
    for n in ('protocol.json','locks.json','cohort.json','placements.json','preview_manifest.json','observations_00_20.json'):
        shutil.copy2(RUN/n,OUT/'refinement'/n)
    for p in RUN.glob('*_qa*.jpg'):shutil.copy2(p,OUT/'refinement'/p.name)
    shutil.copy2(RUN/'sam_preview.jpg',OUT/'refinement/sam_preview.jpg')
    for p in (ROOT/'reports/pickup_locked_refinement').glob('episode_audit_*.jpg'):
        shutil.copy2(p,OUT/'refinement'/p.name)
    write(OUT/'refinement/search.json',state);write(OUT/'refinement/baseline.json',baseline);write(OUT/'refinement/final.json',final)
    semantics=[]
    for eid in range(21):
        source=read(RUN/f'observations/episode_{eid:06d}/source.json')
        with np.load(head/f'reference/episode_{eid:06d}.npz') as z:
            raw=z['source_actions_30hz'];indices=z['source_action_indices'];policy=z['policy_actions']
            clipped=int(np.count_nonzero(abs(raw[indices,13]-policy[:,13])>1e-12))
        semantics.append(dict(episode=eid,action_semantics=source['action_semantics'],source_fps=source['fps'],
            policy_fps=15,gripper_clipped_policy_steps=clipped,controller_filter_and_rate_limits_unchanged=True))
    write(OUT/'refinement/action_semantics.json',dict(episodes=semantics,
        note='A next-state proxy can include effects of the real control loop already; applying the mandated filter again may add lag. Raw commands/torques were not available or identified.'))
    for p in (RUN/'search').glob('*_diagnosis.json'):shutil.copy2(p,OUT/'refinement'/p.name)
    (OUT/'refinement/report.md').write_text(report_text(baseline,final,state),encoding='utf-8')
    for n in ('pickup_locked_observations.py','pickup_locked_refinement.py','pickup_locked_search.py','export_pickup_locked_bundle.py','run_pickup_locked_baseline.sh','run_pickup_locked_delivery.sh'):
        shutil.copy2(ROOT/'scripts'/n,OUT/'provenance'/n)
    (OUT/'readme.md').write_text(README,encoding='utf-8')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PickUpTestTube: real / MuJoCo</title><style>body{background:#151719;color:#eee;font:16px system-ui;max-width:1100px;margin:30px auto}video{width:100%;margin-bottom:24px}h2{font-size:18px}</style><h1>PickUpTestTube · episode 0–9</h1><p>上：真机；下：MuJoCo。每行从左到右：front / left / right。同列严格按源帧时间对齐，30fps；动作由锁定的ARX控制器执行。</p>'+''.join(f'<h2>Episode {i:02d}</h2><video controls preload="metadata" src="videos/episode_{i:06d}.mp4"></video>' for i in range(10)),encoding='utf-8')
    print('EXPORTED',str(OUT),flush=True)


def videos(args):
    report=evaluate(OUT,RUN/'final_delivery',stride=1,video=True,workers=args.workers)
    import av
    from PIL import Image
    records=[];initial_panels=[];middle_panels=[]
    for eid in range(10):
        src=RUN/f'final_delivery/episode_{eid:06d}/real_mujoco.mp4';dst=OUT/f'videos/episode_{eid:06d}.mp4';shutil.copy2(src,dst)
        with av.open(str(dst)) as c:
            stream=c.streams.video[0];count=0;times=[]
            expected=read(OUT/'runtime_config.json')['source_reference_frame_counts'][str(eid)]
            for frame in c.decode(stream):
                if count==0:initial_panels.append(Image.fromarray(frame.to_ndarray(format='rgb24')).resize((600,330)))
                if count==expected//2:middle_panels.append(Image.fromarray(frame.to_ndarray(format='rgb24')).resize((600,330)))
                count+=1;times.append(float(frame.pts*stream.time_base))
            assert count==expected;np.testing.assert_allclose(times,np.arange(count)/30,atol=1e-8,rtol=0)
            assert stream.width==960 and stream.height==528
        records.append(dict(episode=eid,frames=count,fps=30,width=960,height=528,timestamps_exact=True,sha256=sha_file(dst)))
    write(OUT/'validation/video_checks.json',dict(passed=True,videos=records))
    write(OUT/'validation/delivery_metrics.json',report)
    (OUT/'preview').mkdir(exist_ok=True)
    for name,panels in [('initial_grid',initial_panels),('middle_grid',middle_panels)]:
        grid=Image.new('RGB',(1200,1650))
        for i,panel in enumerate(panels):grid.paste(panel,((i%2)*600,(i//2)*330))
        grid.save(OUT/'preview'/f'{name}.jpg',quality=92)


def validate(args):
    for script,target in [('verify_scene_bundle.py','standalone_scenes.json'),('verify.py','arx_contract.json')]:
        subprocess.run([sys.executable,str(OUT/script),'--render','--output',str(OUT/'validation'/target)],cwd=OUT,check=True)
    # Verify that passive 30Hz trajectory observation did not alter the controller.
    Env=env_class();env=Env(root=OUT,image_observations=False);env.reset(options={'episode_id':0})
    with np.load(OUT/'reference/episode_000000.npz') as z:actions=z['policy_actions'].copy()
    with np.load(OUT/'rollouts/episode_000000.npz') as z:expected=z['qpos'].copy()
    maximum=0.;checks=0
    for k,action in enumerate(actions):
        env.step(action);i=2*(k+1)
        if i<len(expected):maximum=max(maximum,float(abs(env.data.qpos-expected[i]).max()));checks+=1
    assert maximum==0.,maximum;env.close()
    write(OUT/'validation/observer_equivalence.json',dict(passed=True,episode=0,policy_steps_compared=checks,max_qpos_difference=maximum,observer='copies state every20 physics steps; unmodified controller'))
    # Independent episode XMLs bake static poses; check their actual dynamics,
    # not only initial render/pose equality, against the environment reset path.
    aenv=Env(root=OUT,image_observations=False);benv=Env(root=OUT,image_observations=False);eid=8
    benv.model=mujoco.MjModel.from_xml_path(str(OUT/f'episodes/episode_{eid:06d}.xml'))
    benv.data=mujoco.MjData(benv.model)
    benv._base={k:getattr(benv.model,k).copy() for k in benv._base}
    aenv.reset(options={'episode_id':eid});benv.reset(options={'episode_id':eid})
    with np.load(OUT/f'reference/episode_{eid:06d}.npz') as z:actions=z['policy_actions'].copy()
    maximum=0.
    for action in actions:
        aenv.step(action);benv.step(action);maximum=max(maximum,float(abs(aenv.data.qpos-benv.data.qpos).max()))
    aenv.close();benv.close();assert maximum<1e-8,maximum
    write(OUT/'validation/standalone_dynamics.json',dict(passed=True,episode=eid,policy_steps=len(actions),
        max_qpos_difference=maximum,tolerance=1e-8,comparison='shared MJCF + reset NPZ versus standalone per-episode MJCF'))


def archive(args):
    for n in ('immutable_contract.json','standalone_scenes.json','arx_contract.json','observer_equivalence.json','standalone_dynamics.json','video_checks.json'):
        assert read(OUT/'validation'/n)['passed']
    finished=datetime.now().astimezone().isoformat();state=read(RUN/'accepted.json')
    elapsed=(datetime.fromisoformat(finished)-datetime.fromisoformat('2026-09-17T18:30:23+08:00')).total_seconds()/60
    entry=f'- Started 2026-09-17T18:30:23+08:00; finished {finished}; elapsed {elapsed:.1f}min. No-balance21-episode run; fixed ARX robot and cameras; three-label/rack loss; SAM full-tube QA rejected; {len(state["reviewed"])} candidates reviewed, {len(state["promotions"])} promoted. Exported independent0-9 scene XML/reset/reference, all materials/geometry/light/cameras, ten exact30Hz three-view real/MuJoCo videos; standalone/control/observer/video validation passed. Finite development search, no held-out/VLA-success claim.\n'
    (OUT/'task_progress.md').write_text('# task progress\n\n'+entry,encoding='utf-8')
    with (ROOT/'task_progress.md').open('a',encoding='utf-8') as f:f.write('\n'+entry)
    payload={str(p.relative_to(OUT)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=sha_file(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts}
    # Own verifier import caches are disposable, never part of delivery.
    for p in sorted(OUT.rglob('__pycache__'),reverse=True):shutil.rmtree(p)
    write(OUT/'manifest.json',dict(scene_revision=read(OUT/'runtime_config.json')['scene_revision'],files=payload))
    archive=OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,str(Path(OUT.name)/p.relative_to(OUT)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    checksum=sha_file(archive);archive.with_suffix('.zip.sha256').write_text(checksum+'  '+archive.name+'\n')
    print('ARCHIVED',json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=checksum,files=len(payload))),flush=True)


README='''# 无天平 refinement：十个 episode 的完整场景包

原始PickUpTestTube前30段中，无天平的episode0–20用于拟合和gate；本包交付原始episode0–9。每段各自保留机器人初始物理姿态，试管架位置与绿色/粉色管卡槽独立估计。后排管径仍为左到右13、13、16.2、15mm。

机器人完整参数和控制器锁定为provenance/arx_physics.md对应的既有实现；双臂材质为上次回退后的原始版本，不再refine。相机提案0次。结果、候选和未通过原因见refinement/report.md及search.json。SAM不能可靠分出六根透明完整管，因此只采用经过审查的三色标签与架mask，不把失败分割当完整管真值。

## 运行

Python3.12/3.13，`python -m pip install -r requirements.txt`。Linux无桌面设置`MUJOCO_GL=egl`，Windows不设。无需原始仓库、视频数据集或Blender即可加载和运行VLA。

```python
from load_scene import load_scene
model, data = load_scene(8)
from bench_env import PickUpTestTubeEnv
env = PickUpTestTubeEnv(image_observations=True)
obs, info = env.reset(options={"episode_id": 8})
# obs: 14D proprio、front/left/right 240x320 RGB、instruction、time。
# action: 左6关节+夹爪，右6关节+夹爪，绝对关节目标rad。
# 左7维忽略；右夹爪g∈[-3.4,0]，每指距离=-g*0.044/3.4m。
# obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

也可直接加载episodes/episode_000008.xml并调用mj_resetDataKeyframe(model,data,0)。策略15Hz/命令60Hz/物理600Hz；滤波、限幅、力上限等按原ARX控制器。VLA批次接口32步预测、执行16步，最多32chunks。详见bench_env.py、policies.py、evaluate.py。

```sh
python verify_scene_bundle.py --render --output outputs/scenes.json
python verify.py --render --output outputs/contract.json
python evaluate.py --policy recorded --episodes 0 1 2 3 4 5 6 7 8 9 --state-only --output outputs/replay
python evaluate.py --policy your_module:make_policy --episodes 8 --max-steps 512 --output outputs/vla
```

## 文件

- scene/：权威MJCF、全部网格/纹理资源、材质、集合层级、相机、光照与物理参数JSON。
- episodes/：十个独立可加载XML、完整初始qpos/qvel/ctrl与物体位姿NPZ、卡槽和相机JSON。
- reference/：原始30Hz动作、显式裁剪后的15Hz策略输入、对应源索引。原始action为下一帧state代理，不能视为真实电机力矩。
- rollouts/：本轮真实动作解算的30Hz状态与物理检查；只用于复核，VLA执行不依赖这些未来状态。
- videos/：十个960×528、30fps视频，上真机/下MuJoCo，三列front/left/right，严格对应源帧时间；index.html可本地播放。
- refinement/、validation/、provenance/：冻结评分协议、全部候选处置、全量gate、SAM失败样例、验证结果、原md与构建源代码。

文档未给惯性COM/主轴坐标系、具体接触geom摩擦分配等细节，沿用上次包已披露的选择；见provenance/changes.json及arx_physics.md。保留每段机器人初态，不强制套用md中的单一初始角。原始夹爪少量超出[-3.4,0]的读数只在离线适配器中裁剪，live接口仍严格检查。

本包可作为VLA评测环境使用，但本轮只完成动作回放与real/sim重建指标验证，没有运行训练好的VLA。所有21段参与开发，不能据此声称泛化、抓取成功率或近乎一致的真实物理。光栅化透明玻璃与真机折射、固定机器人模型/控制差异仍会留下误差。

视频三列使用同名相机安装与同步时间戳；腕部相机跟随各自机器人轨迹，因此动作跟踪差异也会体现为腕部视角差异。评测没有使用未来真机位姿去覆盖模拟中的物体状态。

refinement/action_semantics.json记录逐段action语义检测与夹爪裁剪数。下一帧state代理可能已经包含真机控制环的效果，再应用md规定的滤波与限幅可能增加跟踪滞后；本轮保持机器人控制规则固定。当前数据不足以把回放误差完全归因于物体物理参数。
'''


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['export','videos','validate','archive','all']);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    if a.mode=='all':
        export(a);videos(a);validate(a);archive(a)
    else:globals()[a.mode](a)
