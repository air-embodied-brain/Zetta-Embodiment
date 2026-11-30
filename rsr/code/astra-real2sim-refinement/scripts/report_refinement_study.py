"""Publish factual 30-episode results from gates, audits and explicit stopping review."""
import argparse,json
from pathlib import Path
import numpy as np
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def summary(e):
 return {'mean_loss':e['mean_loss'],'psnr_db':e['psnr'],'ssim':e['ssim'],'label_iou':float(np.mean([x['mask_iou'][0] for x in e['episodes']])),'rack_iou':float(np.mean([x['mask_iou'][1] for x in e['episodes']]))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);st=read(a.run/'state.json');scene=read(a.run/'revisions'/st['accepted_revision']/'scene.json');ev=read(Path(st['accepted_evaluation'])/'evaluation.json');baseline=read('runs/pickup_refinement_30_v4/evaluations/baseline/evaluation.json');ledger=read(a.output/'candidate_ledger.json');stop=read(a.output/'stopping_review.json') if (a.output/'stopping_review.json').exists() else {'status':'ongoing'}
 result={'canonical_run':str(a.run.resolve()),'revision':st['accepted_revision'],'protocol_hash':ev['protocol_hash'],'episodes':list(range(30)),'timestamps':sum(e['frames'] for e in ev['episodes']),'view_frames':sum(e['frames'] for e in ev['episodes'])*3,'action_transitions':sum(e['frames']-1 for e in ev['episodes']),'links':len(scene['links']),'sam_baseline':summary(baseline),'current':summary(ev),'counts':ledger['counts'],'stop':stop,'lighting':scene.get('lighting'),'cameras':scene.get('cameras'),'worst_windows':ev['worst_windows'][:8],'limitations':['30 development episodes; no held-out generalization estimate','Weak SAM2/color visible-surface masks, not full-object ground truth','Action is a next-state feedback proxy; inactive left-arm state is a fixed seed prior','Finite-force MuJoCo dynamics; inherited whole-arm/self-collision limitations','Gate image metrics use MuJoCo; Blender is a synchronized state-rendering bridge','Accepted target contact proxy models the exterior; internal insertion and liquid interactions are unvalidated','Any exhausted search is scoped to evidence-supported parameter neighborhoods and gate thresholds, not all possible scenes']};atomic_json(a.output/'summary.json',result)
 diagnostics=[]
 for e in ev['episodes']:
  with np.load(Path(st['accepted_evaluation'])/f"episode_{e['episode']:06d}"/'rollout.npz') as z:
   i=list(z['link_ids']).index('pink_labelled_target_tube');height=z['position'][:,i,2];diagnostics.append({'episode':e['episode'],'maximum_lift_m':float(height.max()-height[0]),'final_lift_m':float(height[-1]-height[0]),'last_second_height_std_m':float(np.std(height[-30:]))})
 result['lift_diagnostics']={'episodes':diagnostics,'maximum_over_8cm':sum(e['maximum_lift_m']>.08 for e in diagnostics),'final_over_8cm':sum(e['final_lift_m']>.08 for e in diagnostics),'note':'Only simulation world-height diagnostics. The robot can lower a grasped tube, so final height is not a retention/success criterion.'};atomic_json(a.output/'summary.json',result)
 before=result['sam_baseline'];after=result['current'];rows=['# 30 个 episode 的 real-to-sim refinement','',f"运行仓库：`{Path.cwd()}`",'',f"当前场景：`{st['accepted_revision']}`",'',f"状态：{stop['status']}。前 30 个完整 episode，{result['timestamps']} 个时间戳、{result['view_frames']} 张视角帧、{result['action_transitions']} 次 action transition。",'', '| 指标 | SAM 协议基线 | 当前场景 |','|---|---:|---:|']
 for key,label in [('mean_loss','综合误差 ↓'),('psnr_db','PSNR / dB ↑'),('ssim','SSIM ↑'),('label_iou','粉色标签 IoU ↑'),('rack_iou','黄色支架 IoU ↑')]:rows.append(f'| {label} | {before[key]:.6f} | {after[key]:.6f} |')
 rows+=['','表中使用同一批冻结 SAM 弱标注。version 5 升级时，相对其直接来源 a539 场景的物理/相机数组完全一致，升级损失差小于 1e-8；a539 已包含此前的优化，并非表中 SAM 基线。更早的 HSV 分数不能直接与本表比较。','',f"已记录 {result['counts']['completed_sampled_candidates']} 个完成的候选探测、{result['counts']['full_gates']} 次完整 gate，其中 {result['counts']['passed_gates']} 次通过。计数包含历史协议与分支，不等同于独立最终采纳数。",'', '每次采纳需要全部 30 个 episode 的逐帧 gate；采样筛查不等于采纳。综合损失权重为 mask 0.7、图像 0.3；最低收益 0.0002，episode/最差窗口回归上限分别为 0.015/0.03，并检查接触穿透、数值警告和力限。','', '运行与证据：','',f"- 场景、MJCF 和 link 参数：`{a.run.resolve()}/revisions/{st['accepted_revision']}`",f"- 全量轨迹和指标：`{st['accepted_evaluation']}`",f"- 候选、gate、停止复核：`{a.output.resolve()}`",'', '限制：这 30 段属于优化用数据；当前 mask 是可见彩色表面弱标注，action 是下一帧关节状态代理。残余遮挡、相机/机械臂标定与动力学误差仍在，不能据此宣称真机等价、全局收敛或真实抓取成功。']
 rows+=['','指标口径：有有效 mask 时使用 0.7 mask + 0.3 photometric；没有有效 mask 的帧只使用 photometric。gate 的最差 1 秒窗口基于三视角平均帧损失；展示图选择该窗口误差最大的视角。它不是逐视角都改善的保证。']
 rows+=['',f"仿真运动诊断：最大抬升超过 8 cm 为 {result['lift_diagnostics']['maximum_over_8cm']}/30，末帧仍超过 8 cm 为 {result['lift_diagnostics']['final_over_8cm']}/30。这不是经过真机标注验证的任务成功率。"]
 retention_path=a.output/'grasp_retention_diagnostics.json'
 if retention_path.exists():
  result['grasp_retention_diagnostics']=read(retention_path);atomic_json(a.output/'summary.json',result)
  rows+=['','末帧世界高度不能判断脱落：机器人可主动降低仍被夹住的试管。另记录夹爪相对位姿与末段几何接触，见 `grasp_retention_diagnostics.json`；它同样不是经过真机标注验证的成功率。']
 rows+=['','目标试管保留外部抓取用实心碰撞近似；后排倒置试管使用空心碰撞代理。目标管内插入、液体交互没有验证。','', '详细修改与停止依据见 `refinement_decisions.md`、`stopping_review.json` 和原始 gate。']
 (a.output/'results.md').write_text('\n'.join(rows)+'\n');print('REPORT',a.output/'results.md')
if __name__=='__main__':main()
