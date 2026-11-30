"""Read completed 30-episode gates into a compact human review; never adopt changes."""
import argparse,json
from datetime import datetime
from pathlib import Path

PREFIXES={'pickup_refinement_30':'O','pickup_refinement_30_active':'A','pickup_refinement_30_search':'S','pickup_refinement_30_contact':'C','pickup_refinement_30_v5_active':'V'}
DESCRIPTIONS={
'O-01':'环境光 0.4 → 0.2',
'A-01':'前相机世界 Z +1 cm',
'A-02':'目标管初始 Z +3 mm',
'A-03':'固定支架、按孔位初始化试管',
'A-04':'按孔位初始化，并将两根高邻管半径缩小 10%',
'S-01':'目标管粉色标签上移 20 mm',
'S-02':'联合调整左右腕部相机、主光位置、玻璃透明度和左臂颜色',
'S-03':'左相机视场扩大、右相机平移、环境光增强、支架提亮',
'S-04':'单独扩大右相机视场',
'C-01':'时间步 1/1920 s、200 次求解迭代、接触时间常数 4 ms、阻尼比 1.5',
'V-01':'六根试管使用空心复合碰撞代理',
'V-02':'左相机 Y +5 mm、右相机视场 +1.5°、标签高度 +10%',
'V-03':'右相机 Z +5 mm',
'V-04':'右相机 X +5 mm',
'V-05':'前相机 Y −2.5 mm、右相机 Z +2.5 mm、标签高度 −5%',
'V-06':'支架局部 Y 尺寸 +2%，同步支撑相关初始化',
'V-07':'目标管外部抓取碰撞代理半径 −2%，solref=[0.004,1.5]；其余管保留空心',
'V-08':'主光/相机灯镜面反射、支架颜色、左臂亮度联合修改',
'V-09':'左相机视场 +0.75°、右相机 Y −2.5 mm',
'V-10':'左相机 Y +2.5 mm、右相机 Z +2.5 mm',
'V-11':'标签上移 0.625 mm、右相机局部 Z 旋转 +0.375°、前相机视场 −0.375°',
'V-12':'标签高度 −10%',
'V-13':'目标管初始 Z +1.5 mm',
'V-14':'前相机 X 平移和标签下移联合修改',
'V-15':'前相机 X +2.5 mm',
'V-16':'单独将左相机视场扩大 0.375°',
'V-17':'九组相机、材质、灯光修改联合测试',
'V-18':'V-17 去掉右相机视场修改，保留另外八组修改',
'V-19':'左相机 Y +1.25 mm',
'V-20':'左相机视场 +0.375°',
'V-21':'组合提亮桌面/墙面/主光、压暗标签/左臂；移除环境光和相机灯修改',
'V-22':'环境光与桌面亮度联合增加',
'V-23':'组合修改桌面/相机灯/标签/主光/左臂；移除环境光和墙面修改',
'V-24':'桌面亮度与相机灯强度联合增加',
'V-25':'左相机 Y +2.5 mm 与视场 +0.75° 联合修改',
'V-26':'左相机 Y 再增加 1.25 mm',
}

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('reports/pickup_refinement_30'));a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 rows=[]
 for run in Path('runs').glob('pickup_refinement_30*'):
  for path in (run/'requests').glob('request_*/gate.json'):
   gate=json.loads(path.read_text());response=json.loads((path.parent/'response.json').read_text())
   key=PREFIXES.get(run.name,run.name)+'-'+f'{int(path.parent.name.split("_")[-1]):02d}'
   rows.append({'id':key,'description':DESCRIPTIONS.get(key,response['rationale']),'run':str(run.resolve()),'request':path.parent.name,'gate':gate,'evidence':str(path.resolve()),'rationale':response['rationale'],'mtime':path.stat().st_mtime})
 rows.sort(key=lambda r:r['mtime']);accepted=sum(r['gate']['accepted'] for r in rows)
 state=json.loads(Path('runs/pickup_refinement_30_v5_active/state.json').read_text())
 result={'as_of':datetime.now().astimezone().isoformat(),'scope':'30-episode continuation only; completed full-frame gates, excluding sampled probes','full_gates':len(rows),'accepted':accepted,'rejected':len(rows)-accepted,'current_revision':state['accepted_revision'],'gates':rows}
 (a.output/'gate_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 lines=['# 30 个 episode 的完整 gate 记录','',f"截至 {result['as_of']}：**{len(rows)} 次完整 gate，{accepted} 次采纳，{len(rows)-accepted} 次拒绝**。",'','这是状态快照；运行中的后续 gate 不计入。O/A/S/C/V 分别对应原始、初始标定、SAM、接触参数分支和当前 v5 阶段；编号为该阶段 request 编号。','', '| Gate | 修改 | 结果 | 全量损失下降 | 拒绝原因 |','|---|---|---|---:|---|']
 for r in rows:
  g=r['gate'];reason='；'.join(g['reasons']) or '—';lines.append(f"| {r['id']} | {r['description'].replace('|','/')} | {'采纳' if g['accepted'] else '拒绝'} | {g['improvement']:+.9f} | {reason} |")
 lines+=['','每次收益相对于其自己的来源场景；历史 HSV 与 SAM 评分协议不同，不能跨协议直接相加。后续采纳可覆盖此前参数；例如目标管最终使用外部抓取碰撞代理，其余管仍空心。','', '当前采纳条件：全量平均损失至少下降 0.0002；单 episode/最差窗口退化不超过 0.015/0.03；接触穿透、数值警告、执行器力限和数据完整性通过检查。综合损失权重 mask 0.7、图像 0.3。','', 'mask 为 SAM/颜色辅助的可见表面弱标注。全量图像指标来自 MuJoCo；Blender 用于同步渲染检查。30 段均为优化数据，不能据此宣称真机等价或泛化成功。','',f"当前场景：`{state['accepted_revision']}`",'', '每条 gate 的原始路径、完整理由和场景哈希见 `gate_review.json`。']
 (a.output/'gate_review.md').write_text('\n'.join(lines)+'\n');print('GATE_REPORT',len(rows),accepted)
if __name__=='__main__':main()
