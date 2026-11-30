"""Trusted, metadata-only task state/prefix canonicalization; no robot access."""
import json
import math
from pathlib import Path

FEATURE_VERSION=1
def normalized_prompt(text):return ' '.join(text.replace('_',' ').replace('\n',' ').split()).casefold()
def vector(value,n):
    result=[float(x) for x in value]
    if len(result)!=n or not all(math.isfinite(x) for x in result):raise ValueError('任务初态向量无效')
    return result

class TaskAnchors:
    def __init__(self,checkpoint):
        root=Path(checkpoint);info_path=root/'MODEL_INFO.json';info=json.loads(info_path.read_text()) if info_path.exists() else {}
        feature=info.get('inactive_state_preprocessing');self.enabled=bool(feature);self.anchors={};self.prompts={}
        if not self.enabled:return
        if feature.get('schema')!='task-anchor-v1' or feature.get('anchors')!='task_inactive_arm_anchors.json':raise ValueError('不支持的任务初态预处理')
        path=root/'task_inactive_arm_anchors.json'
        if path.is_symlink() or not path.is_file() or path.stat().st_size>256*1024:raise ValueError('任务初态文件无效')
        data=json.loads(path.read_text())
        if data.get('schema')!='chenfu-semantic-task-arm-anchors-v1' or data.get('selection_split')!='train_only':raise ValueError('任务初态来源无效')
        tasks={t['id']:t for t in info['tasks']}
        for task,t in tasks.items():
            prompt=normalized_prompt(t['prompt'])
            if prompt in self.prompts:raise ValueError('模型任务指令重复')
            self.prompts[prompt]=task
            arms=t.get('active_arms')
            if arms==['left','right']:continue
            if arms not in [['left'],['right']]:raise ValueError('模型未声明任务工作臂')
            a=data['tasks'][task];arm='left' if arms==['right'] else 'right'
            if a.get('task')!=task or a.get('arm')!=arm or a.get('split')!='train':raise ValueError('任务初态与工作臂不匹配')
            q=vector(a['joints_gripper'],7);eef=vector(a['eef'],7)
            if abs(sum(x*x for x in eef[3:])-1)>1e-3:raise ValueError('任务初态四元数无效')
            self.anchors[task]=dict(arm=arm,joints_gripper=q,eef=eef)
        if set(data['tasks'])!=set(self.anchors):raise ValueError('模型任务初态集合不匹配')

    def for_prompt(self,prompt):
        task=self.prompts.get(normalized_prompt(prompt))
        if task is None:raise ValueError('此模型需要使用任务列表中的训练指令，无法为未知指令选择固定初态')
        return self.anchors.get(task)

    def state(self,value,prompt):
        if not self.enabled:return list(value)
        result=vector(value,17);anchor=self.for_prompt(prompt)
        if anchor:
            off=0 if anchor['arm']=='left' else 7;result[off:off+7]=anchor['joints_gripper']
        return result

    def prefix(self,value,prompt):
        if not self.enabled:return [list(row) for row in value]
        if len(value)!=50:raise ValueError('RTC 前缀长度无效')
        result=[vector(row,16) for row in value];anchor=self.for_prompt(prompt)
        if anchor:
            off=0 if anchor['arm']=='left' else 8
            for row in result:row[off:off+8]=anchor['eef']+[anchor['joints_gripper'][6]]
        return result
