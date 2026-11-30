"""Render selected archived inspection media on H20; no simulator interaction."""
from collections import Counter
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

BASE=Path('/opt/zetta-rsr/code/rax/runtime')
OUT=Path('/opt/zetta-rsr/code/rax/artifacts/pen-zeva-inspection-20261120')
OUT.mkdir(parents=True,exist_ok=True)
VIEWS=('front_rgb','left_rgb','right_rgb')
SIZE=(960,380)


def font(size):
    try:return ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:return ImageFont.load_default()


def records(name,max_steps=None):
    root=BASE/name/'agent-workspace/runtime/frames'
    rows=[json.loads(line) for line in (root/'index.jsonl').read_text().splitlines()]
    if max_steps is not None:
        rows=[r for r in rows if r['metadata']['robot_state']['steps']<=max_steps]
    return root,rows


def render(root,row,kind):
    meta=row['metadata'];state=meta['robot_state'];step=state['steps']
    result=Image.new('RGB',SIZE,'#101827');draw=ImageDraw.Draw(result)
    title='Current simulation / gripper diagnostic' if kind=='diagnostic' else 'Checked VLA controller / Hybrid02'
    draw.text((12,8),title,font=font(20),fill='white')
    draw.text((640,12),f'Step {step} | sim {meta["simulation_time_s"]:.2f} s',font=font(16),fill='#b9d8ff')
    for i,(view,label) in enumerate(zip(VIEWS,('Front','Left wrist','Right wrist'))):
        draw.text((i*320+12,44),label,font=font(17),fill='white')
        with Image.open(root/row['images'][view]) as im:
            result.paste(im.convert('RGB').resize((320,240)),(i*320,76))
    if kind=='diagnostic':
        phase='Parked baseline' if step==0 else ('Right CLOSE (0)' if step<=60 else 'Left OPEN (1)' if step<=120 else 'Left CLOSE (0)' if step<=180 else 'Right OPEN (1)')
        grips=state['grippers']
        left=1000*grips['left']['joint_separation_m'];right=1000*grips['right']['joint_separation_m']
        lines=[f'Agent diagnostic: {phase}',f'Measured native joint separation: left {left:.3f} mm / right {right:.3f} mm']
    else:
        lines=[f'Automatic motion: arx.zeva | completed chunks {step//30}/10',
               'Image + Gemini + RGB-D checks at steps 0, 90, 180, 270, 300; no evaluator in controller.']
    for y,line in zip((324,350),lines):draw.text((12,y),line,font=font(16),fill='#d2dfed')
    return result


def video(root,rows,path,kind,start,end):
    # Hold archived samples on a uniform simulation clock; no invented motion.
    rows=sorted(rows,key=lambda r:(r['metadata']['simulation_time_s'],r['sequence']))
    fps=2
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo',
             '-pix_fmt','rgb24','-s',f'{SIZE[0]}x{SIZE[1]}','-r',str(fps),'-i','-',
             '-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
             '-movflags','+faststart',str(path)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE)
    index=0
    try:
        for i in range(round((end-start)*fps)+1):
            target=start+i/fps
            while index+1<len(rows) and rows[index+1]['metadata']['simulation_time_s']<=target+1e-7:index+=1
            proc.stdin.write(render(root,rows[index],kind).tobytes())
    finally:
        proc.stdin.close()
    if proc.wait():raise RuntimeError('Video encoder failed')


def main():
    diagnostic='pen-zeva-hybrid04-20261119'
    root,rows=records(diagnostic)
    snapshot=next(r for r in rows if r['sequence']==941)
    render(root,snapshot,'diagnostic').save(OUT/'current-three-view.png')
    doc=json.loads((BASE/diagnostic/'agent-workspace/output/gripper-actuation-diagnostic.json').read_text())
    first=int(doc['initial']['frame_id'].split(':')[-1])
    last=int(doc['actions'][-1]['after']['frame_id'].split(':')[-1])
    selected=[r for r in rows if first<=r['sequence']<=last]
    video(root,selected,OUT/'gripper-diagnostic-three-view.mp4','diagnostic',
          selected[0]['metadata']['simulation_time_s'],selected[-1]['metadata']['simulation_time_s'])
    controller='pen-zeva-hybrid02-20261119'
    root,rows=records(controller,300)
    video(root,rows,OUT/'checked-vla-hybrid02-three-view.mp4','controller',
          rows[0]['metadata']['simulation_time_s'],max(r['metadata']['simulation_time_s'] for r in rows))
    report=json.loads((BASE/controller/'agent-workspace/output/checked-vla-controller-20261119-231655.json').read_text())
    counts=Counter(action['provenance']['tool'] for action in report['actions'])
    counts.update(arx_observe=len(report['checks']),gemini_generate=report['gemini_usage']['calls'],
                  arx_pixel_to_position=sum('geometry' in item for item in report['checks']))
    summary={'controller':controller,'status':report['status'],'automatic_tool_counts':dict(counts),
             'zeva_actions':sum(a.get('executed_steps',0) for a in report['actions']),
             'gemini_usage':report['gemini_usage'],
             'current_diagnostic':diagnostic,'snapshot_frame':snapshot['frame_id'],
             'agent_diagnostic_actions':[{'tool':'arx_gripper','arm':a['arm'],'opening':a['opening'],
                                         'steps_after':a['after']['steps']} for a in doc['actions']],
             'video_note':'Archived RGB samples held on simulation clock; encoded at 2 fps without motion interpolation.'}
    (OUT/'tool-summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    for p in OUT.iterdir():print(p.name,p.stat().st_size)


if __name__=='__main__':main()
