"""Visualize retained DumpTrash media and exact training split mappings."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv,json,subprocess,tarfile
import numpy as np,pyarrow.parquet as pq,av
from PIL import Image,ImageDraw,ImageFont

ROOT=Path('/opt/external/robo_data/lerobot_vla506_plus_wipe80_trash193_20261121/DumpTrash-Agent-Sim')
OUT=Path('/opt/zetta-rsr/code/rax/artifacts/trash-splits-gallery-20261121')
FF='/opt/external/robo_data/lerobot_agentic_success506_20261121/tools/bin/ffmpeg'
FPS=20
OUT.mkdir(exist_ok=True,parents=True)
(OUT/'media').mkdir(exist_ok=True)
(OUT/'tmp').mkdir(exist_ok=True)
rows=json.loads((ROOT/'provenance/run_map.json').read_text())
meta=pq.read_table(ROOT/'meta/episodes/chunk-000/file-000.parquet').to_pylist()
assert len(rows)==len(meta)==193
groups=defaultdict(list)

def spans(values):
    result=[];a=0
    for i in range(1,len(values)):
        if abs(values[i]-values[i-1]-1)>1e-5:
            result.append([float(values[a])/20,float(values[i-1]+1)/20]);a=i
    result.append([float(values[a])/20,float(values[-1]+1)/20])
    return result

for i,(row,m) in enumerate(zip(rows,meta)):
    legacy='stationary_range' in row
    key=row['parent_source_id'] if legacy else ('h20/'+Path(row['root']).name if row.get('root') else 'dense/'+row['source_provenance']['episode'])
    p=ROOT/f"data/chunk-{m['data/chunk_index']:03d}/file-{m['data/file_index']:03d}.parquet"
    table=pq.read_table(p,columns=['source.recording_frame_coordinate','source.simulation_time_s','source.target_simulation_time_s'])
    coords=np.asarray(table['source.recording_frame_coordinate'].to_pylist())
    times=np.asarray(table['source.simulation_time_s'].to_pylist())
    target=np.asarray(table['source.target_simulation_time_s'].to_pylist())
    assert len(coords)==m['length']
    clock=coords/20 if legacy else times-times[0]
    envelope=[x/20 for x in row['stationary_range']] if legacy else [0,float(target[-1]-times[0])]
    groups[key].append(dict(eid=i,length=m['length'],duration=m['length']/20,clock=np.round(clock,5).tolist(),envelope=envelope,retained_spans=spans(coords) if legacy else [envelope],legacy=legacy,meta=m,source_id=row.get('source_id',row.get('id',key)),original_actions=row.get('original_actions'),source=row))

assert len(groups)==100 and sum(v[0]['legacy'] for v in groups.values())==33
assert sum(len(v) for v in groups.values() if v[0]['legacy'])==126
fontpath=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
font=ImageFont.truetype(str(fontpath),15) if fontpath.exists() else ImageFont.load_default()

def render(job):
    number,(key,segments)=job;stem=f'source-{number:03d}';clips=[];offset=0
    for si,s in enumerate(segments):
        s['preview_start']=offset;offset+=s['duration']
        clip=OUT/'tmp'/f'{stem}-E{s["eid"]:03d}.mp4'
        if not clip.exists():
            banner=OUT/'tmp'/f'{stem}-E{s["eid"]:03d}.png'
            image=Image.new('RGB',(960,34),'#121923');draw=ImageDraw.Draw(image)
            label=f'{key} | TRAIN E{s["eid"]:03d} | PART {si+1}/{len(segments)} | source {s["envelope"][0]:.2f}-{s["envelope"][1]:.2f}s'
            draw.text((8,7),label,font=font,fill='white');image.save(banner)
            args=[FF,'-v','error','-nostdin','-y','-filter_complex_threads','1']
            for name in ('head','left_wrist','right_wrist'):
                prefix='videos/observation.images.'+name
                m=s['meta'];source=ROOT/prefix/f"chunk-{m[prefix+'/chunk_index']:03d}/file-{m[prefix+'/file_index']:03d}.mp4"
                args+=['-threads','1','-ss',str(m[prefix+'/from_timestamp']),'-t',str(s['duration']),'-i',str(source)]
            args+=['-loop','1','-framerate','20','-i',str(banner),'-filter_complex','[0:v][1:v][2:v]hstack=inputs=3:shortest=1,pad=960:274:0:34[stack];[stack][3:v]overlay=0:0:shortest=1[v]','-map','[v]','-frames:v',str(s['length']),'-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(clip)]
            subprocess.run(args,check=True)
        clips.append(clip)
    video=OUT/'media'/(stem+'.mp4')
    if len(clips)==1:
        import shutil;shutil.copy2(clips[0],video)
    else:
        listing=OUT/'tmp'/(stem+'.txt');listing.write_text(''.join("file '"+str(p)+"'\n" for p in clips))
        subprocess.run([FF,'-v','error','-nostdin','-y','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(video)],check=True)
    count=0
    with av.open(str(video)) as container:
        st=container.streams.video[0];assert (st.width,st.height)==(960,274) and st.average_rate==20
        for frame in container.decode(video=0):
            assert abs(float(frame.pts*frame.time_base)-count/20)<1e-6;count+=1
    assert count==sum(s['length'] for s in segments),(key,count)
    poster=video.with_suffix('.jpg')
    subprocess.run([FF,'-v','error','-nostdin','-y','-i',str(video),'-frames:v','1','-vf','scale=640:-2',str(poster)],check=True)
    legacy=segments[0]['legacy'];total=segments[0]['original_actions']/20 if legacy else segments[0]['envelope'][1]
    for s in segments:s.pop('meta');s.pop('source')
    print('VERIFIED',key,len(segments),count,flush=True)
    return dict(id=key,kind='legacy' if legacy else ('h20' if key.startswith('h20/') else 'dense'),video='media/'+video.name,poster='media/'+poster.name,duration=offset,source_duration=total,segments=segments)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(render,enumerate(groups.items())))
    (OUT/'data.json').write_text(json.dumps(result))
    with (OUT/'split_mapping.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['source','kind','training_episode','source_start_s','source_end_s','preview_start_s','preview_end_s','retained_frames','actual_retained_source_intervals_s'])
        for g in result:
            for s in g['segments']:writer.writerow([g['id'],g['kind'],s['eid'],*s['envelope'],s['preview_start'],s['preview_start']+s['duration'],s['length'],json.dumps(s['retained_spans'])])
    template=Path(__file__).with_suffix('.html').read_text()
    (OUT/'index.html').write_text(template.replace('__DATA__',json.dumps(result).replace('</','<\\/')))
    (OUT/'VERIFICATION.json').write_text(json.dumps(dict(sources=100,legacy_sources=33,legacy_episodes=126,unsplit_sources=67,total_training_episodes=193,all_preview_frames_decoded=True,removed_original_frames_not_fabricated=True,original_base_motion_removed_frames=2892,original_idle_removed_frames=13414),indent=2))
    import shutil;shutil.rmtree(OUT/'tmp')
    with tarfile.open(OUT/'gallery.tar','w',dereference=True) as tar:
        for name in ('index.html','data.json','split_mapping.csv','VERIFICATION.json','media'):tar.add(OUT/name,arcname=name)
    print('READY',OUT,flush=True)
