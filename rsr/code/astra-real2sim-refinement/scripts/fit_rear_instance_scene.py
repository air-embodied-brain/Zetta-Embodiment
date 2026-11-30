"""Fit frozen real masks without changing pose, camera, controller or other links."""
import argparse,copy,json,hashlib,shutil,time,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,numpy as np,mujoco
from scripts.refine_rear_instance_masks import ROOT,RUN,OUT,BASE,TARGETS
from modeling_agent.refinement.scene import compile_scene,digest
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.data import read_episodes,sha_file
from modeling_agent.refinement.evaluation import renderer_for,render_view
from modeling_agent.refinement.metrics import mask_iou,image_metrics
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def ids(sim):
    groups=[]
    for name in TARGETS:
        bid=sim.model.body(name).id
        groups.append(np.flatnonzero((sim.model.geom_bodyid==bid)&(sim.model.geom_group==2)).tolist())
    groups.append([sim.model.geom('v_blue_external_band').id])
    return groups

def score(sim,renderer,option,groups,real,mask,valid,support):
    rgb,sm=render_view(renderer,option,sim,'front',groups)
    iou=[mask_iou(mask[k]&support,sm[k]&support) if valid[k] else None for k in range(3)]
    photo=image_metrics(real[8:76,160:216],rgb[8:76,160:216])
    # Blue appearance requires color agreement, not just its geometry identity.
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    colored=(hsv[:,:,0]>=80)&(hsv[:,:,0]<=125)&(hsv[:,:,1]>=45)&(hsv[:,:,2]>=40)
    color_iou=mask_iou(mask[2]&support,sm[2]&colored&support) if valid[2] else None
    return iou,photo,color_iou,rgb,sm

def aggregate(rows):
    means=[]
    for k in range(3):
        val=[r['iou'][k] for r in rows if r['iou'][k] is not None]
        means.append(float(np.mean(val)) if val else None)
    color=[r['blue_color_iou'] for r in rows if r['blue_color_iou'] is not None]
    return {'iou':means,'blue_color_iou':float(np.mean(color)) if color else None,
            'psnr':float(np.mean([r['photo']['psnr'] for r in rows])),
            'mse':float(np.mean([r['photo']['mse'] for r in rows])),
            'valid_counts':[sum(r['iou'][k] is not None for r in rows) for k in range(3)]}

def set_width(scene,index,width):
    result=copy.deepcopy(scene);link=next(l for l in result['links'] if l['id']==TARGETS[index])
    link['geo']['scale'][:2]=[width/12,width/12]
    return result

def band(scene,center,height,color=None):
    result=copy.deepcopy(scene);link=next(l for l in result['links'] if l['id']==TARGETS[0])
    src=Path(link['geo']['mesh_overrides']['blue_external_band']['path'])
    raw=src.read_bytes();dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    a=np.frombuffer(raw,offset=84,dtype=dtype).copy();v=a['vertices']
    old=(float(v[:,:,2].min())+float(v[:,:,2].max()))/2
    oldheight=float(v[:,:,2].max()-v[:,:,2].min())
    v[:,:,2]=(v[:,:,2]-old)*height/oldheight+center
    # Normals must follow inverse-transpose of the axial shape transform.
    a['normal'][:,:,] *= np.array([1.,1.,oldheight/height],dtype=np.float32)
    norms=np.linalg.norm(a['normal'],axis=1,keepdims=True)
    a['normal']/=np.maximum(norms,1e-12)
    data=raw[:84]+a.tobytes();h=hashlib.sha256(data).hexdigest()
    dest=ROOT/'assets/pickup_rear_instance_refinement'/('blue_'+h[:16]+'.stl')
    dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(data)
    link['geo']['mesh_overrides']['blue_external_band']={'path':str(dest),'sha256':h}
    if color is not None:
        part=next(p for p in link['texture']['parts'] if p['mesh']=='blue_external_band')
        part.update(rgba=list(color)+[1.],roughness=.8,metallic=0.)
    return result

def fit(args):
    base=read(RUN/'revisions'/BASE/'scene.json')
    es=read_episodes(read(RUN/'config.json')['dataset'],list(range(30)))
    data={}
    for e in es:
        z=np.load(OUT/'annotations'/f"episode_{e['index']:06d}.npz")
        assert np.array_equal(z['indices'],np.arange(e['length']))
        data[e['index']]={'real':z['first_rgb'],'mask':np.unpackbits(z['packed_masks'][0],axis=-1,count=320).astype(bool),
            'valid':z['valid'][0],'support':np.unpackbits(z['packed_support'][0],axis=-1,count=320).astype(bool),
            'poses':read(RUN/'observations'/f"episode_{e['index']:06d}"/'initial_state.json')['poses']}
    manifest={'method':'frozen real-only per-frame SAM masks + real RGB occlusion filter',
       'annotation_hashes':{p.name:sha_file(p) for p in sorted((OUT/'annotations').glob('episode_*.npz'))},
       'scope':'front upper visible surfaces; first frames fit; all valid temporal frames validate; all 30 episodes are development data',
       'targets':TARGETS,'base_revision':BASE,'fixed':['poses','cameras','lighting','controller','mass','solref','other links'],
       'objective_weights':{'two_object_iou':.80,'blue_region_iou':.15,'roi_mse':.05},
       'annotation_code_sha256':sha_file(ROOT/'scripts/refine_rear_instance_masks.py')}
    atomic_json(OUT/'mask_protocol.json',manifest)
    scratch=OUT/'.fit_model';records=[]
    def trial(name,scene):
        model=compile_scene(scene,scratch,verify_assets=not records);sim=Simulator(scene,model);r,o=renderer_for(sim);groups=ids(sim);rows=[]
        for e in es:
            d=data[e['index']];sim.reset(e['state'][0],d['poses'],episode_index=e['index'])
            i,p,c,_,_=score(sim,r,o,groups,d['real'],d['mask'],d['valid'],d['support'])
            rows.append({'episode':e['index'],'iou':i,'photo':p,'blue_color_iou':c})
        r.close();summary=aggregate(rows);obj=.8*np.mean(summary['iou'][:2])+.15*summary['iou'][2]-.05*summary['mse']
        record={'name':name,'revision':digest(scene),'objective':float(obj),'summary':summary,'episodes':rows}
        records.append(record);atomic_json(OUT/'fit_trials.json',records)
        print('FIT',name,summary['iou'],summary['blue_color_iou'],flush=True)
        return record
    baseline=trial('baseline',base);current=copy.deepcopy(base)
    for k,widths in enumerate([[16.2,18,20,22,24,26,28],[15,17,19,21,23,25,27]]):
        options=[]
        for w in widths:
            sc=set_width(current,k,w);rec=trial('width'+str(k+3)+'_'+str(w).replace('.','p'),sc);options.append((rec,sc,w))
        best=max(options,key=lambda x:(x[0]['summary']['iou'][k],x[0]['objective']))
        current=best[1]
        print('SELECT_WIDTH',k+3,best[2],flush=True)
    geom=copy.deepcopy(current);gr=trial('geometry_selected',geom)
    alternatives=[]
    for center in [.085,.0925,.100,.1075,.115]:
        for height in [.010,.014,.020,.026]:
            sc=band(geom,center,height);rec=trial('band_'+str(center)+'_'+str(height),sc);alternatives.append((rec,sc,center,height))
    best=max(alternatives,key=lambda x:(x[0]['summary']['iou'][2],x[0]['objective']))
    current=best[1];center,height=best[2:];colors=[[.1283540386,.6180314265,.7220273482],[.08,.42,.70],[.07,.35,.50],[.12,.50,.62],[.15,.65,.85]]
    palette=[]
    for j,color in enumerate(colors):
        sc=band(current,center,height,color);rec=trial('color_'+str(j),sc);palette.append((rec,sc,color))
    best=max(palette,key=lambda x:(x[0]['summary']['blue_color_iou'],-x[0]['summary']['mse']))
    final=best[1];dest=OUT/'candidate';compile_scene(final,dest)
    selection={'base_revision':BASE,'candidate_revision':digest(final),'geometry_summary':gr['summary'],'first_frame_before':baseline['summary'],'first_frame_after':best[0]['summary'],
      'widths_mm':[12*next(l for l in final['links'] if l['id']==n)['geo']['scale'][0] for n in TARGETS],
      'band_center_local_m':center,'band_height_m':height,'band_rgba':best[2]+[1.],'temporal_and_physical_gate_pending':True}
    atomic_json(OUT/'selection.json',selection)
    shutil.rmtree(scratch);print('FIT_SELECTED',selection,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit']);a=p.parse_args();fit(a)
if __name__=='__main__':main()
