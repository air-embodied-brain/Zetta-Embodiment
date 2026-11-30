"""Publish an explicit requested-geometry selection, preserving the original gate."""
import argparse,hashlib,json
from datetime import datetime
from pathlib import Path
from modeling_agent.refinement.cli import verify_protocol
from modeling_agent.refinement.metrics import regression_gate
from modeling_agent.refinement.scene import digest
from modeling_agent.storage import atomic_json
ORDER=['other_test_tube_0','other_test_tube_1','other_test_tube_3','other_test_tube_2']
def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--request',required=True);p.add_argument('--roi-report',type=Path,required=True);p.add_argument('--case',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--requested-dimensions',type=Path);p.add_argument('--previous-request');p.add_argument('--test-only',action='store_true');a=p.parse_args();a.run=a.run.resolve();a.output.mkdir(parents=True,exist_ok=True);folder=a.run/'requests'/a.request;req=read(folder/'request.json');gate=read(folder/'gate.json');evpath=a.run/'evaluations'/a.request;ev=read(evpath/'evaluation.json');base=read(Path(req['evaluation'])/'evaluation.json');cfg=read(a.run/'config.json');ph=verify_protocol(a.run);expected=regression_gate(base,ev,cfg['gate']);assert all(gate[k]==expected[k] for k in expected);assert ev['protocol_hash']==ph
 if not a.test_only:assert set(expected['reasons']) <= {'insufficient_improvement'},expected
 old=read(a.run/'revisions'/gate['base_revision']/'scene.json');new=read(a.run/'revisions'/gate['candidate_revision']/'scene.json');assert digest(new)==gate['candidate_revision'];oldlinks={l['id']:l for l in old['links']};newlinks={l['id']:l for l in new['links']};changes=[]
 for name in ORDER:
  b=oldlinks[name]['geo']['scale'];c=newlinks[name]['geo']['scale'];assert c[0]>b[0] and c[1]>b[1] and c[2]==b[2];changes.append({'link':name,'before_scale':b,'after_scale':c,'diameter_before_mm':12*b[0],'diameter_after_mm':12*c[0],'radial_increase_percent':100*(c[0]/b[0]-1),'contact_solref':newlinks[name]['physics']['solref'],'mass_kg':newlinks[name]['physics']['mass_kg']})
 assert old['cameras']==new['cameras'] and old['lighting']==new['lighting'] and old['controller']==new['controller']
 assert old.get('episode_initialization')==new.get('episode_initialization') and old.get('initialization_model')==new.get('initialization_model')
 for name in oldlinks:
  if name not in ORDER:assert oldlinks[name]==newlinks[name],name
 roi=read(a.roi_report);rb=roi['cases']['baseline'];rc=roi['cases'][a.case];assert [x['episode'] for x in rc['episodes']]==list(range(30));assert rc['mean']['mse']<rb['mean']['mse'] and rc['mean']['ssim']>rb['mean']['ssim'];assert rc['mean']['blue_color_proxy_iou']>rb['mean']['blue_color_proxy_iou'] and rc['mean']['sim_visible_blue_pixels']>0
 review={'selected_for_user_request':True,'selection_type':'explicit_user_requested_geometry_texture_revision','reviewed_at':datetime.now().astimezone().isoformat(),'user_instruction':'Increase the four rear simulated tube widths, especially second and third; refine the low blue mark on the third tube. User clarified that simulation is too thin.','base_revision':gate['base_revision'],'candidate_revision':gate['candidate_revision'],'request':a.request,'case':a.case,'automatic_gate_accepted':gate['accepted'],'automatic_gate':gate,'remaining_guardrail_failures':[],'all_original_non_improvement_guardrails_passed':True,'selection_reason':'User-requested geometry/mark constraints and supplementary rear ROI improve; the unchanged original objective is reported independently. This selection does not convert a rejected original gate into an accepted gate.','roi_before':rb['mean'],'roi_after':rc['mean'],'roi_scope':roi['scope'],'changes_front_left_to_right':changes,'blue_mark':{'link':ORDER[2],'local_center_before_m':.125,'local_center_after_m':.100,'world_center_before_m':.0625,'world_center_after_m':.0875,'height_m':.014,'material':'cyan scalar RGBA on thin surface mesh; not a bitmap texture'},'source_protocol_hash':ph,'episode_count':len(ev['episodes']),'state_frames':sum(x['frames'] for x in ev['episodes']),'view_frames':sum(x['frames'] for x in ev['episodes'])*3,'broad_search_remains_paused':True,'mass_note':'Estimated masses retained; compiler transforms inertia consistently with radial geometry. Contact time constant/damping are engineering priors.'}
 if a.requested_dimensions:
  requested=read(a.requested_dimensions)
  assert requested['front_left_to_right']==ORDER
  assert all(abs(c['diameter_after_mm']-d)<1e-9 for c,d in zip(changes,requested['diameters_mm']))
  review['user_instruction']='Set rear nominal diameters from front-view left to right to '+str(requested['diameters_mm'])+' mm; retain current third-tube blue mark and contact parameters, and test all 30 episodes.'
  review['requested_dimensions']=requested
 if a.previous_request:
  prev=read(a.run/'evaluations'/a.previous_request/'evaluation.json')
  previous_gate=read(a.run/'requests'/a.previous_request/'gate.json')
  review['comparison_to_previous_requested_version']={'previous_revision':previous_gate['candidate_revision'],'previous_request':a.previous_request,'regression_gate':regression_gate(prev,ev,cfg['gate']),'mean_psnr_before':prev['psnr'],'mean_psnr_after':ev['psnr'],'mean_ssim_before':prev['ssim'],'mean_ssim_after':ev['ssim']}
 if a.test_only:
  review.update(selected_for_user_request=False,exported_for_testing=True,selection_type='user_dimensions_test_candidate_not_adopted',selection_reason='Export the exactly requested dimensions and actual test results without adopting this candidate. Original failed gate and all guardrail failures remain visible.',remaining_guardrail_failures=[x for x in expected['reasons'] if x!='insufficient_improvement'],all_original_non_improvement_guardrails_passed=not any(x!='insufficient_improvement' for x in expected['reasons']))
 atomic_json(a.output/'selection_review.json',review);h=hashlib.sha256((a.output/'selection_review.json').read_bytes()).hexdigest();state={'status':'waiting_for_agent','accepted_revision':gate['candidate_revision'],'accepted_evaluation':str(evpath),'selection_basis':review['selection_type'],'selection_review_sha256':h,'canonical_automatic_revision':read(a.run/'state.json')['accepted_revision'],'refinement_scope':'user-directed rear tube geometry, lower third-tube cyan marking and associated contact prior'};state['status']='evaluated_test_candidate' if a.test_only else 'waiting_for_agent';state['refinement_scope']='Exact user dimensions test; not adopted' if a.test_only else state['refinement_scope'];atomic_json(a.output/'release_state.json',state)
 if not a.test_only:atomic_json(Path('reports/pickup_refinement_30/current_scene_selection.json'),{'selection_review':str((a.output/'selection_review.json').resolve()),'state_file':str((a.output/'release_state.json').resolve()),'revision':state['accepted_revision'],'automatic_gate_accepted':gate['accepted']})
 print('USER_GEOMETRY_TEST_EXPORTED' if a.test_only else 'USER_GEOMETRY_SELECTED',gate['candidate_revision'],expected,flush=True)
if __name__=='__main__':main()
