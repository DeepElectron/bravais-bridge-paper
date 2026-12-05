"""Assemble already completed independent readbacks; never rerun analyses or engines."""
from pathlib import Path
import json,hashlib
H=Path(__file__).resolve().parent;R=H.parents[3]
def js(p):return json.loads(p.read_text())
def pin(p):
 b=p.read_bytes();return {'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
def main():
 dest=H/'actual-results-001.json';assert not dest.exists()
 receipt=js(H/'collection-receipt.json');assert receipt['status']=='INDEXED_PUBLIC_RESPONSE_COLLECTED_VERIFIED'
 index=js(H/'collection-index.json')
 for n,e in index.items():assert pin(H/'collection'/n)==e,n
 assert set(index)=={str(p.relative_to(H/'collection')) for p in (H/'collection').rglob('*') if p.is_file()}
 plan=js(H/'plan.json');assert pin(H/'plan.json')['sha256']=='ac1048657f619b77248ae022130c3e9fa79bd0ed540d18ac8e374c574e8e3689'
 queue=js(H/'collection/queue-terminal.json');assert queue['status']=='FIVE_CASES_TERMINAL_PENDING_INDEPENDENT_READBACK' and set(queue['cases'])==set(plan['order'])
 assert all(v['verified_live_processes']==[] for v in queue['cases'].values())
 cases={};sources={};whole=0;engine=0;calls=0;returned=0;remote=0
 for cid in plan['order']:
  rp=H/('actual-'+cid+'-001.json');r=js(rp);sources[rp.name]=pin(rp)
  for n,p in r['sources'].items():assert pin(R/n)==p,n
  tr=H/'collection'/cid/'response/terminal.json';t=js(tr);assert pin(tr)==queue['cases'][cid]['terminal_receipt'];sources[str(tr.relative_to(H))]=pin(tr)
  elapsed=t.get('elapsed_seconds',t.get('elapsed'));assert elapsed is not None;whole+=elapsed
  ec=t.get('engine_calls',1);rc=t.get('returned_engine_calls',ec);calls+=ec;returned+=rc
  ee=t.get('engine_elapsed_seconds',sum(v['elapsed_seconds'] for v in t.get('stages',{}).values()));engine+=ee;rb=t['root_bytes_before_terminal']+tr.stat().st_size;remote+=rb
  cases[cid]={'result':rp.name,'result_pin':pin(rp),'terminal_status':t['status'],'whole_seconds':elapsed,'engine_phase_seconds_including_reported_cleanup':ee,'engine_calls':ec,'returned_engine_calls':rc,'remote_logical_bytes_including_terminal':rb,'readback_budget_qualified':r['budget_qualified']}
  if cid.startswith('control-'):
   cases[cid].update(criteria=r['criteria'],accepted=r['original_C1_to_C5_observation_scope_accepted'],maximum_free_force_eV_A=r['free_max_force_eV_A'])
  else:
   relax=r['phases'].get('relax',{});scf=relax.get('SCF_steps',[]);detail=r.get('details',{}).get('relax',{})
   final_force=detail.get('last_XML_max_force_eV_A',relax.get('last_max_force_eV_A'))
   cases[cid].update(accepted=r['qualified_relax_and_static'],last_relax_force_eV_A=final_force,final_force_below_original_target=final_force is not None and final_force<.02,final_step_dual_EDIFF_met=bool(scf) and all(abs(scf[-1][k])<1e-6 for k in ['dE','d_eps']),all_relax_steps_dual_EDIFF_met=relax.get('dual_EDIFF_all_steps',False),static_performed='elec' in r['phases'],static_max_force_eV_A=r.get('details',{}).get('elec',{}).get('last_XML_max_force_eV_A'),MPI_sampling=r.get('supplemental_MPI_session_resources'))
 assert whole<=sum(plan['case_wall_seconds'].values()) and queue['elapsed_seconds']<=plan['queue_wall_seconds']
 out={'status':'FIVE_CASES_COLLECTED_AND_INDEPENDENT_READBACK_ASSEMBLED','cases':cases,'whole_case_seconds_sum':whole,'queue_elapsed_seconds':queue['elapsed_seconds'],'summed_reported_engine_phase_seconds':engine,'engine_calls':calls,'returned_engine_calls':returned,'case_remote_logical_bytes_sum_including_terminals':remote,'public_collection':receipt,'sources':sources,'plan':pin(H/'plan.json'),'scientific_engine_calls_by_assembler':0,'repeated_case_analyses':0,'original_thresholds_unchanged':True,'scope':'Each case is judged separately. S1 resource sampling gaps and phase qualification are disclosed; no physical, magnetic-ground-state or parameter-convergence credit is inferred from file integrity.'}
 with dest.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
 print(json.dumps({'status':out['status'],'cases':{c:{k:v for k,v in r.items() if k in ['accepted','maximum_free_force_eV_A','last_relax_force_eV_A','static_performed']} for c,r in cases.items()}},indent=2))
if __name__=='__main__':main()
