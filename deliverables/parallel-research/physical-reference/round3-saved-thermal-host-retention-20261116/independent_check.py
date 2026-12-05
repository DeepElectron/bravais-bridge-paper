from pathlib import Path
import json,csv,hashlib,io
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[3];B=H.parent;raw=B/'gaa-thermal-md-300k-v1/collection/response/raw';report=json.loads((H/'result.json').read_text());rows=list(csv.DictReader((H/'all-H-hosts-by-frame.csv').open()));meta=json.loads((B/'gaa-joint-chem-passivated-relaxation-r1-v6-h/input/candidate-metadata.json').read_text());sp=np.array([a['species'] for a in meta['atoms']]);heavy=np.flatnonzero(np.isin(sp,['N','Si']));hs=np.flatnonzero(sp=='H');limits=np.where(sp[heavy]=='N',1.35,1.85);records=[];count=0;trajectory=[]
for p,pin in report['sources'].items():
 b=(R/p).read_bytes();assert len(b)==pin['bytes'] and hashlib.sha256(b).hexdigest()==pin['sha256']
for phase,suffix in [('pre','_pre_md.dump'),('MD','_md_snapshots.dump'),('quench','_quench.raw')]:
 for block in (raw/('r1_v6_h_300k'+suffix)).read_text().split('ITEM: TIMESTEP\n')[1:]:
  lines=block.splitlines();step=int(lines[0]);k=next(i for i,l in enumerate(lines) if l.startswith('ITEM: ATOMS '));a=np.loadtxt(io.StringIO('\n'.join(lines[k+1:])));assert np.array_equal(a[:,0],np.arange(1,4742));r=[x for x in rows if x['phase']==phase and int(x['step'])==step];assert len(r)==381
  dist=np.sqrt(((a[hs,None,2:5]-a[heavy,2:5])**2).sum(axis=-1));eligible=dist<=limits[None,:]
  for i,x in enumerate(r):
   assert int(x['H_id'])==hs[i]+1
   actual=set((heavy[eligible[i]]+1).tolist());saved={int(v) for v in x['eligible_host_ids'].split(';') if v};assert actual==saved
   host=int(x['preMD_host_id'])-1;dd=np.linalg.norm(a[int(x['H_id'])-1,2:5]-a[host,2:5]);assert abs(dd-float(x['distance_to_preMD_host_A']))<1e-12
   assert (int(x['preMD_host_id']) in actual)==(x['preMD_host_retained']=='True');count+=1
  h=4626;old=3995;new=3974
  trajectory.append({'phase':phase,'step':step,'time_ps':step*.0005 if phase=='MD' else None,'H4627_to_Si3996_A':float(np.linalg.norm(a[h,2:5]-a[old,2:5])),'H4627_to_Si3975_A':float(np.linalg.norm(a[h,2:5]-a[new,2:5]))})
assert count==4953
out={'status':'INDEPENDENT_ALL_H_HOST_ROWS_VERIFIED','rows':count,'frames_including_pre_and_quench':13,'trajectory_H4627':trajectory,'scope':'All eligible N/Si hosts checked by independent direct distances; no producer imports, scientific reruns, or new thresholds. Snapshot interval brackets host change; exact event time is unknown.','result_sha256':hashlib.sha256((H/'result.json').read_bytes()).hexdigest()}
with (H/'independent-readback.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps({'status':out['status'],'rows':count,'H4627_quench':trajectory[-1]}))
