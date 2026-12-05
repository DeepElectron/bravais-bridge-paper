from pathlib import Path
import json,csv,hashlib
import numpy as np
from scipy.spatial.distance import cdist
H=Path(__file__).resolve().parent;B=H.parent;R=H.parents[3];M=B/'gaa-thermal-md-300k-v1';V=B/'gaa-joint-chem-passivated-relaxation-r1-v6-h';PINS={}
def read(p):
 b=p.read_bytes();PINS[str(p.relative_to(R))]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()};return b
def js(p):return json.loads(read(p))
def save(p,obj):
 with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)
def frames(p):
 ls=read(p).decode().splitlines();i=0;out=[]
 while i<len(ls):
  assert ls[i]=='ITEM: TIMESTEP';step=int(ls[i+1]);assert ls[i+2]=='ITEM: NUMBER OF ATOMS';n=int(ls[i+3]);assert n==4741
  assert ls[i+4]=='ITEM: BOX BOUNDS ff ff ff';bounds=np.array([list(map(float,l.split())) for l in ls[i+5:i+8]]);assert np.array_equal(bounds,np.array([[0,240],[0,160],[0,120]]))
  cols=ls[i+8].split()[2:];assert cols[:5]==['id','type','x','y','z'];a=np.array([list(map(float,l.split())) for l in ls[i+9:i+9+n]]);assert a.shape==(n,len(cols)) and np.isfinite(a).all();assert np.array_equal(a[:,0],np.arange(1,n+1));out.append((step,a));i+=9+n
 return out
protocol={'question':'Does nearest-host binding conceal changes of H host identity in the saved 1.25 ps trajectory?', 'scope':'Retrospective saved-frame diagnostic; no rates, continuous-time zero-event, long-time stability or new force acceptance claim.', 'original_binding_cutoffs_A':{'N-H':1.35,'Si-H':1.85}, 'baseline':'Pre-MD nearest N within 1.35 A, otherwise nearest Si within 1.85 A, matching saved original evaluator. Also retain generated-host IDs separately.', 'definite_host_change':'Baseline host outside its original cutoff while at least one other N/Si is within its respective cutoff; report all eligible hosts and ambiguity.', 'new_engine_calls':0,'remote_writes':0}
save(H/'protocol.json',protocol)
meta=js(V/'input/candidate-metadata.json');atoms=meta['atoms'];assert len(atoms)==4741;types=np.array([a['type'] for a in atoms]);sp=np.array([a['species'] for a in atoms]);hs=np.flatnonzero(sp=='H');ns=np.flatnonzero(sp=='N');sis=np.flatnonzero(sp=='Si');assert len(hs)==381
fixed=np.array(meta['explicit_anchor_ids'])-1;assert len(fixed)==489 and not set(hs)&set(fixed)
ledger=js(V/'input/passivation-ledger.json')['passivant_records'];generated={int(x['passivant_engine_id'])-1:int(x['host_engine_id'])-1 for x in ledger};assert set(generated)==set(hs)
receipt=js(M/'collection-receipt.json');term=js(M/'collection/response/terminal.json');assert receipt['terminal']==PINS[str((M/'collection/response/terminal.json').relative_to(R))]
raw=M/'collection/response/raw';aid='r1_v6_h_300k';pre=frames(raw/(aid+'_pre_md.dump'))[0][1];snaps=frames(raw/(aid+'_md_snapshots.dump'));end=frames(raw/(aid+'_end_300k.dump'));quench=frames(raw/(aid+'_quench.raw'))
manifest=js(M/'manifest.json');arm=next(a for a in manifest['arms'] if a['arm_id']==aid);assert arm['dt_ps']==.0005 and arm['snap_every']==250 and [x[0] for x in snaps]==list(range(0,2501,250));assert end[0][0]==2500;assert np.array_equal(snaps[-1][1][:,:5],end[0][1][:,:5])
for p in [raw/(aid+s) for s in ['_pre_md.dump','_md_snapshots.dump','_end_300k.dump','_quench.raw']]:
 pin=PINS[str(p.relative_to(R))];key='raw/'+p.name;expected=term.get('files',{}).get(key) or term.get('files',{}).get('response/'+key)
 if expected is None:raise ValueError('Missing terminal index for '+key)
 assert pin==expected,(p.name,pin,expected)
dn=cdist(pre[hs,2:5],pre[ns,2:5]);ds=cdist(pre[hs,2:5],pre[sis,2:5]);baseline=np.array([ns[np.argmin(dn[i])] if dn[i].min()<=1.35 else sis[np.argmin(ds[i])] for i in range(len(hs))]);assert all(np.linalg.norm(pre[hi,2:5]-pre[host,2:5])<=({'N':1.35,'Si':1.85}[sp[host]]) for hi,host in zip(hs,baseline))
rows=[];series=[]
for label,step,a in [('pre',0,pre)]+[('MD',step,a) for step,a in snaps]+[('quench',step,a) for step,a in quench]:
 assert np.array_equal(a[:,1],types) and np.array_equal(a[fixed,2:5],pre[fixed,2:5]);dn=cdist(a[hs,2:5],a[ns,2:5]);ds=cdist(a[hs,2:5],a[sis,2:5]);counts={'no_eligible_host':0,'baseline_host_lost_but_other_host_present':0,'multiple_eligible_hosts':0,'generated_host_absent':0}
 for i,(hi,host) in enumerate(zip(hs,baseline)):
  eligible=list(ns[dn[i]<=1.35])+list(sis[ds[i]<=1.85]);retained=int(host) in eligible;gen=generated[int(hi)];counts['no_eligible_host']+=not eligible;counts['baseline_host_lost_but_other_host_present']+=bool(eligible) and not retained;counts['multiple_eligible_hosts']+=len(eligible)>1;counts['generated_host_absent']+=gen not in eligible
  rows.append([label,step,step*.0005 if label=='MD' else '',int(hi)+1,int(host)+1,sp[host],gen+1,';'.join(str(int(j)+1) for j in eligible),bool(retained),float(np.linalg.norm(a[hi,2:5]-a[host,2:5])),len(eligible)>1])
 series.append({'phase':label,'step':step,'time_ps':step*.0005 if label=='MD' else None,**counts})
with (H/'all-H-hosts-by-frame.csv').open('x') as f:
 w=csv.writer(f);w.writerow(['phase','step','time_ps','H_id','preMD_host_id','host_species','generated_host_id','eligible_host_ids','preMD_host_retained','distance_to_preMD_host_A','ambiguous']);w.writerows(rows)
read(H/'all-H-hosts-by-frame.csv');md=[s for s in series if s['phase']=='MD'];changes=[r for r in rows if r[0]=='MD' and not r[8]]
result={'frames':len(snaps),'saved_frame_spacing_ps':.125,'H_atoms':381,'fixed_atoms_verified':489,'initial_nearest_host_differs_from_generated':int(sum(int(b)!=generated[int(a)] for a,b in zip(hs,baseline))),'series':series,'unique_H_with_preMD_host_lost_at_any_saved_MD_frame':sorted(set(r[3] for r in changes)),'maximum_saved_frame_unbound_H':max(x['no_eligible_host'] for x in md),'sources':PINS,'scope':protocol['scope'],'new_engine_calls':0,'reader_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
save(H/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['sources','series']},indent=2));print(json.dumps(series,indent=2))
