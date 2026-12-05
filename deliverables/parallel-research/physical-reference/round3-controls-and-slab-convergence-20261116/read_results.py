"""Read collected raw outputs independently of workers; never run engines or repair results."""
from pathlib import Path
import json,hashlib,sys,re,math,itertools,csv,struct
import numpy as np
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent;BASE=H.parent;R=H.parents[3]
sys.path.insert(0,str(BASE/'gaa-joint4441-relaxation-r1'))
import geometry_metrics as gm  # Only saved CAD distance and frozen cohort geometry, no producer evaluator.
PINS={}
def rb(p):
 b=p.read_bytes();PINS[str(p.relative_to(R))]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()};return b
def js(p):return json.loads(rb(p))
def dump(p):
 ls=rb(p).decode().splitlines();assert ls[0]=='ITEM: TIMESTEP';n=int(ls[3]);assert ls[8]=='ITEM: ATOMS id type x y z fx fy fz';a=np.array([list(map(float,l.split())) for l in ls[9:]]);assert a.shape==(n,8) and np.isfinite(a).all();assert np.array_equal(a[:,0],np.arange(1,n+1));return a,np.array([list(map(float,l.split())) for l in ls[5:8]])
def norm(x):return np.sqrt(np.sum(x*x,axis=1))
def pairs(x,sp):
 radii={'Si':1.11,'Ti':1.60,'N':.71,'W':1.62};later={('N','N'):1.5,('N','Si'):.8*1.6375,('N','Ti'):.8*1.923,('N','W'):.8*2.0507,('Si','Si'):.8*2.3517,('Si','Ti'):.8*2.540,('Si','W'):.8*2.620,('Ti','Ti'):.8*2.7992,('Ti','W'):.8*2.710,('W','W'):.8*2.405};out=[]
 for l,r in itertools.combinations_with_replacement(sorted(set(sp)),2):
  li=np.where(sp==l)[0];ri=np.where(sp==r)[0];cut=.8*(radii[l]+radii[r]);cf=later[l,r];count=countlater=0;best=(float('inf'),None,None)
  for start in range(0,len(li),256):
   ii=li[start:start+256];d=np.linalg.norm(x[ii,None,:]-x[ri][None,:,:],axis=2)
   if l==r:d=np.where(ii[:,None]<ri[None,:],d,np.inf)
   count+=int((d<cut).sum());countlater+=int((d<cf).sum());k=np.unravel_index(np.argmin(d),d.shape)
   if d[k]<best[0]:best=(float(d[k]),int(ii[k[0]])+1,int(ri[k[1]])+1)
  out.append({'species_pair':[l,r],'minimum_A':best[0],'ids':list(best[1:]),'original_floor_A':cut,'original_violations':count,'later_floor_A':cf,'later_violations':countlater})
 return out

def control(cid,term):
 path=H/'collection'/cid/'response/raw';m=js(H/cid/'input/candidate-metadata.json');a=m['atoms'];n=len(a);init,bounds=dump(path/'initial.raw');opt,bo=dump(path/'final.optim');raw,br=dump(path/'final.raw');assert len(init)==len(opt)==len(raw)==n
 meta_xyz=np.array([x['xyz_A'] for x in a]);types=np.array([x['type'] for x in a]);assert np.array_equal(init[:,1],types) and np.array_equal(raw[:,1],types) and np.array_equal(opt[:,1],types);assert np.array_equal(init[:,2:5],meta_xyz);assert np.array_equal(raw[:,2:5],opt[:,2:5]);assert np.array_equal(bounds,bo) and np.array_equal(bounds,br) and np.array_equal(bounds,np.array(m['bounds_A']));assert ((raw[:,2:5]>=bounds[:,0])&(raw[:,2:5]<=bounds[:,1])).all()
 fixed=np.array(m['explicit_anchor_ids'])-1;free=np.setdiff1d(np.arange(n),fixed);assert np.array_equal(raw[fixed,2:5],init[fixed,2:5]);log=rb(path/'r1.log').decode();counts=re.findall(r'Iterations, force evaluations\s*=\s*(\d+)\s+(\d+)',log);stop=re.findall(r'Stopping criterion\s*=\s*(.+)',log);assert len(counts)==len(stop)==1 and 'ERROR:' not in log;steps,evals=map(int,counts[0]);assert steps<=20000 and evals<=40000
 f=norm(raw[:,5:8]);dx=raw[:,2:5]-meta_xyz;sp=np.array([x['species'] for x in a]);allpairs=pairs(raw[:,2:5],sp);originalpairs=pairs(raw[:4360,2:5],sp[:4360])
 core=js(H/cid/'initial-core.json');ids=np.array(core['roles']['contacts']['core_ids'])-1;assert len(ids)==197 and not set(ids)&set(fixed);c=np.array([x['unmodified_raw_xyz_A'] for x in a]);rmsraw=float(np.sqrt(np.mean(norm(raw[ids,2:5]-c[ids])**2)));rmsinit=float(np.sqrt(np.mean(norm(dx[ids])**2)))
 cfg=js(BASE/'gaa-spacer-joint-origin-001/attempt-001/public-output/config.json');geo=gm.R1Geometry(cfg);shell=gm.neighbor_shells(cfg);xyz={i+1:raw[i,2:5] for i in range(n)};coord=gm.coordination(a,xyz,shell,{r:core['roles'][r]['core_ids'] for r in gm.ROLES});ret=float(coord['contacts']['fraction']);cross=[]
 # Original observation identities and their original CAD, never dilute by added buffer atoms.
 for role in gm.ROLES:
  ii=[i for i,x in enumerate(a[:4360]) if x['region']==role];tree=cKDTree(c[ii])
  for i in ii:
   _,j=tree.query(raw[i,2:5]);b=geo.outside_distance(role,raw[i,2:5],c[ii[int(j)]]);v=gm.threshold(b,1.5)
   if v is not False:cross.append({'id':i+1,'bounds':b,'exceeds':v})
 definite=sum(x['exceeds'] is True for x in cross);unknown=sum(x['exceeds'] is None for x in cross);c5=(definite+unknown)/4360<.01 and (definite+unknown)/4441<.01
 d,_=cKDTree(meta_xyz[fixed]).query(meta_xyz);detail=H/(cid+'-atom-readback.csv');assert not detail.exists()
 with detail.open('x') as stream:
  w=csv.writer(stream);w.writerow(['id','species','role','original_observation','fixed','nearest_initial_anchor_A','dx_A','dy_A','dz_A','fx_eV_A','fy_eV_A','fz_eV_A','force_norm_eV_A'])
  for i,x in enumerate(a):w.writerow([i+1,x['species'],x['region'],i<4360,i in set(fixed),d[i],*dx[i],*raw[i,5:8],f[i]])
 tr=[];header=None
 for l in log.splitlines():
  v=l.split()
  if v and v[0]=='Step' and 'PotEng' in v:header=v;continue
  if header and len(v)==len(header):
   try:tr.append(dict(zip(header,map(float,v))));continue
   except ValueError:pass
  if v:header=None
 assert tr and all(math.isfinite(v) for x in tr for v in x.values()) and all(x['Atoms']==n for x in tr)
 budget=term['elapsed']<=14400 and term['engine_elapsed_seconds']<=14390 and term['root_bytes_before_terminal']+(H/'collection'/cid/'response/terminal.json').stat().st_size<=196000000
 criteria={'C1':float(f[free].max())<=.05,'C2':True,'C3_original':not any(x['original_violations'] for x in allpairs),'C4':rmsraw<=.2 and rmsinit<=.2 and ret>=.95,'C5_original_observation':c5,'C6':'REPORTED'}
 return {'atoms':n,'free_max_force_eV_A':float(f[free].max()),'anchor_raw_reaction_max_eV_A':float(f[fixed].max()),'original_observation_free_max_eV_A':float(f[np.intersect1d(free,np.arange(4360))].max()),'iterations':steps,'evaluations':evals,'stop':stop[0],'criteria':criteria,'budget_qualified':budget,'whole_model_original_C3_accepted':criteria['C3_original'],'original_C1_to_C5_observation_scope_accepted':budget and all(criteria[k] for k in ['C1','C2','C3_original','C4','C5_original_observation']),'scope':'C5 applies original device; appended collars reported separately, not a general boundary convergence certificate','C3_all_atoms':allpairs,'C3_original_observation':originalpairs,'C4_core_rms_vs_raw_A':rmsraw,'C4_core_rms_vs_initial_A':rmsinit,'C4_retention':ret,'C5':{'denominator':4360,'reference_parent_denominator':4441,'definite':definite,'unknown':unknown,'fraction':definite/4360,'rows':cross},'C6':gm.interface_readout(core['C6']['interface_definitions'],xyz),'energy_change_own_initial_eV':tr[-1]['PotEng']-tr[0]['PotEng'],'thermo':tr,'per_atom_raw_csv':detail.name}

def slab(cid,term):
 path=H/'collection'/cid/'response';case=js(H/cid/'case.json');n=case['atoms'];result={'phases':{},'budget_qualified':term['elapsed_seconds']<=9030 and term['root_bytes_before_terminal']+(H/'collection'/cid/'response/terminal.json').stat().st_size<=4000000000}
 for phase in ['relax','elec']:
  p=path/phase/'OUTCAR'
  if not p.exists():continue
  t=rb(p).decode(errors='replace');ls=t.splitlines();maxima=[]
  for j,l in enumerate(ls):
   if 'TOTAL-FORCE (eV/Angst)' in l:
    a=np.array([list(map(float,row.split())) for row in ls[j+2:j+2+n]]);assert a.shape==(n,6) and np.isfinite(a).all();maxima.append(float(norm(a[:,3:]).max()))
  # Independently verify both final SCF changes for every ionic step in OSZICAR.
  electronic=[];last=None
  for l in rb(path/phase/'OSZICAR').decode().splitlines():
   tok=l.split()
   if tok and tok[0] in ['DAV:','RMM:','CG:','DMP:'] and len(tok)>=5:
    last={'iteration':int(tok[1]),'dE':float(tok[3]),'d_eps':float(tok[4])}
   if re.match(r'\s*\d+\s+F=',l):assert last is not None;electronic.append(last);last=None
  ediff=1e-6;scf=bool(electronic) and len(electronic)==len(maxima) and all(abs(x['dE'])<ediff and abs(x['d_eps'])<ediff for x in electronic)
  controls={k:re.findall(r'\b'+k+r'\s*=\s*([^\s;]+)',t)[-1:] for k in ['ENCUT','ISPIN','ISMEAR','SIGMA','EDIFF','EDIFFG','NELM','NSW','NELECT','NCORE','LDIPOL','ICHARG']}
  q={'force_blocks':len(maxima),'last_max_force_eV_A':maxima[-1] if maxima else None,'force_path_eV_A':maxima,'dual_EDIFF_all_steps':scf,'SCF_steps':electronic,'actual_controls':controls,'required_accuracy':'reached required accuracy - stopping structural energy minimisation' in t,'timing_complete':'General timing and accounting informations for this job:' in t}
  q['ionic_qualified']=phase=='relax' and bool(maxima) and maxima[-1]<.02 and q['required_accuracy'] and q['timing_complete'] and scf
  if phase=='elec' and scf:
   spin=kpt=0;bands={}
   for j,l in enumerate(ls):
    m=re.fullmatch(r'\s*spin component\s+(\d+)\s*',l)
    if m:spin=int(m[1])
    m=re.match(r'\s*k-point\s+(\d+)\s*:',l)
    if m:kpt=int(m[1])
    if 'band No.' in l and 'occupation' in l:
     rows=[]
     for row in ls[j+1:]:
      v=row.split()
      if len(v)!=3:break
      try:rows.append([int(v[0]),float(v[1]),float(v[2])])
      except ValueError:break
     bands[spin,kpt]=rows
   nk=int(re.findall(r'NKPTS\s*=\s*(\d+)',t)[-1]);nb=int(re.findall(r'NBANDS\s*=\s*(\d+)',t)[-1]);assert set(bands)=={(s,k) for s in [1,2] for k in range(1,nk+1)} and all(len(b)==nb for b in bands.values());a=np.array([row for b in bands.values() for row in b]);partial=int(((a[:,2]>.001)&(a[:,2]<.999)).sum());q['fractional_occupations']=partial;q['sampled_mesh_eigenvalue_gap_eV']=None if partial else float(a[a[:,2]<=.5,1].min()-a[a[:,2]>.5,1].max());q['not_parameter_or_magnetic_ground_state_convergence']=True
  result['phases'][phase]=q
 result['ionic_converged']=result['budget_qualified'] and result['phases'].get('relax',{}).get('ionic_qualified',False)
 result['static_electronic_qualified']=result['ionic_converged'] and result['phases'].get('elec',{}).get('dual_EDIFF_all_steps',False) and result['phases'].get('elec',{}).get('timing_complete',False)
 return result

def main():
 out=H/'actual-results-001.json';assert not out.exists();receipt=js(H/'collection-receipt.json');assert receipt['status']=='INDEXED_PUBLIC_RESPONSE_COLLECTED_VERIFIED';idx=js(H/'collection-index.json')
 for name,pin in idx.items():
  b=rb(H/'collection'/name);assert len(b)==pin['bytes'] and hashlib.sha256(b).hexdigest()==pin['sha256']
 plan=js(H/'plan.json');result={'scientific_engine_calls_by_reader':0,'cases':{},'original_thresholds_unchanged':True}
 for cid in plan['order']:
  p=H/'collection'/cid/'response/terminal.json'
  if not p.exists():result['cases'][cid]={'status':'NOT_EXECUTED_OR_NO_TERMINAL','accepted':False};continue
  term=js(p)
  if term.get('exit_code')!=0:
   failure={'status':term['status'],'error':term.get('error'),'elapsed_seconds':term.get('elapsed_seconds',term.get('elapsed')),'accepted':False,'failure_preserved':True,'engine_calls':term.get('engine_calls'),'returned_engine_calls':term.get('returned_engine_calls'),'root_bytes_including_terminal':term.get('root_bytes_before_terminal',0)+p.stat().st_size,'raw_partial':{}}
   for partial in sorted(p.parent.rglob('OUTCAR')):
    t=rb(partial).decode(errors='replace');ls=t.splitlines();ind=[j for j,l in enumerate(ls) if 'TOTAL-FORCE (eV/Angst)' in l];f=[]
    if ind:
     for row in ls[ind[-1]+2:]:
      fields=row.split()
      if len(fields)!=6:break
      try:f.append(list(map(float,fields[3:])))
      except ValueError:break
    failure['raw_partial'][str(partial.relative_to(p.parent))]={'force_blocks':len(ind),'last_force_rows':len(f),'last_max_force_eV_A':float(norm(np.array(f)).max()) if f and np.isfinite(f).all() else None,'required_accuracy_marker':'reached required accuracy - stopping structural energy minimisation' in t,'scientific_credit':'NONE_FROM_FAILED_TASK'}
   result['cases'][cid]=failure;continue
  result['cases'][cid]=control(cid,term) if cid.startswith('control-') else slab(cid,term)
 result['sources']=PINS
 with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
 print(json.dumps({'output':str(out),'cases':list(result['cases'])}))
if __name__=='__main__':main()
