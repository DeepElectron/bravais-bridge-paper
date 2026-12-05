"""Prepare two single-factor controls from saved v5; no engine/network."""
from pathlib import Path
import sys,json,hashlib,copy,itertools,re
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent; REPO=HERE.parents[3]; BASE=HERE.parent
sys.path.insert(0,str(REPO/'tools'));sys.path.insert(0,str(BASE/'gaa-joint4441-relaxation-r1'))
from termination_and_anchoring import format_lammps_atomic_data
import geometry_metrics as gm
V5=BASE/'gaa-joint-conditioned-relaxation-r1-v5'; ELEC=BASE/'electronic-pdos-dipole-dft-v1'
def pin(p):
 b=p.read_bytes();return {'path':str(p.relative_to(REPO)),'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
def write(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:f.write(s if isinstance(s,bytes) else s.encode())
def js(p,d):write(p,json.dumps(d,indent=2,allow_nan=False)+'\n')
def anchors(ids):return 'group anchors empty\n'+'\n'.join('group anchors id '+' '.join(map(str,ids[i:i+24])) for i in range(0,len(ids),24))+'\n'
assert not (HERE/'preparation.json').exists()
m=json.loads((V5/'input/candidate-metadata.json').read_text());cfgpath=BASE/'gaa-spacer-joint-origin-001/attempt-001/public-output/config.json';cfg=json.loads(cfgpath.read_text());geom=gm.R1Geometry(cfg)
orig=m['atoms'];assert len(orig)==4360
ms={1:(28.085,'Si'),2:(47.867,'Ti'),3:(14.007,'N'),4:(183.84,'W')}
sources=[pin(V5/'input/candidate-metadata.json'),pin(V5/'input/candidate.atomic.data'),pin(V5/'initial-core.json'),pin(V5/'in_relax.lmp'),pin(V5/'anchors.include.lmp'),pin(cfgpath)]
report={'sources':sources,'scientific_engine_calls':0,'controls':{},'slabs':{}}
# Control A: remove the recorded registration from retained contact atoms only.
a=copy.deepcopy(m)
for x in a['atoms']:x['xyz_A']=list(x['unmodified_raw_xyz_A'])
changed=[x['engine_id'] for x,y in zip(a['atoms'],orig) if x['xyz_A']!=y['xyz_A']]
assert all(a['atoms'][i-1]['region']=='contacts' for i in changed)
# Control B: same original device, 8 A lead collars outside the two cut planes.
b=copy.deepcopy(m);src=cfg['sources_by_region']['contacts']['source'];L=np.array(cfg['source_poses_by_region']['contacts']['rotation_matrix'])@np.array(src['cell_columns_A']);origin=np.array(next(f for f in cfg['recipe']['region_fills'] if f['region_id']=='contacts')['world_origin_A']);basis=np.array(cfg['source_poses_by_region']['contacts']['rotation_matrix'])@np.array(src['basis_cartesian_A']).T
recon=[]
for x in orig:
 if x['species']=='W':recon.append(np.linalg.norm(origin+L@np.array(x['tile'])+basis[:,x['basis_row']-1]-x['unmodified_raw_xyz_A']))
assert max(recon)<1e-4  # Existing stored perturbations preserved, never re-created.
oldcontact=set(i for c in m['continuation_caps'] if c['region']=='contacts' for i in c['engine_ids'])
fixed=set(m['explicit_anchor_ids'])-oldcontact;collars=[]
for name,sgn in [('source-frustum',-1),('drain-frustum',1)]:
 p=geom.primitives['contacts/'+name];axis=p.a[:,p.axes[0]];axis=axis/np.linalg.norm(axis);normal=p.inv.T[:,p.axes[0]]*sgn;normal=normal/np.linalg.norm(normal);cap=p.point(12*sgn,0,0);shift=-sgn*axis*.168
 # Enumerate source lattice via a conservative world box around the new collar.
 pts=[p.world([12*sgn, y,z]) for y in [-13,13] for z in [-13,13]]
 qstep=8./abs(float(p.a[:,p.axes[0]]@normal))
 pts += [p.world([sgn*(12+qstep),y,z]) for y in [-13,13] for z in [-13,13]]
 frac=np.array([np.linalg.solve(L,x-origin) for x in pts]);lo=np.floor(frac.min(axis=0)).astype(int)-2;hi=np.ceil(frac.max(axis=0)).astype(int)+2
 added=[];capids=[]
 for tile in itertools.product(*(range(lo[j],hi[j]+1) for j in range(3))):
  for bi in range(2):
   x=origin+L@np.array(tile)+basis[:,bi];q=p.local(x);dist=float((x-cap)@normal)
   if not (gm.PAD<dist<8-gm.PAD and np.hypot(q[1],q[2])<13-gm.PAD):continue
   xx=x+shift;ident=len(b['atoms'])+1
   row={'engine_id':ident,'type':4,'species':'W','material':'W','region':'contacts','source_id':src['source_id'],'basis_id':src['basis_ids'][bi],'basis_row':bi+1,'tile':list(tile),'source_key':['W',src['source_id'],src['basis_ids'][bi],*tile],'xyz_A':xx.tolist(),'unmodified_raw_xyz_A':x.tolist(),'buffer_for':name,'outer_plane_distance_A':dist,'original_engine_id':None}
   b['atoms'].append(row);added.append(ident)
   if dist>=4:fixed.add(ident);capids.append(ident)
 assert added and capids
 collars.append({'primitive':name,'extension_world_normal_A':8.,'outer_anchor_depth_world_A':4.,'radius_local_A':13.,'new_ids':added,'new_anchor_ids':capids,'old_contact_anchors_released':sorted(oldcontact & set(next(c['engine_ids'] for c in m['continuation_caps'] if c['primitive']=='contacts/'+name)))})
b['explicit_anchor_ids']=sorted(fixed);b['atom_count']=len(b['atoms']);b['buffer_collars']=collars
assert b['atoms'][:4360]==orig and not oldcontact.intersection(fixed)
xyz=np.array([x['xyz_A'] for x in b['atoms']]);pairs=cKDTree(xyz).query_pairs(1.5);newbad=[(i+1,j+1) for i,j in pairs if i>=4360 or j>=4360];assert not newbad,newbad[:5]
assert len({tuple(x['source_key']) for x in b['atoms']})==len(b['atoms'])
for cid,meta in [('control-a-no-registration',a),('control-b-extended-contact-boundary',b)]:
 d=HERE/cid
 write(d/'input/candidate.atomic.data',format_lammps_atomic_data(meta['atoms'],meta['bounds_A'],ms,cid+'; original identities retained; no threshold changes'))
 write(d/'anchors.include.lmp',anchors(meta['explicit_anchor_ids']));write(d/'in_relax.lmp',(V5/'in_relax.lmp').read_bytes())
 js(d/'input/candidate-metadata.json',meta);write(d/'initial-core.json',(V5/'initial-core.json').read_bytes())
 report['controls'][cid]={'atoms':len(meta['atoms']),'anchors':len(meta['explicit_anchor_ids']),'original_observation_ids':[1,4360],'original_core_and_C6_frozen':True,'registration_changed_ids':changed if cid.startswith('control-a') else [],'source_reconstruction_max_error_A':max(recon),'new_collar_bad_pairs_below_1p5_A':len(newbad),'collars':collars if cid.startswith('control-b') else [],'protocol':{'force_eV_A':.05,'etol':0,'dmax_A':.015,'iterations':20000,'force_evaluations':40000,'whole_seconds':14400,'remote_bytes':196000000}}
# Restart from saved CONTCAR, modifying only maximum ionic step count (new finite budget).
for cid in ['slab_s1_si3n4_unconditioned','slab_s2_si3n4_pruned','slab_s3_si3n4_h_passivated']:
 old=ELEC/'cases'/cid;cont=ELEC/'collection/response/cases'/cid/'vasp_relax/CONTCAR';d=HERE/cid
 pos=cont.read_bytes();inc=(old/'INCAR_relax').read_text();assert 'EDIFFG = -0.02' in inc and 'EDIFF = 1E-6' in inc
 new=re.sub(r'(?m)^NSW = 60$', 'NSW = 180',inc);assert new!=inc
 write(d/'POSCAR',pos);write(d/'INCAR_relax',new);write(d/'KPOINTS_relax',(old/'KPOINTS_relax').read_bytes());write(d/'KPOINTS_elec',(old/'KPOINTS_elec').read_bytes())
 # Static SCF uses last successful final mixing protocol, fresh atomic density because old relax did not retain charge/waves.
 lines=pos.decode().splitlines();n=sum(map(int,lines[6].split()));idx=8 if lines[7].lower().startswith('s') else 7;zs=[float(l.split()[2]) for l in lines[idx+1:idx+1+n]];dip=sum(zs)/n if lines[idx].lower().startswith('d') else sum(zs)/n/float(lines[4].split()[2])
 original=(old/'INCAR_elec').read_text();mag=re.search(r'(?m)^MAGMOM\s*=\s*(.+)',original)[1]
 static=f'''SYSTEM = {cid}_converged_endpoint_static
PREC = Accurate
ENCUT = 450
IBRION = -1
NSW = 0
ISMEAR = 0
SIGMA = 0.04
ISPIN = 2
MAGMOM = {mag}
ISYM = 0
LASPH = .TRUE.
ADDGRID = .TRUE.
LREAL = .FALSE.
NCORE = 8
ISTART = 0
ICHARG = 2
ALGO = Normal
IMIX = 4
AMIX = 0.08
BMIX = 0.0001
AMIX_MAG = 0.16
BMIX_MAG = 0.0001
EDIFF = 1E-6
NELM = 150
LORBIT = 11
NEDOS = 2001
EMIN = -16.0
EMAX = 12.0
LVHAR = .TRUE.
IDIPOL = 3
LDIPOL = .TRUE.
DIPOL = 0.5 0.5 {dip:.4f}
LWAVE = .FALSE.
LCHARG = .FALSE.
'''
 write(d/'INCAR_elec',static)
 report['slabs'][cid]={'source_CONTCAR':pin(cont),'source_INCAR_relax':pin(old/'INCAR_relax'),'only_relax_input_change':'NSW 60 -> 180; POSCAR is saved CONTCAR','force_eV_A':.02,'EDIFF_eV':1e-6,'atoms':n,'species_order':lines[5].split(),'mpi_ranks':32,'relax_wall_seconds':7200,'static_wall_seconds':1800,'whole_seconds':9030,'remote_bytes_max':4000000000,'public_bytes_max':200000000,'restart':'Geometry continuation; original MAGMOM seed; no inherited CHGCAR/WAVECAR, no same magnetic branch claim','static':'Only after ionic force + required-accuracy + electronic convergence; fresh-density Normal mixer with original final EDIFF, magnetic seed and electronic k mesh; fixed previous DIPOL reference.'}
js(HERE/'preparation.json',report)
print(json.dumps({'controls':{k:{'atoms':v['atoms'],'anchors':v['anchors']} for k,v in report['controls'].items()},'slabs':{k:v['atoms'] for k,v in report['slabs'].items()},'changed_registration_atoms':len(changed),'source_reconstruction_max_error_A':max(recon)},indent=2))
