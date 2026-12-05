"""Compare pre-existing initial forces only after literal geometry/SCF matching."""
from pathlib import Path
import json,re,csv,hashlib
import numpy as np
BASE=Path(__file__).resolve().parent.parent;H=Path(__file__).resolve().parent;B=BASE.parent/'matched-surface-termination-dft-v1';R=BASE.parents[3]
PINS={}
def read(p):
    b=p.read_bytes();PINS[str(p.relative_to(R))]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()};return b.decode()
def save(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False)
def metrics(d,g):
    delta=g-d;v=np.linalg.norm(delta,axis=1)
    return {'atoms':len(d),'components':d.size,'component_MAE_eV_A':float(np.abs(delta).mean()),
        'component_RMSE_eV_A':float(np.sqrt((delta**2).mean())), 'vector_error_mean_eV_A':float(v.mean()),
        'vector_error_q95_eV_A':float(np.quantile(v,.95)),'vector_error_max_eV_A':float(v.max()),
        'DFT_force_max_eV_A':float(np.linalg.norm(d,axis=1).max()),
        'GRACE_force_max_eV_A':float(np.linalg.norm(g,axis=1).max()),
        'global_force_direction_cosine':float((d*g).sum()/np.linalg.norm(d)/np.linalg.norm(g))}
def main():
    cases=sorted(p.name for p in (B/'cases').iterdir() if p.is_dir() and (p/'POSCAR').exists());assert len(cases)==5
    assert not (H/'result.json').exists()
    save(H/'protocol.json',{'cases':cases,'scope':'Retrospective initial-force diagnostic on all five saved calibration cases; not a held-out validation set.',
        'matching':'Original POSCAR order/species, same periodic orthogonal box, GRACE initial raw before masking; first returned DFT force block must match coordinates within observed OUTCAR 5-decimal position print precision (5.1e-6 A per component); force columns have 6 decimals, modulo original cell translations only. No fitting or alignment.',
        'SCF':'Both first OSZICAR dE and d_eps must meet the actual echoed original EDIFF. Ionic convergence not required for force at a fixed initial geometry.',
        'force_error_acceptance_threshold':None,'unmatched':'Report and exclude; do not substitute another geometry or silently select an ionic step.',
        'new_scientific_engine_calls':0,'remote_writes':0})
    output={};rows=[]
    for cid in cases:
        c=B/'cases'/cid;p=B/'collection/response/cases'/cid
        lines=read(c/'POSCAR').splitlines();scale=float(lines[1]);assert scale>0
        cell=np.array([list(map(float,l.split())) for l in lines[2:5]])*scale;assert np.allclose(cell,np.diag(np.diag(cell)),rtol=0,atol=1e-12)
        species=lines[5].split();count=list(map(int,lines[6].split()));seq=[s for s,n in zip(species,count) for _ in range(n)];n=len(seq)
        j=7;select=lines[j].lower().startswith('s');j+=int(select);direct=lines[j].lower().startswith('d')
        posrows=[l.split() for l in lines[j+1:j+1+n]];x=np.array([list(map(float,l[:3])) for l in posrows]);x=x@cell if direct else x*scale
        mobile=np.array([all(t=='T' for t in l[3:6]) for l in posrows]) if select else np.ones(n,dtype=bool)
        deck=read(c/'in_grace.lmp');assert deck.index('initial.raw')<deck.index('fix hold');mapped=re.search(r'^pair_coeff \* \* \$\{model\} (.+)$',deck,re.M)[1].split()
        ls=read(p/'grace/initial.raw').splitlines();assert ls[4]=='ITEM: BOX BOUNDS pp pp pp';bounds=np.array([list(map(float,l.split())) for l in ls[5:8]])
        assert np.allclose(bounds[:,0],0,atol=1e-12) and np.allclose(bounds[:,1],np.diag(cell),rtol=0,atol=1e-10)
        raw=np.array([list(map(float,l.split())) for l in ls[9:]]);assert raw.shape==(n,8) and np.array_equal(raw[:,0],np.arange(1,n+1))
        assert [mapped[int(k)-1] for k in raw[:,1]]==seq and np.max(np.abs(raw[:,2:5]-x))<1e-10
        t=read(p/'vasp/OUTCAR');ol=t.splitlines();idx=next(i for i,l in enumerate(ol) if 'TOTAL-FORCE (eV/Angst)' in l)
        tokens=[l.split() for l in ol[idx+2:idx+2+n]];assert all(re.fullmatch(r'-?\d+\.\d{5}',v) for row in tokens for v in row[:3]);assert all(re.fullmatch(r'-?\d+\.\d{6}',v) for row in tokens for v in row[3:]);first=np.array([list(map(float,row)) for row in tokens]);assert first.shape==(n,6) and np.isfinite(first).all()
        # OUTCAR lists actual cell and species ordering, independent of prepared POSCAR.
        basis_idx=next(i for i,l in enumerate(ol) if 'direct lattice vectors' in l)
        actual_cell=np.array([list(map(float,l.split()[:3])) for l in ol[basis_idx+1:basis_idx+4]])
        assert np.max(np.abs(actual_cell-cell))<5.1e-7
        ions=list(map(int,re.search(r'ions per type\s*=\s*([^\n]+)',t)[1].split()));assert ions==count
        vrhfin=re.findall(r'VRHFIN\s*=\s*([^:;\s]+)',t);assert vrhfin[:len(species)]==species
        controls={k:re.findall(r'\b'+k+r'\s*=\s*([^\s;]+)',t)[-1] for k in ['ISPIN','NELECT','ENCUT','EDIFF','ISMEAR','SIGMA']}
        last=None;scf=None
        for l in read(p/'vasp/OSZICAR').splitlines():
            v=l.split()
            if v and v[0] in ['DAV:','RMM:','CG:'] and len(v)>=5:last=[float(v[3]),float(v[4])]
            if re.match(r'\s*\d+\s+F=',l):scf=last;break
        assert scf is not None;electronic=all(abs(v)<float(controls['EDIFF']) for v in scf)
        df=(first[:,:3]-x)/np.diag(cell);df-=np.rint(df);err=float(np.max(np.abs(df*np.diag(cell))))
        result={'atoms':n,'mobile_atoms':int(mobile.sum()),'actual_DFT_controls':controls,'first_SCF_changes_eV':scf,
            'first_SCF_converged':electronic,'periodic_coordinate_max_component_difference_A':err,
            'matching_tolerance_is_coordinate_print_precision_not_scientific_force_threshold':True}
        result['matched']=electronic and err<=5.1e-6
        if result['matched']:
            d=first[:,3:];g=raw[:,5:8];result['all_atoms']=metrics(d,g);result['mobile_atoms_only']=metrics(d[mobile],g[mobile])
            for i,(sp,fd,fg) in enumerate(zip(seq,d,g)):
                rows.append([cid,i+1,sp,bool(mobile[i]),*x[i],*fd,*fg,*(fg-fd),float(np.linalg.norm(fg-fd))])
        else:result['exclusion']='First returned DFT geometry does not match original GRACE input, or first SCF did not meet its original EDIFF. No force error assigned.'
        output[cid]=result
    with (H/'matched-force-components.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['case','atom_id','species','mobile','x_A','y_A','z_A','DFT_fx','DFT_fy','DFT_fz','GRACE_fx','GRACE_fy','GRACE_fz','delta_fx','delta_fy','delta_fz','vector_error_eV_A']);w.writerows(rows)
    read(H/'matched-force-components.csv')
    save(H/'result.json',{'cases':output,'sources':PINS,'reader_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Saved initial-state diagnostic; cases overlap calibration; no held-out, magnetic-ground-state, parameter-convergence or whole-device accuracy claim.',
        'new_scientific_engine_calls':0})
    print(json.dumps(output,indent=2))
if __name__=='__main__':main()
