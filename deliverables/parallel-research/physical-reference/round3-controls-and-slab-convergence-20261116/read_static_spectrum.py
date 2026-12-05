"""Read new static XML eigenvalues and DOS without rerunning scientific/qualification tools."""
from pathlib import Path
import csv,hashlib,json,sys,xml.etree.ElementTree as ET
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[3]
def main(cid):
 out=H/(cid+'-static-spectrum-001.json');assert not out.exists()
 pins={}
 def read(p):
  b=p.read_bytes();pins[str(p.relative_to(R))]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()};return b
 q=json.loads(read(H/('actual-'+cid+'-001.json')));assert q['qualified_relax_and_static']
 idx=json.loads(read(H/(cid+'-collection-index.json')))
 root=H/'collection'/cid/'response/elec'
 for p in root.iterdir():
  b=read(p);assert pins[str(p.relative_to(R))]==idx[str(p.relative_to(H/'collection'))]
 tree=ET.fromstring(read(root/'vasprun.xml'));calcs=tree.findall('calculation');assert len(calcs)==1
 sets=calcs[0].findall('eigenvalues/array/set/set');assert len(sets)==2
 nk=len(tree.findall('kpoints/varray[@name="kpointlist"]/v'))
 rows=[];nb=None
 for spin,s in enumerate(sets,1):
  ksets=s.findall('set');assert len(ksets)==nk
  for k,ks in enumerate(ksets,1):
   bands=[list(map(float,r.text.split())) for r in ks.findall('r')]
   if nb is None:nb=len(bands)
   assert len(bands)==nb
   for n,(e,o) in enumerate(bands,1):rows.append([spin,k,n,e,o])
 ar=np.array(rows);assert np.isfinite(ar).all();partial=int(((ar[:,4]>.001)&(ar[:,4]<.999)).sum())
 gap=None if partial else float(ar[ar[:,4]<=.5,3].min()-ar[ar[:,4]>.5,3].max())
 assert partial==q['phases']['elec']['fractional_occupations']
 if gap is not None:assert abs(gap-q['phases']['elec']['sampled_mesh_eigenvalue_gap_eV'])<1e-8
 def dos(p):
  ls=read(p).decode().splitlines();nd=int(ls[5].split()[2]);ef=float(ls[5].split()[3]);a=np.array([list(map(float,l.split())) for l in ls[6:6+nd]])
  assert a.shape==(nd,5) and np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
  er=a[:,0]-ef;total=a[:,1]+a[:,2];gaps={}
  for th in [.002,.01,.02,.05,.1]:
   lo=er[(er<=.05)&(total>th)];hi=er[(er>.05)&(total>th)]
   gaps[str(th)]=0. if total[np.argmin(abs(er))]>.15 or not len(lo) or not len(hi) else float(hi[0]-lo[-1])
  return a,ef,{'NEDOS':nd,'grid_step_eV':float(np.median(np.diff(er))),'reported_EF_eV':ef,'thresholds_states_per_eV_to_gap_eV':gaps}
 new,ef,nd=dos(root/'DOSCAR')
 oldroot=R/'deliverables/parallel-research/physical-reference/electronic-pdos-dipole-dft-v1'
 summary=json.loads(read(oldroot/'electronic-dipole-summary.json'))
 oldpath=oldroot/'collection-elec-scf-repair/response/cases'/cid/'vasp_elec/DOSCAR'
 assert oldpath.exists();old,oef,od=dos(oldpath)
 assert pins[str(oldpath.relative_to(R))]['sha256']==summary['cases'][cid]['vasp_elec']['doscar_receipt']['sha256']
 assert abs(od['thresholds_states_per_eV_to_gap_eV']['0.02']-summary['cases'][cid]['vasp_elec']['gap_combined']['gap_eV'])<1e-8
 audit=json.loads(read(R/'academic/data/review_round3_evidence.json'))['cases'][cid]['eigenvalue_readback']
 bc=H/(cid+'-static-eigenvalues.csv');dc=H/(cid+'-old-new-total-DOS.csv')
 with bc.open('x') as f:
  w=csv.writer(f);w.writerow(['spin','kpoint_index','band','energy_eV','occupation']);w.writerows(rows)
 with dc.open('x') as f:
  w=csv.writer(f);w.writerow(['endpoint','energy_eV','energy_minus_reported_EF_eV','DOS_up_states_eV','DOS_down_states_eV','integrated_up','integrated_down'])
  for label,a,fermi in [('old_60_step_endpoint',old,oef),('new_relaxed_endpoint',new,ef)]:
   for e,up,dn,iu,idn in a:w.writerow([label,e,e-fermi,up,dn,iu,idn])
 read(bc);read(dc)
 result={'case':cid,'new_XML_eigenvalues':{'spin_k_blocks':2*nk,'band_rows':len(rows),'partial_occupations':partial,'VBM_eV':None if partial else float(ar[ar[:,4]>.5,3].max()),'CBM_eV':None if partial else float(ar[ar[:,4]<=.5,3].min()),'sampled_mesh_gap_eV':gap,'matches_independent_OUTCAR_gap':True},'old_OUTCAR_eigenvalue_readback':audit,'new_DOS':nd,'old_DOS':od,'definition':'Eigenvalue gap uses complete saved spin/k/band occupations. DOS-threshold estimates retain the original 0.05 eV partition and 0.15 states/eV metallic test; threshold sensitivity is not uncertainty or a new acceptance criterion. Energies are relative to each calculation\'s own reported EF for visualization, not an absolute alignment.','scope':'A finite-cell, finite-mesh, specified-seed endpoint comparison. Geometry continuation and fresh-density SCF do not prove an identical magnetic branch. No vacuum, thickness, cutoff or k-mesh convergence is established.','sources':pins,'scientific_engine_calls':0}
 with out.open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps({'case':cid,'old_mesh_gap':audit['sampled_mesh_gap_eV'],'new_mesh_gap':gap,'old_DOS_gap':od['thresholds_states_per_eV_to_gap_eV']['0.02'],'new_DOS_gap':nd['thresholds_states_per_eV_to_gap_eV']['0.02'],'band_rows':len(rows)}))
if __name__=='__main__':main(sys.argv[1])
