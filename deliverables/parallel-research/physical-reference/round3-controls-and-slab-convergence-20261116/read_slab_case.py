"""Independent collected-case readback: OUTCAR/OSZICAR plus XML and literal inputs.

No producer imports, scientific engines, threshold changes or remote operations.
"""
from pathlib import Path
import csv,hashlib,importlib.util,json,re,sys,xml.etree.ElementTree as ET
import numpy as np
H=Path(__file__).resolve().parent
PIN='4cc33db896e0148f585e0905f6751ce336a1ae62a2ce85c76efcf62f20ffb105'
def main(cid):
    assert cid.startswith('slab_s') and cid in json.loads((H/'plan.json').read_text())['order']
    dest=H/('actual-'+cid+'-001.json');assert not dest.exists()
    source=H/'read_results.py';assert hashlib.sha256(source.read_bytes()).hexdigest()==PIN
    spec=importlib.util.spec_from_file_location('independent_reader',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    receipt=m.js(H/(cid+'-collection-receipt.json'));assert receipt['status']=='INDEXED_PUBLIC_CASE_COLLECTED_VERIFIED' and receipt['observed_nonlive']
    index=m.js(H/(cid+'-collection-index.json'))
    for name,pin in index.items():
        b=m.rb(H/'collection'/name);assert len(b)==pin['bytes'] and hashlib.sha256(b).hexdigest()==pin['sha256']
    root=H/'collection'/cid/'response';term=m.js(root/'terminal.json');case=m.js(H/cid/'case.json')
    def poscar(p):
        ls=m.rb(p).decode().splitlines();scale=float(ls[1]);assert scale>0
        cell=np.array([list(map(float,l.split())) for l in ls[2:5]])*scale
        species=ls[5].split();counts=list(map(int,ls[6].split()));j=7;selective=ls[j].lower().startswith('s');j+=int(selective)
        direct=ls[j].lower().startswith('d');rows=[l.split() for l in ls[j+1:j+1+sum(counts)]]
        xyz=np.array([list(map(float,row[:3])) for row in rows]);assert np.isfinite(xyz).all()
        if selective:assert all(row[3:6]==['T','T','T'] for row in rows)
        frac=xyz if direct else (xyz*scale)@np.linalg.inv(cell)
        return cell,frac,[sp for sp,n in zip(species,counts) for _ in range(n)]
    input_cell,input_frac,identities=poscar(H/cid/'POSCAR');assert len(identities)==case['atoms']
    assert term['binary_receipt']==case['binary_expected'] and term['mpi_receipt']==case['mpi_expected']
    details={};force_rows=[];unexpected=[]
    for phase in ['relax','elec']:
        p=root/phase
        if not p.exists():continue
        for name in ['INCAR','KPOINTS']:assert m.rb(p/name)==m.rb(H/cid/(name+'_'+phase))
        expected_pos=H/cid/'POSCAR' if phase=='relax' else root/'relax/CONTCAR'
        assert m.rb(p/'POSCAR')==m.rb(expected_pos)
        cell,frac,seq=poscar(p/'POSCAR');assert seq==identities and np.allclose(cell,input_cell,rtol=0,atol=1e-10)
        path=p/'vasprun.xml'
        if not path.exists():details[phase]={'complete_XML':False};continue
        try:t=ET.fromstring(m.rb(path))
        except ET.ParseError:
            details[phase]={'complete_XML':False,'partial_preserved':True};continue
        xmlseq=[x.find('c').text.strip() for x in t.findall('atominfo/array[@name="atoms"]/set/rc')];assert xmlseq==identities
        def vec(parent,name):
            ar=parent.find('varray[@name="'+name+'"]');assert ar is not None
            return np.array([list(map(float,x.text.split())) for x in ar.findall('v')])
        initial=t.find('structure[@name="initialpos"]');assert initial is not None
        xc=vec(initial.find('crystal'),'basis');xf=vec(initial,'positions')
        diff=xf-frac;diff-=np.rint(diff);assert np.max(np.abs(diff@cell))<2e-7 and np.max(np.abs(xc-cell))<1e-7
        params={x.get('name'):(x.text or '').strip() for x in t.findall('parameters//i')}
        incar_xml={x.get('name'):(x.text or '').strip() for x in t.findall('incar/i')}
        executed_outcar=m.rb(p/'OUTCAR').decode(errors='replace')
        actual_cutoffs=re.findall(r'\bENCUT\s*=\s*([\d.]+)',executed_outcar)
        assert actual_cutoffs and all(float(v)==450 for v in actual_cutoffs)
        assert float(params['ENMAX'])==float(incar_xml['ENCUT'])==450
        params['ENCUT']=incar_xml['ENCUT']
        distribution=re.search(r'distr:\s+one band on NCORE=\s*(\d+) cores,\s*(\d+) groups',executed_outcar)
        assert distribution and int(distribution[1])==8 and int(distribution[2])==4
        params['NCORE']=distribution[1]
        expected={'ENCUT':450,'ISPIN':2,'ISMEAR':0,'EDIFF':1e-6,'NSW':180 if phase=='relax' else 0,'ISYM':0,'NCORE':8,'IALGO':38,'IBRION':2 if phase=='relax' else -1}
        for key,value in expected.items():assert abs(float(params[key])-value)<=max(abs(value)*1e-8,1e-12),(phase,key,params.get(key))
        if phase=='relax':assert float(params['EDIFFG'])==-.02
        else:assert float(params['SIGMA'])==.04
        types=[[z.text.strip() for z in row.findall('c')] for row in t.findall('atominfo/array[@name="atomtypes"]/set/rc')]
        assert all('PAW_PBE' in row[4] for row in types)
        neutral=sum(int(row[0])*float(row[3]) for row in types);assert abs(float(params['NELECT'])-neutral)<1e-8
        k=list(map(int,t.find('kpoints/generation/v[@name="divisions"]').text.split()))
        literal=list(map(int,m.rb(p/'KPOINTS').decode().splitlines()[3].split()));assert k==literal
        calcs=t.findall('calculation');assert calcs
        xmlforces=[vec(c,'forces') for c in calcs];assert all(f.shape==(len(identities),3) and np.isfinite(f).all() for f in xmlforces)
        for step,f in enumerate(xmlforces,1):
            for i,(sp,v) in enumerate(zip(identities,f),1):force_rows.append([phase,step,i,sp,*v,float(np.linalg.norm(v))])
        outcar=m.rb(p/'OUTCAR').decode(errors='replace').splitlines();blocks=[]
        osz=m.rb(p/'OSZICAR').decode(errors='replace')
        total_moments=[float(v) for v in re.findall(r'\bmag=\s*([-+\d.Ee]+)',osz)]
        magnetic_headers=[i for i,l in enumerate(outcar) if 'magnetization (x)' in l]
        site_moments=[]
        if magnetic_headers:
            for l in outcar[magnetic_headers[-1]+1:]:
                v=l.split()
                if v and v[0]=='tot':break
                if v and v[0].isdigit():site_moments.append([int(v[0]),float(v[-1])])
            assert [x[0] for x in site_moments]==list(range(1,len(identities)+1))
        for j,l in enumerate(outcar):
            if 'TOTAL-FORCE (eV/Angst)' in l:blocks.append(np.array([list(map(float,row.split()))[3:] for row in outcar[j+2:j+2+len(identities)]]))
        assert len(blocks)==len(xmlforces);res=max(float(np.max(np.abs(f-g))) for f,g in zip(xmlforces,blocks));assert res<=5.1e-7
        last=t.find('structure[@name="finalpos"]');assert last is not None
        fc,ff,fs=poscar(p/'CONTCAR');df=vec(last,'positions')-ff;df-=np.rint(df)
        assert fs==identities and np.max(np.abs(df@fc))<2e-7 and np.max(np.abs(fc-cell))<1e-7
        resources=[json.loads(l) for l in m.rb(p/'resources.jsonl').decode().splitlines() if l.strip()];assert resources
        guard=all(r['owned_rss_bytes']<=32*1024**3 and r['available_memory_bytes']>=24*1024**3 and r['root_bytes']<3900000000 for r in resources)
        details[phase]={'complete_XML':True,'identities_and_initial_final_geometry_verified':True,'neutral_electrons':neutral,'paw_echoes':types,
            'controls':{k:params.get(k) for k in ['ENCUT','ISPIN','ISMEAR','SIGMA','EDIFF','EDIFFG','NSW','ISYM','NCORE','IALGO','LDIPOL','LREAL','NELECT']},
            'kmesh':k,'force_blocks':len(xmlforces),'XML_OUTCAR_max_force_component_difference_eV_A':res,
            'last_OSZICAR_total_moment_muB':total_moments[-1] if total_moments else None,
            'last_PAW_site_moments_muB':site_moments,
            'magnetic_scope':'SCF total and PAW site moments are different observables; no equality or common-branch assumption.',
            'last_XML_max_force_eV_A':float(np.linalg.norm(xmlforces[-1],axis=1).max()),'sampled_resource_guards_pass':guard,
            'stage_time_within_original_cap':term['stages'][phase]['elapsed_seconds']<=(7200 if phase=='relax' else 1800)}
    # The older independent reader supplies both SCF convergence quantities and band occupations.
    r=m.slab(cid,term)
    valid=term.get('exit_code')==0 and all(d.get('complete_XML') and d.get('sampled_resource_guards_pass') and d.get('stage_time_within_original_cap') for d in details.values())
    suppfile=H/'mpi-session-guard.jsonl'
    samples=[]
    if suppfile.exists():
        for l in suppfile.read_text().splitlines():
            row=json.loads(l)
            if row.get('case')==cid or any('/'+cid+'/' in x.get('cwd','') for x in row.get('handles',[])):samples.append(row)
    snapshot=H/(cid+'-MPI-session-resource-snapshot.json')
    with snapshot.open('x') as f:json.dump(samples,f,indent=2)
    m.rb(snapshot)
    supplemental={}
    for phase in details:
        ss=[row for row in samples if row.get('event')=='SAMPLE' and row.get('phase')==phase]
        oldrows=[json.loads(l) for l in m.rb(root/phase/'resources.jsonl').decode().splitlines() if l.strip()]
        if ss:
            assert all(row['engine_pid']==term['stages'][phase]['engine_pid'] and row['engine_start_ticks']==term['stages'][phase]['engine_start_ticks'] for row in ss)
            supplemental[phase]={'samples':len(ss),'first_full_session_sample_epoch':ss[0]['epoch'],
                'delay_after_first_worker_sample_seconds':ss[0]['epoch']-oldrows[0]['epoch'],
                'largest_between_sample_gap_seconds':max((b['epoch']-a['epoch'] for a,b in zip(ss,ss[1:])),default=0),
                'observed_gaps_over_30_seconds':[{'before_epoch':a['epoch'],'after_epoch':b['epoch'],'seconds':b['epoch']-a['epoch']} for a,b in zip(ss,ss[1:]) if b['epoch']-a['epoch']>30],
                'maximum_sampled_owned_RSS_bytes':max(row['owned_RSS_bytes'] for row in ss),
                'minimum_sampled_MemAvailable_bytes':min(row['MemAvailable_bytes'] for row in ss),
                'guard_stop_events':[row for row in samples if row.get('event')=='ORIGINAL_RESOURCE_GUARD_STOP'],
                'sampled_limits_met':all(row['owned_RSS_bytes']<=32*1024**3 and row['MemAvailable_bytes']>=24*1024**3 for row in ss)}
        else:supplemental[phase]={'samples':0,'coverage':'No full-session samples available'}
    r.update(case=cid,terminal_status=term['status'],terminal_exit_code=term['exit_code'],details=details,
             supplemental_MPI_session_resources=supplemental,
             resource_scope='Original worker PGID samples omit individual MPI rank groups; use full-session samples, disclose any delay, and do not infer unobserved historical peaks.',
             scientific_engine_calls_by_reader=0,original_thresholds_unchanged=True)
    valid=valid and all(v.get('sampled_limits_met',False) for v in supplemental.values())
    r['qualified_relax_and_static']=valid and r['static_electronic_qualified'] and set(details)=={'relax','elec'} and details['relax']['last_XML_max_force_eV_A']<.02
    if not r['qualified_relax_and_static']:r['scientific_credit']='No qualified paired relaxed/static endpoint; partial measurements retained.'
    else:r['scientific_credit']='Ionic and electronic convergence at the frozen finite cell, mesh and seed; not parameter or magnetic-ground-state convergence. Resource coverage is separately disclosed.'
    csvpath=H/(cid+'-all-force-blocks.csv')
    with csvpath.open('x') as f:
        w=csv.writer(f);w.writerow(['phase','ionic_step','atom_id','species','fx_eV_A','fy_eV_A','fz_eV_A','norm_eV_A']);w.writerows(force_rows)
    m.rb(csvpath);r.update(sources=m.PINS,base_reader_sha256=PIN,detail_reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with dest.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps({'case':cid,'ionic_converged':r['ionic_converged'],'qualified_relax_and_static':r['qualified_relax_and_static'],
        'force':{p:d.get('last_XML_max_force_eV_A') for p,d in details.items()}},indent=2))
if __name__=='__main__':main(sys.argv[1])
