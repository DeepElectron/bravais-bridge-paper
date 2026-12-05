"""Finite continuation, original force/SCF thresholds; static only after qualification."""
import os,sys,json,time,subprocess,signal,resource,math,re,shutil,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grace_worker as g
from locpot_reader import extract_locpot_planar_z
POT=Path(os.environ["BRAVAIS_POTCAR_ROOT"]);BIN=(Path(os.environ["BRAVAIS_VASP_BIN_DIR"]) / "vasp_std");MPI=Path(os.environ["BRAVAIS_MPIRUN"])
SHAS={'Si':'2a6df1c19701e5d97aaa59e5470b14653ddbd76935b76dacdd8792eb2eba252c','N':'c3b51ab8258f836d3c8d29beefa95be51fc95b5d0ab7aca6cba204207a69162a','H':'c7c1440066f80b3689496d8a45f8df6af183c40e59b514734edddfaa6840a3be'}
def qualify(p,n):
 t=(p/'OUTCAR').read_text(errors='replace') if (p/'OUTCAR').exists() else ''
 lines=t.splitlines();inds=[i for i,l in enumerate(lines) if 'TOTAL-FORCE (eV/Angst)' in l];forces=[]
 if inds:
  for l in lines[inds[-1]+2:inds[-1]+2+n]:
   v=list(map(float,l.split()));assert len(v)==6;forces.append(v[3:])
 mx=max((math.sqrt(sum(x*x for x in v)) for v in forces),default=None)
 ediff=t.count('aborting loop because EDIFF is reached');blocks=len(inds)
 accuracy='reached required accuracy - stopping structural energy minimisation' in t
 return {'atoms_in_last_force_block':len(forces),'force_blocks':blocks,'EDIFF_reached_markers':ediff,'all_force_blocks_electronically_converged':blocks>0 and ediff>=blocks,'last_max_force_eV_A':mx,'required_accuracy_marker':accuracy,'timing_complete':'General timing and accounting informations for this job:' in t,'ionic_qualified':len(forces)==n and mx is not None and math.isfinite(mx) and mx<.02 and accuracy and ediff>=blocks}
def main(root):
 started=time.monotonic();deadline=started+9030;response=root/'response';response.mkdir();work=root/'private_work';work.mkdir();plan=json.loads((root/'case.json').read_text());n=plan['atoms']
 r={'status':'PREPARING','runner_pid':os.getpid(),'runner_start_ticks':g.proc(os.getpid())['start_ticks'],'started_epoch':time.time(),'engine_calls':0,'returned_engine_calls':0,'stages':{},'cleanup_actions':[],'budget':{'whole_seconds':9030,'relax_seconds':7200,'static_seconds':1800,'owned_rss_max':32*1024**3,'available_memory_min':24*1024**3,'root_bytes_max':4000000000,'root_bytes_guard':3900000000,'public_bytes_max':200000000},'scientific_credit':'PENDING_INDEPENDENT_READBACK','restart':'Saved geometry; fresh density and original magnetic seed, no magnetic-branch guarantee'}
 engine=None;streams=[];stage=None;code=2
 for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM]:signal.signal(sig,g.interrupted)
 signal.setitimer(signal.ITIMER_REAL,9020)
 try:
  pot=b''
  for sp in plan['species_order']:
   p=POT/sp/'POTCAR';assert g.receipt(p)['sha256']==SHAS[sp];pot+=p.read_bytes()
  r['binary_receipt']=g.receipt(BIN);r['mpi_receipt']=g.receipt(MPI);assert r['binary_receipt']==plan['binary_expected'] and r['mpi_receipt']==plan['mpi_expected'];r['potcar_sha256']=__import__('hashlib').sha256(pot).hexdigest()
  if g.available_memory()<24*1024**3:raise RuntimeError('RAM admission')
  # This worker never alters another task or signals a non-owned process group.
  for stage,cap in [('relax',7200),('elec',1800)]:
   w=work/stage;w.mkdir();pub=response/stage;pub.mkdir();r['current_phase']=stage
   for name,src in [('POSCAR',root/'POSCAR' if stage=='relax' else work/'relax/CONTCAR'),('INCAR',root/('INCAR_'+stage)),('KPOINTS',root/('KPOINTS_'+stage))]:shutil.copyfile(src,w/name)
   (w/'POTCAR').write_bytes(pot)
   for name in ['POSCAR','INCAR','KPOINTS']:shutil.copyfile(w/name,pub/name)
   streams=[(pub/'run.stdout').open('xb'),(pub/'run.stderr').open('xb')]
   env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
   argv=['nice','-n','10',str(MPI),'-np','32','--bind-to','core',str(BIN)]
   def childlimits():
    soft,hard=resource.getrlimit(resource.RLIMIT_STACK);resource.setrlimit(resource.RLIMIT_STACK,(hard,hard))
   st=time.monotonic();engine=subprocess.Popen(argv,cwd=w,env=env,stdout=streams[0],stderr=streams[1],start_new_session=True,preexec_fn=childlimits);ep=g.proc(engine.pid);assert ep;engine.r1_start_ticks=ep['start_ticks'];r.update(status='ENGINE_RUNNING',engine_pid=engine.pid,engine_start_ticks=ep['start_ticks']);r['engine_calls']+=1;probe=0
   try:
    while engine.poll() is None:
     now=time.monotonic()
     if now>min(st+cap,deadline-10):raise TimeoutError('Frozen stage/whole time limit')
     if now>=probe:
      res=g.group_stats(engine);res.update(available_memory_bytes=g.available_memory(),root_bytes=g.total_bytes(root),epoch=time.time());r.update(resources=res,current_elapsed_seconds=now-started,stage_elapsed_seconds=now-st)
      with (pub/'resources.jsonl').open('a') as f:f.write(json.dumps(res)+'\n')
      g.write_progress(response/'progress.json',r)
      if res['owned_rss_bytes']>32*1024**3 or res['available_memory_bytes']<24*1024**3 or res['root_bytes']>=3900000000:raise RuntimeError('Resource guard')
      probe=now+5
     time.sleep(.5)
   finally:
    g.stop_owned(engine,min(deadline-1,time.monotonic()+5),r['cleanup_actions'])
    for f in streams:f.close()
    streams=[];r['returned_engine_calls']+=int(engine.poll() is not None)
    for name in ['CONTCAR','OUTCAR','OSZICAR','vasprun.xml','DOSCAR']:
     if (w/name).exists():shutil.copyfile(w/name,pub/name)
    r['stages'][stage]={'engine_exit_code':engine.poll(),'elapsed_seconds':time.monotonic()-st,'engine_pid':engine.pid,'engine_start_ticks':engine.r1_start_ticks}
   if engine.returncode!=0:raise RuntimeError('Engine nonzero')
   q=qualify(w,n);r['stages'][stage]['raw_check']=q
   if stage=='relax' and not q['ionic_qualified']:
    r['status']='IONIC_CRITERION_NOT_MET_PRESERVED';code=3;break
   if stage=='elec':
    if not q['all_force_blocks_electronically_converged'] or not q['timing_complete']:raise RuntimeError('Electronic SCF not qualified')
    if (w/'LOCPOT').exists():(pub/'locpot_planar_z.json').write_text(json.dumps(extract_locpot_planar_z(w/'LOCPOT'))+'\n')
    r['status']='RELAX_AND_STATIC_RETURNED_PENDING_INDEPENDENT_READBACK';code=0
  if g.total_bytes(response)>200000000 or g.total_bytes(root)>4000000000:raise RuntimeError('Final byte budget exceeded')
 except BaseException as e:r.update(status='FAILED_PRESERVED',error=str(e),traceback=traceback.format_exc());code=2
 finally:
  signal.setitimer(signal.ITIMER_REAL,0)
  for sig in [signal.SIGTERM,signal.SIGINT,signal.SIGHUP,signal.SIGALRM]:signal.signal(sig,signal.SIG_IGN)
  if engine is not None:
   try:g.stop_owned(engine,min(deadline-1,time.monotonic()+5),r['cleanup_actions'])
   except Exception as e:r['cleanup_error']=str(e);code=2
  for f in streams:f.close()
  r.update(finished_epoch=time.time(),elapsed_seconds=time.monotonic()-started,exit_code=code,root_bytes_before_terminal=g.total_bytes(root));g.write_progress(response/'progress.json',r)
  r['files']={str(p.relative_to(root)):g.receipt(p) for p in sorted(response.rglob('*')) if p.is_file() and p.name!='terminal.json'}
  with (response/'terminal.json').open('x') as f:json.dump(r,f,indent=2)
 return code
if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1]).resolve()))
