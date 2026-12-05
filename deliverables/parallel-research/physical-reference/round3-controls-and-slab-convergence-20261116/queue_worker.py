"""One serial queue for the five explicitly authorized cases, no retries."""
from pathlib import Path
import os,sys,json,subprocess,time,signal,traceback
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grace_worker as g
BINARY=os.environ["BRAVAIS_GRACE_BIN"]
MODEL=os.environ["BRAVAIS_GRACE_MODEL"]
root=Path(__file__).resolve().parent
plan=json.loads((root/'plan.json').read_text());state={'status':'QUEUE_STARTED','runner_pid':os.getpid(),'runner_start_ticks':g.proc(os.getpid())['start_ticks'],'started_epoch':time.time(),'cases':{},'plan_receipt':g.receipt(root/'plan.json')};started=time.monotonic();child=None
try:
 for cid in plan['order']:
  r=root/cid
  if (r/'response').exists():raise RuntimeError('Existing case output; never rerun '+cid)
  if time.monotonic()-started>=plan['queue_wall_seconds']-30:raise RuntimeError('Queue wall budget exhausted')
  if g.available_memory()<24*1024**3:raise RuntimeError('Available RAM admission, queue preserved')
  if cid.startswith('control-'):
   if g.gpu_memory(3)<3000:raise RuntimeError('Original v5 GPU admission unavailable, queue preserved')
   argv=[sys.executable,'-I','-B',str(root/'grace_worker.py'),'--root',str(r),'--binary',BINARY,'--model',MODEL]
  else:argv=[sys.executable,'-I','-B',str(root/'slab_worker.py'),str(r)]
  with (r/'bootstrap.stdout').open('xb') as out,(r/'bootstrap.stderr').open('xb') as err:
   child=subprocess.Popen(argv,cwd=r,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True)
   p=g.proc(child.pid);state.update(status='CASE_RUNNING',current_case=cid,child_pid=child.pid,child_start_ticks=p['start_ticks']);g.write_progress(root/'queue-progress.json',state)
   child.wait(timeout=plan['case_wall_seconds'][cid]+15)
  terminal=r/'response/terminal.json'
  if not terminal.exists():raise RuntimeError('Missing case terminal, not safe to advance')
  term=json.loads(terminal.read_text());live=[]
  for entry in Path('/proc').iterdir():
   if not entry.name.isdigit():continue
   try:
    cwd=os.readlink(entry/'cwd');fields=(entry/'stat').read_text().rsplit(')',1)[1].split()
    if fields[0]!='Z' and (cwd==str(r) or cwd.startswith(str(r)+'/')):live.append(int(entry.name))
   except (FileNotFoundError,PermissionError,ProcessLookupError):pass
  if live:raise RuntimeError('Live task descendants remain; not advancing '+str(live))
  state['cases'][cid]={'exit_code':child.returncode,'status':term['status'],'terminal_receipt':g.receipt(terminal),'verified_live_processes':[]};g.write_progress(root/'queue-progress.json',state)
 state['status']='FIVE_CASES_TERMINAL_PENDING_INDEPENDENT_READBACK'
except BaseException as e:
 state.update(status='QUEUE_STOPPED_PRESERVED',error=str(e),traceback=traceback.format_exc())
 # No signal to unrelated jobs; active child has its own frozen watchdog. Status remains explicit.
finally:
 state.update(elapsed_seconds=time.monotonic()-started,finished_epoch=time.time());g.write_progress(root/'queue-progress.json',state)
 with (root/'queue-terminal.json').open('x') as f:json.dump(state,f,indent=2)
