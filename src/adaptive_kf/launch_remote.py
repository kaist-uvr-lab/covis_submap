"""Host-side isolated Docker launch with physical GPU0 process monitoring."""
import subprocess,json,time,re
from pathlib import Path

ROOT=Path('/home/jeonjw/paper2_f20_real_20261211')
UUID='GPU-e87ace67-d816-41b2-5444-743c700186e8'
NAME='paper2-f20-real-20261211'

def processes():
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    return [int(row.split(',')[1]) for row in raw.splitlines() if row.split(',')[0].strip()==UUID]

def owned_identity(cid,attempt):
    query=subprocess.run(['docker','inspect','--format','{{json .}}',cid],capture_output=True,text=True)
    if query.returncode:raise RuntimeError('cannot establish container ownership')
    obj=json.loads(query.stdout)
    if obj.get('Id')!=cid or obj.get('Config',{}).get('Labels',{}).get('paper2.f20.attempt')!=attempt:raise RuntimeError('container ownership mismatch')
    return obj

def stop_owned(cid,attempt):
    owned_identity(cid,attempt)
    subprocess.run(['docker','stop',cid],capture_output=True,check=True)

def remove_owned_stopped(cid,attempt):
    obj=owned_identity(cid,attempt)
    if obj['State']['Running']:raise RuntimeError('refuse removing running container')
    subprocess.run(['docker','rm',cid],capture_output=True,check=True)

def main():
    if processes():raise RuntimeError('GPU0 occupied; not starting')
    existing=subprocess.run(['docker','ps','-aq','--filter','name=^/'+NAME+'$'],capture_output=True,text=True)
    if existing.returncode or existing.stdout.strip():raise RuntimeError('container name occupied or preflight failed')
    expected='sha256:92c90149f08d8b4dddbb2b51ea7ba058de45b25ce28c9a73b5103f89354c023a'
    actual=subprocess.check_output(['docker','image','inspect','inference-hub/submap-baselines:0.1.0','--format','{{.Id}}'],text=True).strip()
    if actual!=expected:raise RuntimeError('container image drift')
    attempt=ROOT/'outputs'/('attempt_'+str(time.time_ns()));attempt.mkdir(parents=True)
    cmd=['docker','create','--name',NAME,'--label','paper2.f20.attempt='+attempt.name,'--gpus','device='+UUID,'--entrypoint','python','--network','none','--shm-size','8g']
    for key,value in {'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONPATH':'/code','F20_GPU_UUID':UUID,'F20_ATTEMPT':attempt.name}.items():cmd+=['-e',key+'='+value]
    mounts=[(str(ROOT/'code'),'/code','ro'),(str(ROOT/'inputs'),'/inputs','ro'),(str(attempt),'/outputs','rw'),('/home/jeonjw/paper2_f18_20261211/model-src/Pi3','/pi3','ro'),('/home/jeonjw/inference_hub_components/submap-baselines/S-VGGT','/vggt','ro'),('/home/jeonjw/inference_hub/weights','/weights','ro')]
    for source,target,mode in mounts:cmd+=['-v',source+':'+target+':'+mode]
    cmd+=['-w','/code','inference-hub/submap-baselines:0.1.0','-B','-u','-m','src.adaptive_kf.run_real_gpu0']
    created=subprocess.run(cmd,capture_output=True,text=True)
    cid=created.stdout.strip()
    if created.returncode or not re.fullmatch('[0-9a-f]{64}',cid):
        (attempt/'attempt.json').write_text(json.dumps(dict(path=str(attempt),exit_code=1,container_exit_code=None,monitor_failed=False,attempt_status='FAILED',failure_stage='create')))
        raise RuntimeError('container creation failed; no owned container to stop')
    p=None;allowed=0;started=''
    with (attempt/'runner.log').open('w') as log,(attempt/'gpu_monitor.jsonl').open('w') as monitor:
        try:
            owned_identity(cid,attempt.name)
            p=subprocess.Popen(['docker','start','-a',cid],stdout=log,stderr=subprocess.STDOUT)
            while p.poll() is None:
                obj=owned_identity(cid,attempt.name)
                allowed=int(obj['State']['Pid']);started=obj['State']['StartedAt']
                pids=processes();foreign=[pid for pid in pids if pid!=allowed]
                monitor.write(json.dumps(dict(time=time.time(),uuid=UUID,allowed_pid=allowed,pids=pids,foreign_pids=foreign,container_id=cid,container_started=started,query_ok=True))+'\n');monitor.flush()
                if foreign:raise RuntimeError('foreign GPU process observed')
                time.sleep(.5)
            final_obj=owned_identity(cid,attempt.name)
            if final_obj['State']['Running']:raise RuntimeError('container still running after attached client exit')
            container_exit=int(final_obj['State']['ExitCode'])
            pids=processes();foreign=[pid for pid in pids if pid!=allowed]
            monitor.write(json.dumps(dict(time=time.time(),uuid=UUID,allowed_pid=allowed,pids=pids,foreign_pids=foreign,container_id=cid,container_started=started,query_ok=True))+'\n');monitor.flush()
            if foreign:raise RuntimeError('foreign GPU process observed at exit')
        except BaseException:
            # No name-based cleanup. A failed ownership check must never stop anything.
            try:stop_owned(cid,attempt.name)
            except Exception:pass
            if p is not None:
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:pass
            (attempt/'attempt.json').write_text(json.dumps(dict(path=str(attempt),exit_code=1,container_exit_code=None if p is None else p.returncode,monitor_failed=True,attempt_status='FAILED',container_id=cid)))
            try:remove_owned_stopped(cid,attempt.name)
            except Exception:pass
            raise
        print('container exit',p.returncode,flush=True)
        exit_code=p.returncode if p.returncode else container_exit
        record=dict(path=str(attempt),exit_code=exit_code,container_exit_code=container_exit,monitor_failed=False,attempt_status='SUCCEEDED' if exit_code==0 else 'FAILED',container_id=cid)
        (attempt/'attempt.json').write_text(json.dumps(record))
        (ROOT/'latest_attempt.txt').write_text(str(attempt))
        try:remove_owned_stopped(cid,attempt.name)
        except Exception:
            record.update(exit_code=1,attempt_status='FAILED',cleanup_failed=True)
            (attempt/'attempt.json').write_text(json.dumps(record))
            raise
        raise SystemExit(exit_code)

if __name__=='__main__':main()
