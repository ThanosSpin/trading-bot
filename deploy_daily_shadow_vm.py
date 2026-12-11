#!/usr/bin/env python3
"""Deploy isolated daily shadow through a user-authenticated SSH control session.

Run in a normal laptop Terminal. This launcher uses only the standard library;
shadow operations run with the specified tradingbot_env interpreter. It never
updates the live checkout, production environment, model files or cron jobs.
"""
import argparse
import datetime as dt
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parent
REMOTE='https://github.com/ThanosSpin/trading-bot.git'
BRANCH='research/daily-shadow-vm'
from daily_shadow_vm_python import interpreter_inventory,install_shadow_python
from daily_shadow_vm_diagnostics import vm_diagnostics,matching_shadow_venv
HOST='thanosspinoulas@compute.2280752642261862300'


def run(command,*,cwd=None,capture=False,input=None):
    result=subprocess.run([str(x) for x in command],cwd=cwd,input=input,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=None,check=True)
    return result.stdout.decode() if capture else None


class Remote:
    def __init__(self,socket,host):self.socket=str(socket);self.host=host
    def check(self):run(['ssh','-S',self.socket,'-O','check',self.host])
    def execute(self,command,*,capture=False,input=None):
        # Never fall back to another authentication or network route.
        self.check()
        return run(['ssh','-S',self.socket,'-o','ControlMaster=no','-o','BatchMode=yes',
                    '-o','ProxyCommand=false',self.host,command],capture=capture,input=input)
    def python(self,script):return json.loads(self.execute('python3 -',capture=True,input=script.encode()))


def local_command(python,script,*args,capture=False):
    return run([python,ROOT/script,*args],cwd=ROOT,capture=capture)


def local_status(python,store):
    return json.loads(local_command(python,'daily_shadow_adapter.py','status','--store',store,capture=True))


def stop_source(python,store):
    was_running=local_status(python,store)['worker_running']
    if was_running:local_command(python,'daily_shadow_adapter.py','stop','--store',store)
    deadline=time.monotonic()+30
    while local_status(python,store)['worker_running']:
        if time.monotonic()>=deadline:raise RuntimeError('Source worker did not stop; refusing VM activation')
        time.sleep(.5)
    return was_running


def receive_bundle(remote,bundle,destination):
    # Reject traversal, links and overwrites. Never extract into an existing store.
    script='''import io,os,tarfile,sys\nfrom pathlib import Path\nroot=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)\nwith tarfile.open(fileobj=sys.stdin.buffer,mode="r|gz") as archive:\n for member in archive:\n  name=Path(member.name)\n  if name.is_absolute() or ".." in name.parts or not member.isfile():raise ValueError("Invalid handoff member")\n  path=root/name;path.parent.mkdir(parents=True,exist_ok=True)\n  with archive.extractfile(member) as source,path.open("xb") as target:\n   import shutil;shutil.copyfileobj(source,target)\n'''
    archive=bundle.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as out:
        for path in sorted(bundle.rglob('*')):
            if path.is_symlink():raise ValueError('Symlink in handoff bundle')
            if path.is_file():out.add(path,arcname=str(path.relative_to(bundle)),recursive=False)
    remote.execute('python3 -c '+shlex.quote(script)+' '+shlex.quote(destination),input=archive.read_bytes())


def receive_file(remote,source,destination):
    body=Path(source).read_bytes();checksum=hashlib.sha256(body).hexdigest()
    script='''import hashlib,sys\nfrom pathlib import Path\npath=Path(sys.argv[1]);body=sys.stdin.buffer.read()\nif hashlib.sha256(body).hexdigest()!=sys.argv[2]:raise ValueError("Transport checksum mismatch")\npath.parent.mkdir(parents=True,exist_ok=True)\nwith path.open("xb") as out:out.write(body)\n'''
    remote.execute('python3 -c '+shlex.quote(script)+' '+shlex.quote(destination)+' '+checksum,input=body)


def logged_phase(remote,script,path):
    """Retain output/exit status on the VM even when the SSH stream fails."""
    q=shlex.quote
    result=q(str(Path(path).with_suffix('.exitcode')))
    command=(f'set +e\n( set -eu\n{script}\n) >{q(path)} 2>&1\n'
             f'rc=$?\nprintf \'%s\\n\' "$rc" >{result}\ntail -n 80 {q(path)}\nexit "$rc"')
    remote.execute(command)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control-socket',type=Path,default=Path('/tmp/daily-shadow-vm-session/control'))
    p.add_argument('--host',default=HOST)
    default_python=Path.home()/'anaconda3/envs/tradingbot_env/bin/python'
    p.add_argument('--local-python',type=Path,default=default_python if default_python.exists() else Path(sys.executable))
    p.add_argument('--source-store',type=Path,default=ROOT/'logs/daily_shadow')
    p.add_argument('--vm-python',help='Explicit existing VM Python 3.10-3.13 with venv support')
    p.add_argument('--no-managed-python',action='store_true',help='Stop if no suitable interpreter exists instead of installing private Python 3.10')
    p.add_argument('--vm-env-file',help='Existing VM .env path; never copied from the laptop')
    p.add_argument('--code-bundle',type=Path,default=ROOT/'logs/daily-shadow-vm-code.bundle',help='Verified source Git bundle, prepared with the pushed checkpoint')
    p.add_argument('--diagnose-only',action='store_true',help='Save read-only VM resource and phase-log diagnostics, then exit')
    p.add_argument('--vm-venv',help='Reuse an exact pinned environment under ~/.venvs/daily-shadow-*')
    p.add_argument('--preflight-only',action='store_true',help='Install and verify; keep the laptop authoritative')
    args=p.parse_args();remote=Remote(args.control_socket,args.host);remote.check()
    diagnostic=remote.python(inspect.getsource(vm_diagnostics)+'\nimport json\nprint(json.dumps(vm_diagnostics()))\n')
    diagnostic_path=ROOT/'logs'/('vm-diagnostics-'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    diagnostic_path.parent.mkdir(exist_ok=True)
    diagnostic_path.write_text(json.dumps(diagnostic,indent=2)+'\n')
    print('VM diagnostics:',diagnostic_path,flush=True)
    if args.diagnose_only:
        print(json.dumps(diagnostic,indent=2));return
    memory=diagnostic['memory_bytes']
    if memory and memory.get('MemAvailable',0)<384*1024**2 and memory.get('SwapFree',0)<512*1024**2:
        raise RuntimeError('VM memory headroom is low; inspect diagnostics before running tests. No source worker was stopped.')

    run([args.local_python,'-c','import catboost, pandas, pyarrow; import predictive_model.daily_shadow'],cwd=ROOT)
    revision=run(['git','ls-remote',REMOTE,'refs/heads/'+BRANCH],capture=True).split()[0]
    if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):raise ValueError('Invalid origin revision')
    bundle_revision=run(['git','bundle','list-heads',args.code_bundle,'refs/heads/'+BRANCH],capture=True).split()[0]
    if bundle_revision!=revision:raise RuntimeError('Source bundle does not match the current origin checkpoint')
    probe=inspect.getsource(interpreter_inventory)+'\nimport json\nprint(json.dumps(interpreter_inventory('+repr(args.vm_python)+')))\n'
    info=remote.python(probe)
    if info['existing_shadow_workers']:raise RuntimeError('An existing VM shadow worker must be reconciled before deployment')
    if info['free_disk_bytes']<512*1024**2:raise RuntimeError('Less than 512MiB free disk; stop before deployment')
    print('VM interpreter inventory:',json.dumps(info['interpreters']),flush=True)
    if info['python'] is None:
        if args.vm_python or args.no_managed_python:raise RuntimeError('No supported VM interpreter with venv/ensurepip; see inventory or use --vm-python')
        print('Installing private Python 3.10 for shadow only; system/live Python stays unchanged.',flush=True)
        bootstrap=inspect.getsource(install_shadow_python)+'\nimport json\nprint(json.dumps(install_shadow_python('+repr(info['home'])+')))\n'
        receipt=remote.python(bootstrap);info['python']=receipt['python'];info['managed_python']=receipt
        check=remote.python(inspect.getsource(interpreter_inventory)+'\nimport json\nprint(json.dumps(interpreter_inventory('+repr(info['python'])+')))\n')
        if not check['python']:raise RuntimeError('Managed interpreter failed verification')
    home=info['home'];checkout=f'{home}/trading-bot-daily-shadow-{revision[:12]}'
    expected={line.split('==')[0]:line.split('==')[1] for line in (ROOT/'requirements-daily-shadow.txt').read_text().splitlines() if '==' in line and not line.startswith('#')}
    reuse=remote.python(inspect.getsource(matching_shadow_venv)+'\nimport json\nprint(json.dumps(matching_shadow_venv('+repr(home)+','+repr(expected)+','+repr(args.vm_venv)+')))\n')
    if not reuse and info['free_disk_bytes']<3*1024**3:raise RuntimeError('Fresh dependency installation requires 3GiB free disk; no matching shadow environment was found')
    venv=reuse or f'{home}/.venvs/daily-shadow-{revision[:12]}';python=f'{venv}/bin/python'
    if reuse:print('Reusing verified shadow environment:',venv,flush=True)
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    parent=ROOT/'logs'/f'vm-deploy-{stamp}';parent.mkdir(parents=True,exist_ok=False)
    destination=f'{home}/daily-shadow-handoffs/{stamp}'
    code=destination+'/code.bundle';receive_file(remote,args.code_bundle,code)
    print('Installing isolated revision',revision,'at',checkout,flush=True)
    q=shlex.quote
    setup=f'''set -eu
if [ ! -e {q(checkout)} ]; then git clone --single-branch --branch {q(BRANCH)} {q(code)} {q(checkout)}; fi
cd {q(checkout)}
test "$(git rev-parse HEAD)" = {q(revision)}
test -z "$(git status --porcelain)"
git remote set-url origin {q(REMOTE)}
{q(info['python'])} -c 'import sys; assert (3,10) <= sys.version_info[:2] < (3,14), "Use Python 3.10-3.13 for the pinned shadow dependencies"'
if [ ! -e {q(venv)} ]; then {q(info['python'])} -m venv {q(venv)}; fi
{q(python)} -m pip install --no-cache-dir -r requirements-daily-shadow.txt
'''
    print('VM installation log:',destination+'/install.log',flush=True)
    logged_phase(remote,setup,destination+'/install.log')
    tests='\n'.join('OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '+shlex.join(['nice','-n','10',python,'-m','unittest',module]) for module in ['tests.test_daily_shadow','tests.test_daily_broad_training','tests.test_daily_portfolio_nav','tests.test_daily_training_mix'])
    print('VM validation log:',destination+'/tests.log',flush=True)
    logged_phase(remote,'cd '+q(checkout)+'\n'+tests,destination+'/tests.log')
    env_path=args.vm_env_file
    if env_path is None:
        paths=remote.python('''import json\nfrom pathlib import Path\nhome=Path.home();paths=[home/"trading-bot/.env",home/"trading_bot/.env"]\nprint(json.dumps([str(p) for p in paths if p.is_file()]))\n''')
        if len(paths)!=1:raise RuntimeError('Specify --vm-env-file with the existing VM credential file; no secrets were copied')
        env_path=paths[0]
    link=checkout+'/.env'
    remote.execute(f'''set -eu
test -f {q(env_path)}
if [ -L {q(link)} ]; then test "$(readlink {q(link)})" = {q(env_path)}; else test ! -e {q(link)}; ln -s {q(env_path)} {q(link)}; fi''')
    def vm(command,bundle,capture=False):
        base=[python,f'{checkout}/daily_shadow_adapter.py',command,'--store',bundle+'/store','--artifact-dir',bundle+'/artifacts']
        if command=='health':base+=['--check-data']
        text=remote.execute('cd '+q(checkout)+' && '+shlex.join(base),capture=capture)
        return json.loads(text) if capture else None
    def verify(bundle):
        remote.execute('cd '+q(checkout)+' && '+shlex.join([python,'daily_shadow_handoff.py','verify','--bundle',bundle]))
        return vm('health',bundle,capture=True)
    preview=parent/'preflight'
    local_command(args.local_python,'daily_shadow_handoff.py','package','--snapshot','--store',args.source_store,'--bundle',preview)
    receive_bundle(remote,preview,destination+'/preflight')
    health=verify(destination+'/preflight');print('VM preflight passed:',json.dumps(health),flush=True)
    if args.preflight_only:
        print('Preflight only: laptop remains authoritative. No VM worker was started.');return
    source_stopped=False;source_was_running=False;remote_activation_attempted=False
    try:
        source_was_running=stop_source(args.local_python,args.source_store);source_stopped=True
        final=parent/'final'
        local_command(args.local_python,'daily_shadow_handoff.py','package','--store',args.source_store,'--bundle',final)
        metadata=json.loads((final/'handoff.json').read_text())
        if metadata['live_snapshot']:raise RuntimeError('Refusing live snapshot for final cutover')
        target=destination+'/final';receive_bundle(remote,final,target);verify(target)
        # From here, connection failure may leave VM activation uncertain. Never
        # restart the laptop automatically after attempting to start the VM.
        remote_activation_attempted=True;vm('start',target)
        deadline=time.monotonic()+180
        while True:
            status=vm('status',target,capture=True)
            if status.get('worker_healthy'):break
            if time.monotonic()>=deadline:raise RuntimeError('VM worker did not become healthy; laptop remains stopped')
            time.sleep(2)
        result={'revision':revision,'vm_checkout':checkout,'vm_python':python,'vm_store':target+'/store',
                'vm_base_python':info['python'],'managed_python':info.get('managed_python'),
                'vm_artifacts':target+'/artifacts','transferred_journal_head':metadata['journal_head'],
                'transferred_events':metadata['events'],'vm_status':status,'source_worker_running':local_status(args.local_python,args.source_store)['worker_running'],
                'production_changes':False,'reboot_service_installed':False}
        if result['source_worker_running']:raise RuntimeError('Source worker unexpectedly restarted; investigate before continuing')
        (parent/'deployment.json').write_text(json.dumps(result,indent=2)+'\n')
        print('VM CUTOVER VERIFIED\n'+json.dumps(result,indent=2),flush=True)
    except BaseException:
        if source_stopped and source_was_running and not remote_activation_attempted:
            print('VM was not started; restarting original laptop worker.',file=sys.stderr)
            local_command(args.local_python,'daily_shadow_adapter.py','start','--store',args.source_store)
        elif remote_activation_attempted:
            print('VM activation was attempted. Laptop stays stopped to prevent duplicate authoritative workers. Check the VM before rollback.',file=sys.stderr)
        raise

if __name__=='__main__':
    try:main()
    except subprocess.CalledProcessError as exc:
        if exc.returncode==255:
            print('SSH transport failed (255); this does not establish a model/test failure. Remote phase logs are retained. Reconnect if needed, then run --diagnose-only before retrying.',file=sys.stderr)
        else:print('Deployment command failed with exit code '+str(exc.returncode)+'. Review the reported phase log.',file=sys.stderr)
        sys.exit(exc.returncode if 0<exc.returncode<256 else 1)
