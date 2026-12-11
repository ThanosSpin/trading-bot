#!/usr/bin/env python3
"""Install isolated shadow supervision/monitoring using the existing VM handoff.

Run from a normal laptop Terminal. Uses sudo only for three named systemd units.
The frozen VM checkout, candidate hashes and append-only journal stay in place.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from deploy_daily_shadow_vm import Remote,receive_file,local_status

ROOT=Path(__file__).resolve().parent
WORKER='tradingbot-daily-shadow.service'
MONITOR='tradingbot-daily-shadow-monitor.service'
TIMER='tradingbot-daily-shadow-monitor.timer'
MARKER='# Managed by Trading Bot daily shadow services'


def build_calendar(start):
    import datetime as dt
    from zoneinfo import ZoneInfo
    import pandas as pd
    import pandas_market_calendars as mcal
    table=mcal.get_calendar('NYSE').schedule(start_date=start,end_date=pd.Timestamp(start)+pd.Timedelta(days=400))
    rows=[]
    for day,row in table.iterrows():
        available=dt.datetime.combine(day.date()+dt.timedelta(days=1),dt.time(0,20),tzinfo=ZoneInfo('America/New_York')).astimezone(dt.timezone.utc)
        rows.append({'trade_date':str(day.date()),'forecast_deadline':(row.market_open-pd.Timedelta(minutes=5)).isoformat(),
                     'settlement_available':available.isoformat()})
    if len(rows)<60 or rows[0]['trade_date']!=start:raise ValueError('Invalid review calendar/start')
    return rows


def unit_path(value):
    if not re.fullmatch(r'/[A-Za-z0-9_./-]+',value):raise ValueError('Unsupported systemd path')
    return value


def render_units(config,release,user):
    if not re.fullmatch(r'[a-z_][a-z0-9_-]*',user):raise ValueError('Unsupported service user')
    for key in ['python','store','checkout','artifact_dir']:unit_path(config[key])
    unit_path(release);python=config['python'];store=config['store'];settings=release+'/config.json'
    common=f'''User={user}
WorkingDirectory={config['checkout']}
Environment=PYTHONUNBUFFERED=1
Environment=OMP_NUM_THREADS=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=MKL_NUM_THREADS=1
Environment=MPLCONFIGDIR={store}/runtime-cache/matplotlib
Environment=XDG_CACHE_HOME={store}/runtime-cache
Nice=10
CPUWeight=20
IOWeight=20
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths={store}
StandardOutput=journal
StandardError=journal
'''
    worker=f'''{MARKER}
[Unit]
Description=Isolated Trading Bot daily virtual shadow
Wants=network-online.target
After=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
{common}ExecStart={python} {release}/supervisor.py --config {settings}
Restart=always
RestartSec=30s
TimeoutStopSec=45s
KillMode=control-group

[Install]
WantedBy=multi-user.target
'''
    monitor=f'''{MARKER}
[Unit]
Description=Daily shadow integrity, health and 60-session review
After={WORKER}

[Service]
Type=oneshot
{common}ExecStart={python} {release}/monitor.py --config {settings}
TimeoutStartSec=120s
MemoryMax=128M
'''
    timer=f'''{MARKER}
[Unit]
Description=Check daily shadow health every five minutes

[Timer]
OnBootSec=90s
OnCalendar=*-*-* *:00/5:00
AccuracySec=30s
Persistent=true
Unit={MONITOR}

[Install]
WantedBy=timers.target
'''
    return {WORKER:worker,MONITOR:monitor,TIMER:timer}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deployment',type=Path)
    p.add_argument('--control-socket',type=Path,default=Path('/tmp/daily-shadow-vm-session/control'))
    p.add_argument('--host',default='thanosspinoulas@compute.2280752642261862300')
    p.add_argument('--status',action='store_true',help='Fetch current service health and any review checkpoints without changing the VM')
    p.add_argument('--local-python',type=Path,default=Path.home()/'anaconda3/envs/tradingbot_env/bin/python')
    args=p.parse_args()
    if not args.status:
        (ROOT/'logs').mkdir(exist_ok=True)
        installation_lock=(ROOT/'logs/daily-shadow-service-install.lock').open('a+')
        try:fcntl.flock(installation_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another shadow service installation is already running')
    reports=sorted((ROOT/'logs').glob('vm-deploy-*/deployment.json'))
    path=args.deployment or (reports[-1] if reports else None)
    if path is None:raise ValueError('No verified VM deployment report; provide --deployment')
    deployment=json.loads(path.read_text());remote=Remote(args.control_socket,args.host);remote.check()
    if args.status:
        script='''import datetime,json,subprocess\nfrom pathlib import Path\nstore=Path('''+repr(deployment['vm_store'])+''');folder=store/'reports/ops'\nread=lambda p:json.loads(p.read_text()) if p.exists() else None\nhealth=read(folder/'health.json');now=datetime.datetime.now(datetime.timezone.utc)\nunits={}\nfor unit in ['tradingbot-daily-shadow.service','tradingbot-daily-shadow-monitor.timer']:\n r=subprocess.run(['systemctl','show',unit,'--property=ActiveState,UnitFileState'],capture_output=True,text=True)\n units[unit]=r.stdout.strip().splitlines()\nvalue={'health':health,'units':units,'monitor_status_stale':not health or (now-datetime.datetime.fromisoformat(health['checked_at'])).total_seconds()>600,'reviews':{name:read(folder/(name+'.json')) for name in ['first_60_scheduled_sessions','first_60_settled_sessions']}}\nprint(json.dumps(value))\n'''
        value=remote.python(script)
        output=ROOT/'logs'/('service-status-'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
        output.write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value,indent=2));print('Saved:',output);return
    source=local_status(args.local_python,ROOT/'logs/daily_shadow')
    if source['worker_running']:raise RuntimeError('Laptop worker is running; reconcile authority before service installation')
    config={k:deployment[v] for k,v in [('store','vm_store'),('checkout','vm_checkout'),('python','vm_python'),('artifact_dir','vm_artifacts')]}
    q=shlex.quote
    # No worker is stopped before privilege/tool/ownership checks and preflight.
    remote.execute('command -v systemctl >/dev/null && command -v systemd-analyze >/dev/null && sudo -n true')
    core=[config['python'],config['checkout']+'/daily_shadow_adapter.py']
    options=['--store',config['store'],'--artifact-dir',config['artifact_dir']]
    remote.execute('cd '+q(config['checkout'])+' && '+shlex.join(core+['health']+options))
    from daily_shadow_ops.monitor import read_journal
    inventory=remote.python(inspect.getsource(read_journal)+'''\nimport sqlite3,json,hashlib\nfrom pathlib import Path\ndef canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()\nevents=read_journal('''+repr(config['store'])+''')\nimport os,pwd\nprint(json.dumps({'registry':events[0],'head':events[-1]['event_hash'],'events':len(events),'user':pwd.getpwuid(os.getuid()).pw_name,'home':str(Path.home())}))\n''')
    registry=inventory['registry'];start=registry['payload']['tracking_start_trade_date']
    program=inspect.getsource(build_calendar)+'\nimport json\nprint(json.dumps(build_calendar('+repr(start)+')))\n'
    sessions=json.loads(subprocess.check_output([str(args.local_python),'-c',program],text=True))
    config.update({'schema':'daily_shadow_ops_v1','registry_hash':registry['event_hash'],'review_sessions':60,
                   'hang_timeout_seconds':900,'sessions':sessions,'automatic_promotion':False})
    files={name:(ROOT/'daily_shadow_ops'/name).read_bytes() for name in ['monitor.py','supervisor.py']}
    files['config.json']=(json.dumps(config,sort_keys=True,indent=2)+'\n').encode()
    checksum=hashlib.sha256(inspect.getsource(render_units).encode()+b''.join(name.encode()+files[name] for name in sorted(files))).hexdigest()
    release=inventory['home']+'/.local/share/tradingbot-daily-shadow-ops/'+checksum[:16]
    units=render_units(config,release,inventory['user']);files.update({name:value.encode() for name,value in units.items()})
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ');folder=ROOT/'logs'/('service-install-'+stamp);folder.mkdir(parents=True)
    # A unique staging directory makes transfers overwrite-safe, then verifies an
    # existing release byte-for-byte before reusing it on an idempotent rerun.
    staging=release+'-staging-'+stamp
    for name,body in files.items():
        local=folder/name;local.write_bytes(body);receive_file(remote,local,staging+'/'+name)
    hashes={name:hashlib.sha256(body).hexdigest() for name,body in files.items()}
    script='''import hashlib,json,os,shutil\nfrom pathlib import Path\nstaging=Path('''+repr(staging)+''');release=Path('''+repr(release)+''');expected='''+repr(hashes)+'''\nfor name,checksum in expected.items():\n if hashlib.sha256((staging/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Ops transfer checksum mismatch')\nif release.exists():\n for name,checksum in expected.items():\n  if hashlib.sha256((release/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Existing ops release differs')\n shutil.rmtree(staging)\nelse:os.rename(staging,release)\nfor name in '''+repr(list(units))+''':\n path=Path('/etc/systemd/system')/name\n if path.exists() and not path.read_text().startswith('''+repr(MARKER)+'''):raise ValueError('Refusing to overwrite an unmanaged unit')\nprint(json.dumps({'release':str(release),'files_verified':len(expected)}))\n'''
    print(remote.python(script),flush=True)
    remote.execute('systemd-analyze verify '+shlex.join([release+'/'+name for name in units]))
    for name in units:remote.execute('sudo -n install -m 0644 '+q(release+'/'+name)+' '+q('/etc/systemd/system/'+name))
    remote.execute('sudo -n systemctl daemon-reload')
    conversion_started=False
    try:
        conversion_started=True
        remote.execute('sudo -n systemctl stop '+q(TIMER)+' '+q(MONITOR)+' '+q(WORKER))
        remote.execute('cd '+q(config['checkout'])+' && '+shlex.join(core+['stop']+options))
        # Lock verification is lightweight; no extra ML process every poll.
        check='''import fcntl,json\nfrom pathlib import Path\nf=(Path('''+repr(config['store'])+''')/'worker.lock').open('a+')\ntry:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);running=False\nexcept BlockingIOError:running=True\nprint(json.dumps(running))\n'''
        deadline=time.monotonic()+60
        while remote.python(check):
            if time.monotonic()>deadline:raise RuntimeError('Prior VM shadow worker did not release its lock')
            time.sleep(2)
        remote.execute('sudo -n systemctl enable --now '+q(WORKER)+' '+q(TIMER))
        deadline=time.monotonic()+300
        while True:
            remote.execute('sudo -n systemctl start '+q(MONITOR)+' || true')
            health=remote.python('import json\nfrom pathlib import Path\nprint((Path('+repr(config['store'])+")/'reports/ops/health.json').read_text())\n")
            if health.get('healthy'):break
            if time.monotonic()>deadline:raise RuntimeError('Managed shadow did not become healthy; inspect service logs')
            time.sleep(5)
        after=remote.python(inspect.getsource(read_journal)+'''\nimport sqlite3,json,hashlib\nfrom pathlib import Path\ndef canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()\ne=read_journal('''+repr(config['store'])+''')\nassert e['''+str(inventory['events']-1)+''']['event_hash']=='''+repr(inventory['head'])+'''\nprint(json.dumps({'journal_head':e[-1]['event_hash'],'events':len(e),'prior_prefix_preserved':True}))\n''')
        active=remote.execute('systemctl is-enabled '+WORKER+' '+TIMER+' && systemctl is-active '+WORKER+' '+TIMER,capture=True)
        if active.splitlines()!=['enabled','enabled','active','active']:raise RuntimeError('Both shadow units must be enabled and active')
        result={'service_management_verified':True,'vm_release':release,'worker_service':WORKER,'health_timer':TIMER,
                'review_trade_date':health['review_trade_date'],'review_available':health['review_available'],
                'health':health,'journal':after,'units':active.splitlines(),'production_changes':False,
                'source_worker_running':False,'automatic_stop_after_60':False,'automatic_promotion':False}
        (folder/'service-install.json').write_text(json.dumps(result,indent=2)+'\n')
        print('SHADOW SERVICES VERIFIED\n'+json.dumps(result,indent=2),flush=True)
    except BaseException:
        print('Service conversion did not verify. Do not start the laptop worker. Inspect sudo systemctl status '+WORKER+' and its journal on the VM.',file=sys.stderr)
        if conversion_started:print('The VM journal remains authoritative; no journal records were rewritten.',file=sys.stderr)
        raise

if __name__=='__main__':main()
