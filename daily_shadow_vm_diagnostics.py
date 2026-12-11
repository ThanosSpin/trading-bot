"""Read-only VM diagnostics and reuse of matching shadow-only environments."""


def vm_diagnostics():
    import datetime,json,os,shutil,subprocess
    from pathlib import Path
    home=Path.home();memory={}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            name,value=line.split(':',1)
            if name in ['MemTotal','MemAvailable','SwapTotal','SwapFree']:memory[name]=int(value.split()[0])*1024
    except (OSError,ValueError):pass
    oom=[];journal_access='unavailable'
    for prefix in [[],['sudo','-n']]:
        try:
            r=subprocess.run(prefix+['journalctl','-k','--since','-2 hours','--no-pager'],capture_output=True,text=True,timeout=15)
            if r.returncode==0:
                journal_access='readable'
                oom=[line for line in r.stdout.splitlines() if any(term in line.lower() for term in ['out of memory','oom-kill','killed process'])][-20:]
                break
        except (OSError,subprocess.SubprocessError):pass
    phases=[]
    for pattern in ['*/install.log','*/tests.log']:
        paths=sorted((home/'daily-shadow-handoffs').glob(pattern),key=lambda p:p.stat().st_mtime,reverse=True)
        for path in paths[:2]:
            try:
                result=path.with_suffix('.exitcode')
                phases.append({'path':str(path),'exit_code':result.read_text().strip() if result.exists() else None,
                               'tail':path.read_text(errors='replace').splitlines()[-50:]})
            except OSError:pass
    disk=shutil.disk_usage(home)
    return {'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'memory_bytes':memory,
            'free_disk_bytes':disk.free,'load_average':list(os.getloadavg()),'kernel_journal':journal_access,
            'oom_events_last_2h':oom,'recent_phase_logs':phases}


def matching_shadow_venv(home,expected,explicit=None):
    import json,subprocess
    from pathlib import Path
    root=Path(home)/'.venvs'
    paths=[Path(explicit)] if explicit else sorted(root.glob('daily-shadow-*'),reverse=True)
    probe='import json,importlib.metadata as m; print(json.dumps({p:m.version(p) for p in '+repr(list(expected))+'}))'
    for path in paths:
        # Never install into a production environment through this option.
        if path.resolve().parent!=root.resolve() or not path.name.startswith('daily-shadow-'):
            if explicit:raise ValueError('Reuse is restricted to ~/.venvs/daily-shadow-*')
            continue
        python=path/'bin/python'
        if not python.is_file():continue
        try:
            r=subprocess.run([str(python),'-c',probe],capture_output=True,text=True,timeout=20,check=True)
            if json.loads(r.stdout)==expected:return str(path)
        except (OSError,ValueError,subprocess.SubprocessError):pass
    if explicit:raise ValueError('Requested shadow venv does not match pinned dependencies')
    return None
