"""Standard-library VM interpreter discovery and isolated Python bootstrap.

Functions are sent as source to the authenticated VM's existing Python. They
must remain self-contained and compatible with older system interpreters.
"""


def interpreter_inventory(explicit=None):
    import json,shutil,subprocess,sys
    from pathlib import Path
    home=Path.home();workers=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            words=path.read_bytes().split(b'\0')
            if b'watch' in words and any(Path(w.decode(errors='replace')).name=='daily_shadow_adapter.py' for w in words):workers.append(path.parent.name)
        except (OSError,ValueError):pass
    choices=[explicit] if explicit else [shutil.which('python3.10')]
    if not explicit:
        for name in ['anaconda3/envs/tradingbot_env/bin/python','miniconda3/envs/tradingbot_env/bin/python',
                     'tradingbot_env/bin/python','trading-bot/venv/bin/python','trading-bot/.venv/bin/python',
                     'trading_bot/venv/bin/python','trading_bot/.venv/bin/python','venv/bin/python']:
            choices.append(str(home/name))
        for pattern in ['anaconda3/envs/*/bin/python','miniconda3/envs/*/bin/python',
                        '.local/share/tradingbot-shadow-python/cpython-*/bin/python3.10']:
            choices.extend(str(p) for p in sorted(home.glob(pattern)))
        choices.extend(shutil.which('python3.'+str(v)) for v in [11,12,13])
        choices.append(sys.executable)
    probe='import json,sys,importlib.util; print(json.dumps({"version":list(sys.version_info[:3]),"venv":all(importlib.util.find_spec(m) is not None for m in ["venv","ensurepip"])}))'
    diagnostics=[];selected=None;seen=set()
    for candidate in choices:
        if not candidate or candidate in seen:continue
        seen.add(candidate)
        if not Path(candidate).is_file():continue
        try:
            result=subprocess.run([candidate,'-c',probe],capture_output=True,text=True,timeout=15,check=True)
            item=json.loads(result.stdout);item['path']=candidate
            item['supported']=(3,10)<=tuple(item['version'][:2])<(3,14) and item['venv']
            diagnostics.append(item)
            if item['supported'] and selected is None:selected=candidate
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            diagnostics.append({'path':candidate,'supported':False,'error':type(exc).__name__})
    return {'home':str(home),'python':selected,'interpreters':diagnostics,
            'free_disk_bytes':shutil.disk_usage(home).free,'existing_shadow_workers':workers}


def install_shadow_python(home):
    """Install pinned uv from its hash-checked PyPI wheel, then private Python 3.10."""
    import hashlib,io,json,os,platform,subprocess,sys,urllib.request,urllib.parse,zipfile
    from pathlib import Path
    root=Path(home)/'.local/share/tradingbot-shadow-bootstrap/uv-0.9.18'
    root.mkdir(parents=True,exist_ok=True)
    machine=platform.machine();arch={'x86_64':'x86_64','aarch64':'aarch64'}.get(machine)
    if platform.system()!='Linux' or arch is None:raise RuntimeError('Managed bootstrap supports Linux x86_64/aarch64 only')
    with urllib.request.urlopen('https://pypi.org/pypi/uv/0.9.18/json',timeout=30) as response:metadata=json.load(response)
    matches=[f for f in metadata['urls'] if f['filename'].endswith('.whl') and ('manylinux_2_17_'+arch) in f['filename']]
    if len(matches)!=1:raise RuntimeError('Expected exactly one pinned uv Linux wheel')
    item=matches[0];url=urllib.parse.urlparse(item['url'])
    if url.scheme!='https' or url.hostname!='files.pythonhosted.org':raise RuntimeError('Unexpected uv package download host')
    with urllib.request.urlopen(item['url'],timeout=60) as response:body=response.read()
    if hashlib.sha256(body).hexdigest()!=item['digests']['sha256']:raise RuntimeError('uv wheel checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        binaries=[n for n in archive.namelist() if n.endswith('/scripts/uv') or n=='uv/uv']
        if len(binaries)!=1:raise RuntimeError('Unexpected uv wheel layout')
        binary=archive.read(binaries[0])
    executable=root/'uv';checksum=hashlib.sha256(binary).hexdigest()
    if executable.exists():
        if hashlib.sha256(executable.read_bytes()).hexdigest()!=checksum:raise RuntimeError('Existing shadow uv checksum mismatch')
    else:
        with executable.open('xb') as out:out.write(binary)
        executable.chmod(0o700)
    env=os.environ.copy()
    env['UV_PYTHON_INSTALL_DIR']=str(Path(home)/'.local/share/tradingbot-shadow-python')
    env['UV_PYTHON_BIN_DIR']=str(root/'python-bin')
    env['UV_CACHE_DIR']=str(root/'cache')
    subprocess.run([str(executable),'python','install','3.10'],env=env,stdout=sys.stderr,check=True)
    result=subprocess.run([str(executable),'python','find','--managed-python','3.10'],env=env,capture_output=True,text=True,check=True)
    python=result.stdout.strip()
    managed=str(Path(env['UV_PYTHON_INSTALL_DIR']).resolve())
    if os.path.commonpath([str(Path(python).resolve()),managed])!=managed:raise RuntimeError('Managed interpreter escaped private install directory')
    receipt={'uv_version':'0.9.18','wheel_sha256':item['digests']['sha256'],'binary_sha256':checksum,'python':python}
    (root/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
