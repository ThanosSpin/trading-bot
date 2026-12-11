#!/usr/bin/env python3
"""Open a temporary SSH master using normal gcloud credentials and a pinned host.

Run from a normal laptop Terminal. No private keys or credentials are copied.
The host fingerprint was verified by the owner through the VM browser console.
"""
import argparse
import base64
import hashlib
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys

HOST_ALIAS='compute.2280752642261862300'
HOST='thanosspinoulas@'+HOST_ALIAS
FINGERPRINT='SHA256:Id4DgNjJHu6sTv0aN9E64HytqoFfqf1kqHc/Y/orp0Y'
SESSION=Path('/tmp/daily-shadow-vm-session')


def pinned_host(host,kind,key):
    if key=='NONE':return ''
    try:fp='SHA256:'+base64.b64encode(hashlib.sha256(base64.b64decode(key,validate=True)).digest()).decode().rstrip('=')
    except (ValueError,TypeError):raise ValueError('Invalid public host key')
    if host!=HOST_ALIAS or kind!='ssh-ed25519' or fp!=FINGERPRINT:raise ValueError('VM host fingerprint differs from the verified key')
    return host+' '+kind+' '+key


def ssh_arguments(environment):
    command=['gcloud','compute','ssh','tradingbot-vm','--project','trim-epigram-160713',
             '--zone','us-central1-a','--tunnel-through-iap','--quiet','--dry-run','--command','true']
    result=subprocess.run(command,env=environment,text=True,capture_output=True)
    if result.returncode:
        print(result.stderr.strip() or 'gcloud failed without an error message',file=sys.stderr)
        raise SystemExit(result.returncode)
    argv=shlex.split(result.stdout.strip())
    if not argv or Path(argv[0]).name!='ssh' or argv[-2:]!=['--','true']:raise ValueError('Unexpected gcloud SSH command layout')
    clean=[argv[0]];i=1
    while i<len(argv):
        if argv[i]=='-o' and i+1<len(argv) and argv[i+1].split('=')[0] in ['UserKnownHostsFile','StrictHostKeyChecking','CheckHostIP','KnownHostsCommand','HostKeyAlgorithms']:
            i+=2;continue
        clean.append(argv[i]);i+=1
    checker=shlex.join([sys.executable,str(Path(__file__).resolve()),'--check-host-key','%H','%t','%K'])
    clean[1:1]=['-o','UserKnownHostsFile='+str(SESSION/'known_hosts'),'-o','StrictHostKeyChecking=yes',
                '-o','HostKeyAlgorithms=ssh-ed25519','-o','KnownHostsCommand='+checker,
                '-o','CheckHostIP=no','-o','ConnectTimeout=20']
    return clean[:-2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--connect',action='store_true',help='Open/reuse the verified temporary connection (default)')
    parser.add_argument('--check-host-key',nargs=3,metavar=('HOST','TYPE','KEY'),help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.check_host_key:
        try:line=pinned_host(*args.check_host_key)
        except ValueError as exc:print(str(exc),file=sys.stderr);raise SystemExit(1)
        if line:print(line)
        return
    SESSION.mkdir(mode=0o700,exist_ok=True)
    if SESSION.is_symlink() or SESSION.stat().st_uid!=os.getuid():raise ValueError('Unsafe SSH session directory')
    SESSION.chmod(0o700);socket=SESSION/'control'
    if socket.exists():
        check=subprocess.run(['ssh','-S',str(socket),'-O','check',HOST],capture_output=True,text=True)
        if check.returncode==0:print('Active verified SSH session already available');return
        if 'Operation not permitted' in check.stderr:raise RuntimeError('Run this command in a normal laptop Terminal; this workspace cannot access SSH control sockets')
        if not stat.S_ISSOCK(socket.lstat().st_mode) or socket.stat().st_uid!=os.getuid():raise ValueError('Unexpected SSH control path')
        socket.unlink()
    # Use the caller's normal SDK profile. Do not select an ephemeral copy or
    # change the active account, project defaults, private key or known-host file.
    environment=os.environ.copy();environment['CLOUDSDK_CORE_DISABLE_FILE_LOGGING']='true'
    clean=ssh_arguments(environment)
    clean[1:1]=['-M','-S',str(socket),'-o','ControlPersist=60m','-o','ServerAliveInterval=20',
                '-o','ServerAliveCountMax=6','-f','-N']
    print('Opening fingerprint-verified VM connection; enter any key passphrase only in Terminal.',flush=True)
    os.execvpe(clean[0],clean,environment)

if __name__=='__main__':main()
