#!/usr/bin/env python3
"""Supervise only the configured shadow child; systemd handles process restart."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
if __package__:from .monitor import atomic_json
else:from monitor import atomic_json


def progress(status,pid,previous,last_progress,now):
    value=status.get('heartbeat') if status and status.get('pid')==pid else None
    if value and value!=previous:return value,now
    return previous,last_progress


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path);args=parser.parse_args()
    config=json.loads(args.config.read_text());store=Path(config['store']);lock=(store/'supervisor.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    command=[config['python'],str(Path(config['checkout'])/'daily_shadow_adapter.py'),'watch',
             '--store',str(store),'--artifact-dir',config['artifact_dir'],'--poll-seconds','60']
    child=subprocess.Popen(command,cwd=config['checkout'],start_new_session=True)
    stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    start=time.monotonic();last=start;seen=None;reason='child_exit';started_at=dt.datetime.now(dt.timezone.utc).isoformat()
    atomic_json(store/'worker_launch.json',{'pid':child.pid,'started_at':dt.datetime.now(dt.timezone.utc).isoformat(),'manager':'systemd_supervisor'})
    try:
        while child.poll() is None and not stopping:
            try:status=json.loads((store/'worker_status.json').read_text())
            except (FileNotFoundError,ValueError):status={}
            seen,last=progress(status,child.pid,seen,last,time.monotonic())
            atomic_json(store/'supervisor_status.json',{'pid':os.getpid(),'worker_pid':child.pid,
                'heartbeat':dt.datetime.now(dt.timezone.utc).isoformat(),'worker_heartbeat':seen,'started_at':started_at,'manager':'systemd'})
            if time.monotonic()-last>config['hang_timeout_seconds']:
                reason='worker_heartbeat_stuck';break
            time.sleep(10)
    finally:
        if child.poll() is None:
            try:os.killpg(child.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        print(json.dumps({'supervisor_exit':reason,'worker_returncode':child.returncode,'operator_stop':stopping}),flush=True)
    if not stopping:raise SystemExit(child.returncode or 1)

if __name__=='__main__':main()
