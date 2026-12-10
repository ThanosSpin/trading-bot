#!/usr/bin/env python3
"""Run isolated daily virtual portfolios with append-only prospective forecasts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from predictive_model.daily_shadow import (ShadowAdapter,OfflineSource,AlpacaDailySource,
    DEFAULT_MANIFEST,PROJECT_ROOT,upcoming_plan,trading_plan,forecast_window,utc_now,check_frame,build_forecasts)
from predictive_model.time_features import nyse

DEFAULT_STORE=PROJECT_ROOT/'logs/daily_shadow'


def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def summary(adapter):
    events=adapter.journal.events();registry=adapter.registry();portfolios={}
    settlements=[e for e in events if e['kind']=='settlement_batch']
    for item in registry['candidates']:
        name=item['candidate'];initial=registry['initial_virtual_equity'];curve=[initial];stress=[initial];trades=0
        for event in settlements:
            row=next(x for x in event['payload']['portfolios'] if x['candidate']==name)
            curve.append(row['primary']['equity_after']);stress.append(row['stress']['equity_after']);trades+=len(row['primary']['fills'])
        values=np.asarray(curve)
        portfolios[name]={'virtual_equity':curve[-1],'cumulative_net_return':curve[-1]/initial-1,
            'daily_close_drawdown':float((values/np.maximum.accumulate(values)-1).min()),
            'stress_virtual_equity':stress[-1],'filled_position_entries':trades}
    plan=upcoming_plan(adapter.clock())
    return {'mode':'virtual_shadow_no_broker_orders','journal_integrity':'verified','journal_events':len(events),
        'forecast_batches':sum(e['kind']=='forecast_batch' for e in events),
        'settled_batches':len(settlements),'missed_forecasts':sum(e['kind']=='missed_window' for e in events),
        'portfolios':portfolios,'next_opportunity':plan,'automatic_promotion':False}


def missed_windows(adapter):
    events=adapter.journal.events();registry=adapter.registry();now=adapter.clock()
    today=now.tz_convert('America/New_York').date();start=pd.Timestamp(registry['tracking_start_trade_date']).date()
    if start>today:return
    schedule=nyse.schedule(start_date=start,end_date=today)
    for day,row in schedule.iterrows():
        date=str(day.date())
        if now<pd.Timestamp(row.market_open)-pd.Timedelta(minutes=5):continue
        if any(e['kind']=='forecast_batch' and e['payload']['trade_date']==date for e in events):continue
        adapter.journal.append('missed_window',f'missed:{date}',{'trade_date':date,
            'reason':'No committed prospective forecast before deadline; no backfill permitted'})


def tick(adapter,source):
    missed_windows(adapter);actions=[]
    events=adapter.journal.events()
    settled={e['payload']['trade_date'] for e in events if e['kind']=='settlement_batch'}
    for event in [e for e in events if e['kind']=='forecast_batch']:
        date=event['payload']['trade_date']
        eligible=(pd.Timestamp(date).tz_localize('America/New_York')+pd.DateOffset(days=1)+pd.Timedelta(minutes=20)).tz_convert('UTC')
        if date not in settled and adapter.clock()>=eligible:
            _,created=adapter.settle(date,source)
            if created:actions.append(f'settled {date}')
    plan=upcoming_plan(adapter.clock());registry=adapter.registry()
    start=max(x['prospective_start'] for x in registry['candidates'])
    try:forecast_window(plan,adapter.clock(),start)
    except ValueError:return {'actions':actions,'waiting_for':plan}
    _,created=adapter.record(plan['asof'],source)
    if created:actions.append(f"recorded {plan['trade_date']}")
    return {'actions':actions,'waiting_for':plan}


def lock_worker(store):
    handle=(store/'worker.lock').open('a+')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:handle.close();raise ValueError('Shadow worker is already running')
    return handle


def worker_running(store):
    try:
        handle=(store/'worker.lock').open('a+')
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:handle.close();return True
        fcntl.flock(handle,fcntl.LOCK_UN);handle.close();return False
    except FileNotFoundError:return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['init','status','health','preview','record','settle','run','export','watch','start','stop'])
    parser.add_argument('--store',type=Path,default=DEFAULT_STORE)
    parser.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument('--artifact-dir',type=Path,help='Relocated checkpoints; registry hashes remain mandatory')
    parser.add_argument('--check-data',action='store_true',help='health: check historical SIP access without orders')
    parser.add_argument('--data-dir',type=Path,help='Explicit offline snapshots; otherwise use read-only historical SIP')
    parser.add_argument('--asof',help='Feature session date (record/preview)')
    parser.add_argument('--trade-date',help='Completed prospective trade date (settle)')
    parser.add_argument('--initial-equity',type=float,default=100000.)
    parser.add_argument('--poll-seconds',type=int,default=60)
    args=parser.parse_args();store=args.store.resolve();store.mkdir(parents=True,exist_ok=True)
    adapter=ShadowAdapter(store,artifact_dir=args.artifact_dir);source=OfflineSource(args.data_dir) if args.data_dir else AlpacaDailySource()
    if args.command=='init':
        event,created=adapter.initialize(args.manifest,args.initial_equity)
        print(json.dumps({'initialized':created,'registry_hash':event['event_hash'],'status':summary(adapter)},indent=2));return
    adapter.registry()
    if args.command=='status':
        value=summary(adapter);value['worker_running']=worker_running(store)
        status=store/'worker_status.json'
        if status.exists():
            value['worker_status']=json.loads(status.read_text())
            age=(utc_now()-pd.Timestamp(value['worker_status']['heartbeat'])).total_seconds()
            value['worker_heartbeat_age_seconds']=age
            value['worker_healthy']=bool(value['worker_running'] and 0<=age<=180
                and 'result' in value['worker_status'] and not value['worker_status'].get('last_error'))
        print(json.dumps(value,indent=2));return
    if args.command=='health':
        adapter.artifacts();checked=0
        import hashlib
        for event in adapter.journal.events():
            for snapshot in event['payload'].get('input_snapshots',{}).values():
                path=store/'snapshots'/f"{snapshot['sha256']}.parquet"
                if hashlib.sha256(path.read_bytes()).hexdigest()!=snapshot['sha256']:raise ValueError('Snapshot integrity check failed')
                checked+=1
        value={'journal_integrity':'verified','candidate_hashes':'verified','feature_fingerprint':'verified','input_snapshots_checked':checked,'orders_submitted':False}
        if args.check_data:
            now=utc_now();schedule=nyse.schedule(start_date=now.date()-pd.Timedelta(days=15),end_date=now.date())
            days=[str(d.date()) for d in schedule.index if pd.Timestamp(trading_plan(str(d.date()))['feature_available'])<=now]
            asof=days[-1];frame=check_frame(source.history('SPY',asof),asof)
            value['data_check']={'symbol':'SPY','asof':asof,'rows':len(frame),'origin':source.origin}
        print(json.dumps(value,indent=2));return
    if args.command=='preview':
        if not args.asof:parser.error('preview requires --asof')
        plan=trading_plan(args.asof);raw={s:check_frame(source.history(s,args.asof),args.asof) for s in adapter.registry()['tradable_symbols']}
        print(json.dumps({'mode':'unlogged_historical_preview_not_forward_evidence','plan':plan,
            'candidate_forecasts':build_forecasts(adapter.artifacts(),raw,plan),'orders_submitted':False},indent=2));return
    if args.command=='record':
        asof=args.asof or upcoming_plan(adapter.clock())['asof']
        event,created=adapter.record(asof,source)
        print(json.dumps({'created':created,'event_hash':event['event_hash'],'payload':event['payload']},indent=2));return
    if args.command=='settle':
        if not args.trade_date:parser.error('settle requires --trade-date')
        event,created=adapter.settle(args.trade_date,source)
        print(json.dumps({'created':created,'event_hash':event['event_hash'],'payload':event['payload']},indent=2));return
    if args.command=='run':print(json.dumps(tick(adapter,source),indent=2));return
    if args.command=='export':
        value=summary(adapter);folder=store/'reports';folder.mkdir(exist_ok=True)
        atomic_json(folder/'summary.json',value)
        with (folder/'events.jsonl').open('w') as out:
            for event in adapter.journal.events():out.write(json.dumps(event,sort_keys=True)+'\n')
        print(json.dumps({'report':str(folder/'summary.json'),'status':value},indent=2));return
    if args.command=='start':
        if worker_running(store):print('Shadow worker already running');return
        command=[sys.executable,str(PROJECT_ROOT/'daily_shadow_adapter.py'),'watch','--store',str(store),'--poll-seconds',str(args.poll_seconds)]
        if args.artifact_dir:command+=['--artifact-dir',str(args.artifact_dir.resolve())]
        if args.data_dir:command+=['--data-dir',str(args.data_dir.resolve())]
        with (store/'worker.log').open('ab') as log:
            process=subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=log,stderr=log,start_new_session=True)
        atomic_json(store/'worker_launch.json',{'pid':process.pid,'started_at':utc_now().isoformat()})
        print(json.dumps({'started_pid':process.pid,'mode':'read_only_market_data_and_virtual_simulation'},indent=2));return
    if args.command=='stop':
        if not worker_running(store):print('No running shadow worker');return
        status=json.loads((store/'worker_status.json').read_text());launch=json.loads((store/'worker_launch.json').read_text())
        if status['pid']!=launch['pid']:raise ValueError('Worker identity mismatch; refusing to signal an unrelated process')
        os.kill(status['pid'],signal.SIGTERM);print('Shadow worker stop requested');return
    handle=lock_worker(store)
    while True:
        value={'pid':os.getpid(),'heartbeat':utc_now().isoformat(),'mode':'virtual_shadow_no_broker_orders'}
        atomic_json(store/'worker_status.json',dict(value,state='checking'))
        try:
            adapter.artifacts()
            value['result']=tick(adapter,source);value['last_error']=None
        except Exception as exc:value['last_error']=f'{type(exc).__name__}: {exc}'
        atomic_json(store/'worker_status.json',value)
        print(json.dumps(value),flush=True)
        time.sleep(max(5,min(60,args.poll_seconds)))


if __name__=='__main__':main()
