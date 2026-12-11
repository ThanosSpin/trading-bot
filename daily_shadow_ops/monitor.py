#!/usr/bin/env python3
"""Standard-library health/review reports; never writes the forecast journal."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

UTC=dt.timezone.utc

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def timestamp(value):
    result=dt.datetime.fromisoformat(value.replace('Z','+00:00'))
    if result.tzinfo is None:raise ValueError('Timezone-aware event timestamp required')
    return result.astimezone(UTC)

def atomic_json(path,value,exclusive=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    handle=tempfile.NamedTemporaryFile(dir=path.parent,delete=False)
    temp=Path(handle.name)
    try:
        handle.write(canonical(value)+b'\n');handle.flush();os.fsync(handle.fileno());handle.close()
        if exclusive:
            try:os.link(temp,path);path.chmod(0o444);return True
            except FileExistsError:return False
        os.replace(temp,path);return True
    finally:
        handle.close();temp.unlink(missing_ok=True)


def read_journal(store):
    uri=(Path(store)/'events.sqlite3').resolve().as_uri()+'?mode=ro'
    with sqlite3.connect(uri,uri=True,timeout=30) as db:
        rows=db.execute('SELECT seq,kind,event_key,created_at,payload,previous_hash,event_hash FROM events ORDER BY seq').fetchall()
    events=[];previous='0'*64
    for seq,kind,key,created,payload,prev,checksum in rows:
        event={'seq':seq,'kind':kind,'event_key':key,'created_at':created,'payload':json.loads(payload),'previous_hash':prev}
        if seq!=len(events)+1 or prev!=previous or hashlib.sha256(canonical(event)).hexdigest()!=checksum:raise ValueError('Journal hash-chain integrity failed')
        events.append({**event,'event_hash':checksum});previous=checksum
    if not events or events[0]['kind']!='registry':raise ValueError('Missing initial registry')
    return events


def portfolios(events,dates):
    registry=events[0]['payload'];output={}
    for item in registry['candidates']:
        name=item['candidate'];initial=registry['initial_virtual_equity'];curve=[initial];stress=initial;entries=0
        for event in events:
            if event['kind']!='settlement_batch' or event['payload']['trade_date'] not in dates:continue
            row=next(x for x in event['payload']['portfolios'] if x['candidate']==name)
            curve.append(row['primary']['equity_after']);stress=row['stress']['equity_after'];entries+=len(row['primary']['fills'])
        peak=initial;drawdown=0.
        for value in curve:peak=max(peak,value);drawdown=min(drawdown,value/peak-1)
        output[name]={'virtual_equity':curve[-1],'net_return':curve[-1]/initial-1,'close_drawdown':drawdown,
                      'stress_virtual_equity':stress,'position_entries':entries}
    return output


def review_report(config,events,days,now,label):
    forecasts={e['payload']['trade_date'] for e in events if e['kind']=='forecast_batch'}
    settled={e['payload']['trade_date'] for e in events if e['kind']=='settlement_batch'}
    return {'schema':'daily_shadow_review_v1','checkpoint':label,'generated_at':now.isoformat(),
            'journal_head':events[-1]['event_hash'],'scheduled_sessions':len(days),'first_trade_date':min(days),
            'last_trade_date':max(days),'forecast_sessions':len(set(days)&forecasts),'settled_sessions':len(set(days)&settled),
            'missing_forecast_dates':sorted(set(days)-forecasts),'unsettled_dates':sorted((set(days)&forecasts)-settled),
            'portfolios':portfolios(events,set(days)),'automatic_promotion':False,
            'review_required':True,'conclusion':'Manual review checkpoint only; sparse trades or missing sessions require more evidence.'}


def evaluate(config,events,status,supervisor,now):
    now=now.astimezone(UTC);registry=events[0]['payload'];findings=[]
    if registry.get('automatic_promotion') is not False:raise ValueError('Unexpected promotion policy')
    if events[0]['event_hash']!=config['registry_hash']:raise ValueError('Unexpected experiment registry')
    for item in registry['candidates']:
        path=Path(config['artifact_dir'])/Path(item['path']).name
        if sha(path)!=item['sha256']:raise ValueError('Frozen checkpoint hash mismatch')
    def issue(code,**details):findings.append({'code':code,**details})
    if not supervisor:issue('supervisor_status_missing')
    else:
        age=(now-timestamp(supervisor['heartbeat'])).total_seconds()
        if age<0 or age>90:issue('supervisor_heartbeat_stale',last_heartbeat=supervisor['heartbeat'])
    initialising=bool(supervisor and supervisor.get('worker_heartbeat') is None
                      and 0<=(now-timestamp(supervisor['started_at'])).total_seconds()<config['hang_timeout_seconds'])
    if not status and not initialising:issue('worker_status_missing')
    elif status and not initialising:
        age=(now-timestamp(status['heartbeat'])).total_seconds()
        if age<0 or age>config['hang_timeout_seconds']:issue('worker_heartbeat_stale',last_heartbeat=status['heartbeat'])
        if supervisor and status['pid']!=supervisor['worker_pid']:issue('worker_pid_mismatch')
        if status.get('last_error'):issue('worker_error',message=status['last_error'])
    forecasts={e['payload']['trade_date']:e for e in events if e['kind']=='forecast_batch'}
    settled={e['payload']['trade_date']:e for e in events if e['kind']=='settlement_batch'}
    for day,event in settled.items():
        if day not in forecasts or event['payload']['forecast_event_hash']!=forecasts[day]['event_hash']:raise ValueError('Settlement/forecast linkage mismatch')
    for event in forecasts.values():
        plan=event['payload'];created=timestamp(event['created_at'])
        if not timestamp(plan['feature_available'])<=created<timestamp(plan['forecast_deadline']):raise ValueError('Non-prospective forecast detected')
    schedule=config['sessions'];mature=[x['trade_date'] for x in schedule if now>=timestamp(x['settlement_available'])]
    missing=[x['trade_date'] for x in schedule if now>=timestamp(x['forecast_deadline']) and x['trade_date'] not in forecasts]
    overdue=[x['trade_date'] for x in schedule if now>=timestamp(x['settlement_available'])+dt.timedelta(minutes=30) and x['trade_date'] in forecasts and x['trade_date'] not in settled]
    if missing:issue('missed_forecasts',dates=missing)
    if overdue:issue('overdue_settlements',dates=overdue)
    if now.date()>timestamp(schedule[-1]['settlement_available']).date():issue('monitor_calendar_exhausted')
    threshold=config['review_sessions'];first=[x['trade_date'] for x in schedule[:threshold]]
    review_available=timestamp(schedule[threshold-1]['settlement_available'])
    due=now>=review_available
    ready=due and (set(first)<=set(settled) or now>=review_available+dt.timedelta(minutes=30))
    snapshots=[]
    if ready:snapshots.append(review_report(config,events,first,now,'first_60_scheduled_sessions'))
    valid=sorted(set(mature)&set(settled))
    if len(valid)>=threshold:snapshots.append(review_report(config,events,valid[:threshold],now,'first_60_settled_sessions'))
    starting=initialising or bool(status and status.get('state')=='checking')
    return {'schema':'daily_shadow_ops_health_v1','checked_at':now.isoformat(),'healthy':not findings and not starting,
            'state':'attention_required' if findings else 'checking' if starting else 'healthy',
            'journal_integrity':'verified','journal_events':len(events),'journal_head':events[-1]['event_hash'],
            'forecast_sessions':len(forecasts),'settled_sessions':len(settled),'elapsed_settlement_windows':len(mature),
            'findings':findings,'review_due':due,'review_trade_date':schedule[threshold-1]['trade_date'],
            'review_report_ready':ready,
            'review_available':schedule[threshold-1]['settlement_available'],'review_sessions':threshold,
            'review_evidence_complete':len(set(first)&set(settled))==threshold,'automatic_promotion':False},snapshots


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True,type=Path);args=parser.parse_args()
    config=json.loads(args.config.read_text());store=Path(config['store']);folder=store/'reports/ops';folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'monitor.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    now=dt.datetime.now(UTC)
    try:
        events=read_journal(store)
        read=lambda name:json.loads((store/name).read_text()) if (store/name).exists() else None
        result,reviews=evaluate(config,events,read('worker_status.json'),read('supervisor_status.json'),now)
        for report in reviews:
            path=folder/(report['checkpoint']+'.json')
            if path.exists():continue
            # Full snapshot verification happens at review, not every five minutes.
            for event in events:
                for item in event['payload'].get('input_snapshots',{}).values():
                    if sha(store/'snapshots'/f"{item['sha256']}.parquet")!=item['sha256']:raise ValueError('Input snapshot hash mismatch at review')
            if atomic_json(path,report,exclusive=True):
                with (folder/'review_notifications.jsonl').open('a') as out:out.write(json.dumps({'at':now.isoformat(),'event':'review_checkpoint_created','path':str(path)})+'\n')
    except Exception as exc:
        result={'schema':'daily_shadow_ops_health_v1','checked_at':now.isoformat(),'healthy':False,'state':'attention_required',
                'findings':[{'code':'monitor_integrity_or_runtime_error','message':f'{type(exc).__name__}: {exc}'}],'automatic_promotion':False}
    previous=json.loads((folder/'health.json').read_text()) if (folder/'health.json').exists() else {}
    signature=hashlib.sha256(canonical(result['findings'])).hexdigest()
    if signature!=previous.get('finding_signature'):
        with (folder/'health_alerts.jsonl').open('a') as out:out.write(json.dumps({'at':now.isoformat(),'state':result['state'],'findings':result['findings']})+'\n')
    result['finding_signature']=signature;atomic_json(folder/'health.json',result)
    print(json.dumps(result),flush=True)
    if result['findings']:raise SystemExit(2)

if __name__=='__main__':main()
