#!/usr/bin/env python3
"""Read existing production logs to explain a missing pyramid volume signal.

No model inference, broker calls, trades, configuration changes or VM writes.
"""
import argparse
import datetime as dt
import inspect
import json
from pathlib import Path
import re
from deploy_daily_shadow_vm import Remote


def collect_snapshot(root,symbol,environment,limit=12):
    import csv,datetime as dt,hashlib,io,json,re,subprocess
    from collections import deque
    from pathlib import Path
    root=Path(root);now=dt.datetime.now(dt.timezone.utc)
    max_bytes=2*1024*1024
    def tail(path):
        with path.open('rb') as file:
            file.seek(0,2);size=file.tell();start=max(0,size-max_bytes);file.seek(start)
            if start:file.readline()
            return file.read().decode('utf-8',errors='replace')
    def command(argv):
        try:
            p=subprocess.run(argv,capture_output=True,text=True,timeout=20)
            return p.stdout if p.returncode==0 else ''
        except (OSError,subprocess.SubprocessError):return ''
    def normalized(row):return {re.sub('[^a-z0-9]','',key.lower()):value for key,value in row.items() if isinstance(key,str)}
    wanted={'timestamp','symbol','price','dailyprob','intradayprob','finalprob','intradayweight','intradaymodelused',
            'intradaydiagnosticmodelused','intradayprobabilitystatus','intradaydatasource','intradaylatestbartime',
            'intradaybarageminutes','intradaybarfresh','marketsession','allowintraday','intradaymomentumsource',
            'intradaymomentumconfirmed','volumetimeratio','volumetimeratiosource','sessionvolumepace','sessionreturn',
            'action','qty','explain'}
    def read_csv(path):
        try:
            with path.open('rb') as file:
                header=file.readline();start=max(len(header),path.stat().st_size-max_bytes);file.seek(start)
                if start>len(header):file.readline()
                text=header.decode('utf-8-sig',errors='replace')+file.read().decode('utf-8',errors='replace')
            reader=csv.DictReader(io.StringIO(text));columns=reader.fieldnames or [];rows=deque(maxlen=limit)
            for row in reader:
                row=normalized(row)
                if str(row.get('symbol') or symbol).upper()==symbol:rows.append({k:v for k,v in row.items() if k in wanted})
            return {'path':str(path),'modified_at':dt.datetime.fromtimestamp(path.stat().st_mtime,dt.timezone.utc).isoformat(),
                    'available_columns':columns,'rows':list(rows)}
        except (OSError,csv.Error) as exc:return {'path':str(path),'error':str(exc)}
    folder=root/'logs'/environment
    csv_files=[folder/f'signals_{symbol}.csv',folder/'guard_decisions.csv']
    if environment=='live':csv_files.extend([root/'logs'/f'signals_{symbol}.csv',root/'logs/guard_decisions.csv'])
    csv_reports=[read_csv(path) for path in csv_files if path.is_file()]
    logfiles=set(folder.glob('*.log'))
    if environment=='live':logfiles.update((root/'logs').glob('*.log'))
    for line in command(['crontab','-l']).splitlines():
        if line.lstrip().startswith('#'):continue
        env=re.search(r'BOT_ENV=[\"\']?([a-z0-9]+)',line)
        if env and env.group(1)!=environment:continue
        for name in re.findall(r'(?:>>|>)\s*([^\s;&]+)',line):
            name=name.strip('\"\'')
            if name.endswith('.log'):
                path=Path(name).expanduser()
                if not path.is_absolute():path=root/path
                if path.is_file():logfiles.add(path)
    markers=['INTRADAY MODEL DATA','METRICS FALLBACK','REGIME','prob_up','probability_status','pyramid','STALE','MODEL AGE','[RELATIVE]']
    def relevant(text):
        lines=text.splitlines();selected=[]
        for index,line in enumerate(lines):
            if symbol not in line or not any(marker.lower() in line.lower() for marker in markers):continue
            selected.append(line)
            for adjacent in lines[index+1:index+4]:
                if adjacent.strip().startswith(('[PYRAMID DATA]','[MOMENTUM POINTS]')):selected.append(adjacent)
        return selected[-80:]
    texts=[]
    def log_allowed(path):
        name=path.name.lower()
        return not (environment=='live' and ('live2' in name or 'paper' in name or 'shadow' in name or 'retrain' in name))
    candidates=sorted((p for p in logfiles if p.is_file() and log_allowed(p)),key=lambda p:p.stat().st_mtime,reverse=True)
    for path in candidates[:8]:
        try:
            lines=relevant(tail(path))
            texts.append({'path':str(path),'modified_at':dt.datetime.fromtimestamp(path.stat().st_mtime,dt.timezone.utc).isoformat(),'matching_lines':lines})
        except OSError as exc:texts.append({'path':str(path),'error':str(exc)})
    units=[]
    for line in command(['systemctl','list-units','--type=service','--all','--no-legend','--no-pager']).splitlines():
        fields=line.split()
        if not fields:continue
        name=fields[0];lower=name.lower()
        if not re.fullmatch(r'[A-Za-z0-9_.@-]+\.service',name) or 'trading' not in lower or 'shadow' in lower:continue
        if environment=='live' and ('live2' in lower or 'paper' in lower):continue
        units.append({'unit':name,'matching_lines':relevant(command(['journalctl','-u',name,'-n','800','--no-pager','--output=short-iso']))})
    source={}
    for name in ['main.py','strategy.py','predictive_model/model_xgb.py','predictive_model/time_features.py']:
        path=root/name
        if path.is_file():
            body=path.read_bytes();committed=command(['git','-C',str(root),'show','HEAD:'+name])
            source[name]={'sha256':hashlib.sha256(body).hexdigest(),'matches_committed_text':body.decode(errors='replace')==committed}
    return {'schema':'pyramid_volume_diagnostic_v1','captured_at':now.isoformat(),'root':str(root),'symbol':symbol,
            'environment':environment,'branch':command(['git','-C',str(root),'branch','--show-current']).strip(),
            'revision':command(['git','-C',str(root),'rev-parse','HEAD']).strip(),'csv_reports':csv_reports,
            'text_logs':texts,'service_logs':units,'source_identity':source,'read_only':True,'orders_submitted':False,
            'note':'Existing logs only. Missing columns are not proof that the underlying metric was missing; timestamps must match the reported decision.'}


def assess(snapshot):
    reports=[r for r in snapshot['csv_reports'] if '/signals_' in r['path'] and r.get('rows')]
    if not reports:return {'status':'insufficient_evidence','reason':'No existing symbol signal rows found; inspect text/service log matches.'}
    preferred=next((r for r in reports if '/logs/'+snapshot['environment']+'/' in r['path']),reports[0]);row=preferred['rows'][-1]
    result={'signal_file':preferred['path'],'signal_timestamp':row.get('timestamp'),'model_status':row.get('intradayprobabilitystatus'),
            'bar_source':row.get('intradaydatasource'),'bar_fresh':row.get('intradaybarfresh'),'volume_time_ratio':row.get('volumetimeratio')}
    if 'volumetimeratio' not in row:return {**result,'status':'insufficient_evidence','reason':'This log schema did not record volume_time_ratio.'}
    if row.get('volumetimeratio') not in ['',None,'None','nan','NaN']:
        return {**result,'status':'volume_value_recorded','reason':'Latest logged row contains a volume ratio; match its timestamp to the HOLD before drawing a conclusion.'}
    status=row.get('intradayprobabilitystatus')
    explanations={'stale_intraday_model_excluded':'No usable intraday model remained; normal feature export is skipped unless the metrics fallback succeeds.',
                  'no_validated_or_fresh_diagnostic_model':'No eligible intraday model/fallback produced a usable context.',
                  'insufficient_or_stale_bars':'The signal path did not have sufficient accepted intraday bars.',
                  'feature_build_failed':'Intraday feature construction failed.',
                  'diagnostic_feature_build_failed':'Diagnostic intraday feature construction failed.',
                  'inference_error':'An intraday inference exception occurred; inspect its log context.'}
    return {**result,'status':'missing_volume_logged','reason':explanations.get(status,'The volume field is blank, but the upstream cause is not established by this row.'),
            'causality':'Path interpretation from the logged status; verify log time and VM source identity before changing code.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--symbol',default='NVDA');p.add_argument('--env',choices=['live','live2','paper'],default='live')
    p.add_argument('--vm-root',default='/home/thanosspinoulas/trading-bot');p.add_argument('--local-root',type=Path,help='Read a local copied log folder instead of the VM')
    p.add_argument('--control-socket',type=Path,default=Path('/tmp/daily-shadow-vm-session/control'));p.add_argument('--rows',type=int,default=12)
    args=p.parse_args();symbol=args.symbol.upper()
    if not re.fullmatch(r'[A-Z0-9._-]{1,15}',symbol) or not 1<=args.rows<=100:p.error('Invalid symbol or row count')
    if args.local_root:snapshot=collect_snapshot(str(args.local_root),symbol,args.env,args.rows)
    else:
        remote=Remote(args.control_socket,'thanosspinoulas@compute.2280752642261862300')
        program=inspect.getsource(collect_snapshot)+'\nimport json\nprint(json.dumps(collect_snapshot('+repr(args.vm_root)+','+repr(symbol)+','+repr(args.env)+','+str(args.rows)+')))\n'
        snapshot=remote.python(program)
    snapshot['assessment']=assess(snapshot)
    folder=Path(__file__).resolve().parent/'logs';folder.mkdir(exist_ok=True)
    path=folder/('pyramid-diagnostics-'+args.env+'-'+symbol+'-'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    path.write_text(json.dumps(snapshot,indent=2)+'\n')
    print(json.dumps({'report':str(path),'assessment':snapshot['assessment'],'signal_sources':len(snapshot['csv_reports']),
                      'matched_text_logs':sum(bool(x.get('matching_lines')) for x in snapshot['text_logs']),'read_only':True,'orders_submitted':False},indent=2))

if __name__=='__main__':main()
