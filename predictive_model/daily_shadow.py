"""Isolated next-day shadow forecasts and deterministic simulated fills.

No broker order methods are used. The application journal rejects updates and
is hash chained; it is not externally timestamped or tamper-proof against its owner.
"""
import hashlib
import io
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate_daily_broad_training import daily_frame
from prepare_daily_research_panel import TARGETS
from predictive_model.time_features import nyse

ZERO_HASH='0'*64
PROJECT_ROOT=Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST=PROJECT_ROOT/'research/daily_broad_training_20261210/frozen_candidates/manifest.json'


def utc_now(): return pd.Timestamp.now(tz='UTC')


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(value): return hashlib.sha256(canonical(value)).hexdigest()


class Journal:
    def __init__(self,path,clock=utc_now):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.clock=clock
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS events (
                  seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, event_key TEXT NOT NULL UNIQUE,
                  created_at TEXT NOT NULL, payload TEXT NOT NULL, previous_hash TEXT NOT NULL,
                  event_hash TEXT NOT NULL UNIQUE);
                CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
                  BEGIN SELECT RAISE(ABORT,'append-only event journal'); END;
                CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
                  BEGIN SELECT RAISE(ABORT,'append-only event journal'); END;
            ''')
        self.events()

    def connect(self):
        return sqlite3.connect(self.path,timeout=30,isolation_level=None)

    @staticmethod
    def checked_rows(db):
        result=[];previous=ZERO_HASH
        for row in db.execute('SELECT seq,kind,event_key,created_at,payload,previous_hash,event_hash FROM events ORDER BY seq'):
            seq,kind,key,created,payload,prev,event_hash=row
            event={'seq':seq,'kind':kind,'event_key':key,'created_at':created,
                   'payload':json.loads(payload),'previous_hash':prev}
            if seq!=len(result)+1 or prev!=previous or digest(event)!=event_hash:
                raise ValueError('Shadow journal integrity check failed')
            result.append({**event,'event_hash':event_hash});previous=event_hash
        return result

    def events(self):
        with self.connect() as db:return self.checked_rows(db)

    def append(self,kind,key,payload,guard=None):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                events=self.checked_rows(db)
                existing=next((x for x in events if x['event_key']==key),None)
                if existing:db.execute('COMMIT');return existing,False
                now=self.clock()
                if events and now<pd.Timestamp(events[-1]['created_at']):raise ValueError('Machine clock moved backwards')
                if guard:guard(now,events)
                event={'seq':len(events)+1,'kind':kind,'event_key':key,'created_at':now.isoformat(),
                       'payload':payload,'previous_hash':events[-1]['event_hash'] if events else ZERO_HASH}
                event_hash=digest(event)
                db.execute('INSERT INTO events VALUES (?,?,?,?,?,?,?)',
                    (event['seq'],kind,key,event['created_at'],canonical(payload).decode(),event['previous_hash'],event_hash))
                db.execute('COMMIT');return {**event,'event_hash':event_hash},True
            except BaseException:
                db.execute('ROLLBACK');raise


def trading_plan(asof):
    day=pd.Timestamp(asof).date()
    schedule=nyse.schedule(start_date=day-pd.Timedelta(days=7),end_date=day+pd.Timedelta(days=15))
    dates=[d.date() for d in schedule.index]
    if day not in dates:raise ValueError('Feature date is not a market session')
    i=dates.index(day)+1
    entry=pd.Timestamp(schedule.iloc[i].market_open);exit=pd.Timestamp(schedule.iloc[i].market_close)
    available=(pd.Timestamp(day).tz_localize('America/New_York')+pd.DateOffset(days=1)+pd.Timedelta(minutes=20)).tz_convert('UTC')
    return {'asof':str(day),'trade_date':str(dates[i]),'feature_available':available.isoformat(),
            'entry_time':entry.isoformat(),'exit_time':exit.isoformat(),
            'forecast_deadline':(entry-pd.Timedelta(minutes=5)).isoformat()}


def forecast_window(plan,now,prospective_start):
    if plan['trade_date']<prospective_start:raise ValueError('Before frozen prospective start')
    if now<pd.Timestamp(plan['feature_available']):raise ValueError('Final daily input window is not available yet')
    if now>=pd.Timestamp(plan['forecast_deadline']):raise ValueError('Forecast deadline passed; backdating is refused')


def upcoming_plan(now):
    today=now.tz_convert('America/New_York').date()
    schedule=nyse.schedule(start_date=today-pd.Timedelta(days=10),end_date=today+pd.Timedelta(days=15))
    for i,(_,row) in enumerate(schedule.iterrows()):
        if pd.Timestamp(row.market_open)-pd.Timedelta(minutes=5)>now:
            if i==0:raise ValueError('Insufficient previous session coverage')
            return trading_plan(str(schedule.index[i-1].date()))
    raise ValueError('No upcoming market session')


def check_frame(frame,asof):
    frame=frame.copy()
    if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError('Daily source timestamps must be timezone aware')
    frame=frame.loc[frame.index.tz_convert('America/New_York').date<=pd.Timestamp(asof).date()]
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Empty, duplicate or unordered daily source')
    if str(frame.index[-1].tz_convert('America/New_York').date())!=asof:
        raise ValueError('Stale daily snapshot; requested feature date is absent')
    required=['Open','High','Low','Close','Volume']
    if not np.isfinite(frame[required].to_numpy(dtype=float)).all():raise ValueError('Missing/nonfinite daily OHLCV')
    if (frame[required[:4]]<=0).any().any() or frame.Volume.lt(0).any():raise ValueError('Invalid daily prices/volume')
    if (frame.High<frame[['Open','Close','Low']].max(axis=1)).any() or (frame.Low>frame[['Open','Close','High']].min(axis=1)).any():
        raise ValueError('Inconsistent OHLC prices')
    return frame


def input_blob(frame,store):
    data=io.BytesIO();frame.to_parquet(data,index=True);body=data.getvalue();sha=hashlib.sha256(body).hexdigest()
    folder=Path(store)/'snapshots';folder.mkdir(parents=True,exist_ok=True);path=folder/f'{sha}.parquet'
    try:
        with path.open('xb') as out:
            out.write(body);out.flush()
            import os
            os.fsync(out.fileno())
        path.chmod(0o444)
    except FileExistsError:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('Input snapshot hash mismatch')
    return {'sha256':sha,'path':str(path),'rows':len(frame),'last_bar':str(frame.index[-1])}


def build_forecasts(artifacts,raw,plan):
    schedule=nyse.schedule(start_date=min(f.index[0].date() for f in raw.values()),
                           end_date=pd.Timestamp(plan['trade_date']).date()+pd.Timedelta(days=20))
    outputs=[]
    for artifact in artifacts:
        rows=[]
        for symbol in TARGETS:
            f=daily_frame(raw[symbol],raw['SPY'],symbol,schedule,1,include_unlabelled=True)
            if f.empty or f.iloc[-1].market_date!=plan['asof']:raise ValueError('Missing latest daily features')
            row=f.iloc[-1]
            if row.entry_timestamp!=pd.Timestamp(plan['entry_time']) or row.label_end!=pd.Timestamp(plan['exit_time']):
                raise ValueError('Feature/entry calendar mismatch')
            X=row[list(artifact['features'])].to_frame().T.astype(float)
            if not np.isfinite(X.to_numpy()).all():raise ValueError('Nonfinite model features')
            forecast=float(artifact['model'].predict(X)[0])
            if not np.isfinite(forecast):raise ValueError('Nonfinite return forecast')
            eligible=artifact['qualification'][symbol]['eligible'] is True
            rows.append({'symbol':symbol,'expected_return':forecast,'expected_return_bps':forecast*10000,
                         'tuning_qualified':eligible,
                         'entry_eligible':bool(eligible and forecast>artifact['decision_threshold'])})
        ranked=sorted([r for r in rows if r['entry_eligible']],key=lambda r:(-r['expected_return'],r['symbol']))[:2]
        outputs.append({'candidate':artifact['candidate'],'score_kind':'expected_return','forecasts':rows,
                        'selected':[{'symbol':r['symbol'],'slot_budget_fraction':.5} for r in ranked]})
    return outputs


def simulated_roundtrip(equity,selected,prices,cost_bps):
    cash=float(equity);half=cost_bps/20000.;fills=[]
    if len(selected)>2 or len({x['symbol'] for x in selected})!=len(selected):raise ValueError('Invalid selection')
    for order in selected:
        symbol=order['symbol'];weight=order['slot_budget_fraction']
        if symbol not in TARGETS or weight!=.5:raise ValueError('Outside allowed symbols or slot budget')
        opening=float(prices[symbol]['Open']);closing=float(prices[symbol]['Close'])
        if not np.isfinite([opening,closing]).all() or min(opening,closing)<=0:raise ValueError('Invalid settlement prices')
        notional=equity*weight/(1+half);units=notional/opening
        cash-=notional*(1+half)
        if cash<-1e-8:raise ValueError('Unfunded simulated cash')
        sale=units*closing;cash+=sale*(1-half)
        fills.append({'symbol':symbol,'simulated_buy_price':opening,'simulated_sell_price':closing,
                      'fractional_units':units,'entry_cost':notional*half,'exit_cost':sale*half,
                      'slot_budget_fraction':weight,'net_pnl':sale*(1-half)-notional*(1+half)})
    return {'equity_before':float(equity),'equity_after':float(cash),
            'net_return':float(cash/equity-1),'cost_bps':cost_bps,'fills':fills}


def feature_fingerprint():
    import inspect,importlib.metadata
    code='\n'.join(inspect.getsource(f) for f in [daily_frame,trading_plan,forecast_window,build_forecasts,simulated_roundtrip])
    versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','catboost','scikit-learn','pandas_market_calendars']}
    return digest({'source':code,'versions':versions})


class ShadowAdapter:
    def __init__(self,store,clock=utc_now,artifact_dir=None):
        self.store=Path(store);self.clock=clock;self.artifact_dir=Path(artifact_dir) if artifact_dir else None
        self.journal=Journal(self.store/'events.sqlite3',clock)

    def artifact_path(self,item):
        # A relocation changes only lookup, never the pinned identity or journal.
        path=Path(item['path'])
        if self.artifact_dir is not None:return self.artifact_dir/path.name
        return path if path.is_absolute() else PROJECT_ROOT/path

    def registry(self):
        event=next((x for x in self.journal.events() if x['kind']=='registry'),None)
        if not event:raise ValueError('Initialize the frozen candidate registry first')
        return event['payload']

    def initialize(self,manifest=DEFAULT_MANIFEST,initial_equity=100000.):
        existing=next((x for x in self.journal.events() if x['kind']=='registry'),None)
        if existing:self.artifacts();return existing,False
        if not np.isfinite(initial_equity) or initial_equity<=0:raise ValueError('Invalid simulated starting equity')
        source=json.loads(Path(manifest).read_text());candidates=[]
        for name,item in sorted(source.items()):
            path=Path(item['path']);path=path if path.is_absolute() else PROJECT_ROOT/path
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            if sha!=item['sha256']:raise ValueError('Candidate differs from frozen manifest')
            artifact=joblib.load(path)
            self.validate_artifact(artifact,name)
            candidates.append({'candidate':name,'path':str(path),'sha256':sha,
                               'prospective_start':artifact['prospective_start']})
        if len(candidates)!=2:raise ValueError('This paired shadow test requires two candidates')
        payload={'feature_fingerprint':feature_fingerprint(),
                 'tracking_start_trade_date':max(max(x['prospective_start'] for x in candidates),upcoming_plan(self.clock())['trade_date']),
                 'schema':'daily_shadow_registry_v1','candidates':candidates,'tradable_symbols':list(TARGETS),
                 'initial_virtual_equity':initial_equity,'slot_budget_fraction':.5,'maximum_positions':2,
                 'cost_bps':10,'stress_cost_bps':20,'cash_yield':0,
                 'forecast_deadline_minutes_before_open':5,'settlement':'raw daily regular open/close; simulated fills, no broker orders',
                 'logging':'append-only SQLite triggers and verified hash chain; local machine clock trusted; not externally anchored',
                 'automatic_promotion':False}
        return self.journal.append('registry','registry',payload)

    @staticmethod
    def validate_artifact(artifact,name):
        if artifact.get('schema')!='daily_return_research_v1' or artifact.get('candidate')!=name:
            raise ValueError('Unexpected research candidate schema')
        if artifact.get('shadow_only') is not True or artifact.get('deployment_eligible') is not False:
            raise ValueError('Only isolated shadow-only candidates are supported')
        if set(artifact['tradable_symbols'])!=set(TARGETS) or artifact.get('horizon_sessions')!=1:
            raise ValueError('Unsupported symbols/horizon')

    def artifacts(self):
        if self.registry()['feature_fingerprint']!=feature_fingerprint():raise ValueError('Frozen feature/adapter implementation changed; use a new experiment')
        artifacts=[]
        for item in self.registry()['candidates']:
            path=self.artifact_path(item)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Frozen candidate hash changed')
            artifact=joblib.load(path);self.validate_artifact(artifact,item['candidate']);artifacts.append(artifact)
        return artifacts

    def record(self,asof,source):
        plan=trading_plan(asof);registry=self.registry()
        existing=next((e for e in self.journal.events() if e['event_key']==f'forecast:{asof}'),None)
        if existing:return existing,False
        start=max(x['prospective_start'] for x in registry['candidates'])
        forecast_window(plan,self.clock(),start)
        artifacts=self.artifacts()
        raw={s:check_frame(source.history(s,asof),asof) for s in TARGETS}
        snapshots={s:input_blob(f,self.store) for s,f in raw.items()}
        forecasts=build_forecasts(artifacts,raw,plan)
        payload={**plan,'input_origin':source.origin,'input_snapshots':snapshots,'candidate_forecasts':forecasts,
                 'orders_submitted':False,'mode':'prospective_shadow'}
        def guard(now,events):
            forecast_window(plan,now,start)
            self.artifacts()  # Recheck pins immediately before accepting the event.
        return self.journal.append('forecast_batch',f'forecast:{asof}',payload,guard)

    def settle(self,trade_date,source):
        events=self.journal.events();registry=self.registry()
        forecast=next((e for e in events if e['kind']=='forecast_batch' and e['payload']['trade_date']==trade_date),None)
        if not forecast:raise ValueError('No timely prospective forecast for this trade date')
        existing=next((e for e in events if e['event_key']==f'settlement:{trade_date}'),None)
        if existing:return existing,False
        eligible=(pd.Timestamp(trade_date).tz_localize('America/New_York')+pd.DateOffset(days=1)+pd.Timedelta(minutes=20)).tz_convert('UTC')
        if self.clock()<eligible:raise ValueError('Full daily settlement input is not yet available')
        outstanding=[e for e in events if e['kind']=='forecast_batch' and e['payload']['trade_date']<trade_date
                     and not any(x['event_key']==f"settlement:{e['payload']['trade_date']}" for x in events)]
        if outstanding:raise ValueError('Settle older forecast batches first')
        self.artifacts()
        frames={s:check_frame(source.prices(s,trade_date),trade_date) for s in TARGETS}
        prices={s:{k:float(f.iloc[-1][k]) for k in ['Open','Close']} for s,f in frames.items()}
        snapshots={s:input_blob(f,self.store) for s,f in frames.items()}
        settlements=[e for e in events if e['kind']=='settlement_batch']
        prior=settlements[-1]['payload']['portfolios'] if settlements else []
        portfolios=[]
        for candidate in forecast['payload']['candidate_forecasts']:
            name=candidate['candidate'];previous=next((x for x in prior if x['candidate']==name),None)
            equity=previous['primary']['equity_after'] if previous else registry['initial_virtual_equity']
            stress=previous['stress']['equity_after'] if previous else registry['initial_virtual_equity']
            primary=simulated_roundtrip(equity,candidate['selected'],prices,registry['cost_bps'])
            stressed=simulated_roundtrip(stress,candidate['selected'],prices,registry['stress_cost_bps'])
            portfolios.append({'candidate':name,'primary':primary,'stress':stressed})
        payload={'trade_date':trade_date,'forecast_event_hash':forecast['event_hash'],'price_basis':source.price_basis,
                 'input_origin':source.origin,'input_snapshots':snapshots,'prices':prices,
                 'portfolios':portfolios,'orders_submitted':False,'fill_status':'simulated_open_close_fills'}
        def guard(now,events):
            if now<eligible:raise ValueError('Settlement window not open')
            latest=[e for e in events if e['kind']=='settlement_batch']
            if (latest[-1]['event_hash'] if latest else None)!=(settlements[-1]['event_hash'] if settlements else None):
                raise ValueError('Portfolio state changed; retry settlement')
        return self.journal.append('settlement_batch',f'settlement:{trade_date}',payload,guard)


class OfflineSource:
    origin='explicit_offline_snapshot'
    price_basis='offline_as_supplied'
    def __init__(self,directory):self.directory=Path(directory)
    def history(self,symbol,asof):return pd.read_parquet(self.directory/f'{symbol}_daily.parquet')
    def prices(self,symbol,day):return self.history(symbol,day)


class AlpacaDailySource:
    origin='alpaca_sip_read_only'
    price_basis='raw_daily_ohlc'
    def __init__(self):self._api=None
    def api(self):
        if self._api is None:
            import os,functools
            os.environ['APCA_RETRY_MAX']='0'
            from broker import get_trading_api
            self._api=get_trading_api()
            self._api._session.request=functools.partial(self._api._session.request,timeout=20)
        return self._api
    def fetch(self,symbol,start,end,adjustment):
        f=self.api().get_bars(symbol,'1Day',start=start.isoformat(),end=end.isoformat(),feed='sip',adjustment=adjustment,limit=None).df
        if f.empty:raise ValueError(f'No daily bars for {symbol}')
        f.index=pd.to_datetime(f.index,utc=True)
        return f.rename(columns={c:c.capitalize() for c in f.columns}).sort_index()
    def history(self,symbol,asof):
        day=pd.Timestamp(asof).tz_localize('America/New_York')
        return self.fetch(symbol,day-pd.Timedelta(days=400),day+pd.DateOffset(days=1)-pd.Timedelta(nanoseconds=1),'all')
    def prices(self,symbol,day):
        start=pd.Timestamp(day).tz_localize('America/New_York')
        return self.fetch(symbol,start,start+pd.DateOffset(days=1)-pd.Timedelta(nanoseconds=1),'raw')
