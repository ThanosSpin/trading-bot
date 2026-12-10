#!/usr/bin/env python3
"""Daily/weekly forecast and ranking research, with only five tradable symbols."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_daily_research_panel import UNIVERSE,TARGETS
from evaluate_pooled_returns import fit_candidate,summarize,ENTRY_THRESHOLD
from predictive_model.time_features import nyse

NUMERIC=('return_1','return_5','return_21','return_63','volatility_21','sma_gap_21','drawdown_63','range_ratio','log_volume_ratio','spy_return_5','spy_return_21','relative_return_21')
FEATURES=(*NUMERIC,*(f'symbol_{s}' for s in UNIVERSE))
CANDIDATES=('pooled_five_ridge','pooled_broad_ridge','pooled_five_catboost','pooled_broad_catboost')
WINDOWS={'fold_1':['2020-01-01','2020-12-31'],'fold_2':['2021-01-01','2021-12-31'],
 'fold_3':['2022-01-01','2022-12-31'],'fold_4':['2023-01-01','2024-12-31'],'historical_test':['2025-01-01','2026-12-09']}


def daily_frame(raw,spy,symbol,schedule,horizon,include_unlabelled=False):
    frame=pd.DataFrame(index=raw.index)
    close=raw.Close
    for n in (1,5,21,63):frame[f'return_{n}']=close.pct_change(n,fill_method=None)
    frame['volatility_21']=frame.return_1.rolling(21).std()
    frame['sma_gap_21']=close/close.rolling(21).mean()-1
    frame['drawdown_63']=close/close.rolling(63).max()-1
    frame['range_ratio']=(raw.High-raw.Low)/close
    frame['log_volume_ratio']=np.log1p(raw.Volume)-np.log1p(raw.Volume.shift(1).rolling(21).mean())
    for n in (5,21):frame[f'spy_return_{n}']=spy.Close.pct_change(n,fill_method=None).reindex(raw.index)
    frame['relative_return_21']=frame.return_21-frame.spy_return_21
    for s in UNIVERSE:frame[f'symbol_{s}']=float(symbol==s)
    dates=pd.Index(raw.index.tz_convert('America/New_York').date).astype(str)
    calendar_dates=[str(x.date()) for x in schedule.index]
    position={d:i for i,d in enumerate(calendar_dates)}
    # Strict scheduled-session targets: never jump across a missing asset day.
    raw_by_date=raw.copy();raw_by_date.index=dates
    target=[];entry_times=[];exit_times=[];available=[]
    for date in dates:
        i=position[date];entry_i=i+1;exit_i=i+horizon
        available.append((pd.Timestamp(date).tz_localize('America/New_York')+pd.DateOffset(days=1)+pd.Timedelta(minutes=20)).tz_convert('UTC'))
        if exit_i>=len(calendar_dates):target.append(np.nan);entry_times.append(pd.NaT);exit_times.append(pd.NaT);continue
        entry_date=calendar_dates[entry_i];exit_date=calendar_dates[exit_i]
        if any(d not in raw_by_date.index for d in calendar_dates[entry_i:exit_i+1]):
            target.append(np.nan)
            entry_times.append(pd.Timestamp(schedule.iloc[entry_i].market_open))
            exit_times.append(pd.Timestamp(schedule.iloc[exit_i].market_close))
            continue
        target.append(float(raw_by_date.loc[exit_date,'Close']/raw_by_date.loc[entry_date,'Open']-1))
        entry_times.append(pd.Timestamp(schedule.iloc[entry_i].market_open))
        exit_times.append(pd.Timestamp(schedule.iloc[exit_i].market_close))
    frame['target']=target;frame['timestamp']=pd.to_datetime(available,utc=True)
    frame['entry_timestamp']=pd.to_datetime(entry_times,utc=True);frame['label_end']=pd.to_datetime(exit_times,utc=True)
    frame['symbol']=symbol;frame['market_date']=dates;frame['session']='daily'
    required=list(FEATURES) if include_unlabelled else [*FEATURES,'target','entry_timestamp','label_end']
    return frame.replace([np.inf,-np.inf],np.nan).dropna(subset=required).reset_index(drop=True)


def split_panel(data,bounds):
    start,end=bounds
    boundary=pd.Timestamp(start,tz='America/New_York').tz_convert('UTC')
    development=data.loc[(data.market_date<start)&(data.label_end<boundary)]
    dates=sorted(development.market_date.unique())
    if len(dates)<504:raise ValueError('Need two years preceding the evaluation')
    tune_date=dates[-252];cut=pd.Timestamp(tune_date,tz='America/New_York').tz_convert('UTC')
    fit=development.loc[(development.market_date<tune_date)&(development.label_end<cut)].copy()
    tune=development.loc[development.market_date>=tune_date].copy()
    test_end=(pd.Timestamp(end,tz='America/New_York')+pd.DateOffset(days=1)).tz_convert('UTC')
    test=data.loc[(data.market_date>=start)&(data.market_date<=end)&(data.label_end<test_end)].copy()
    # Identical target-asset cohort for narrow and broader training; cold-start
    # targets are suppressed until their own fit history is established.
    counts=fit.groupby('symbol').size()
    usable=[s for s in TARGETS if counts.get(s,0)>=126]
    tune=tune.loc[tune.symbol.isin(usable)];test=test.loc[test.symbol.isin(usable)]
    assert fit.label_end.max()<tune.timestamp.min()
    assert tune.label_end.max()<test.timestamp.min()
    return fit,tune,test


def portfolio(frame,cost=10,rule='model'):
    equity=1.;curve=[1.];blocked=None;trades=0;cycles=0
    for date,group in frame.sort_values(['timestamp','symbol']).groupby('market_date',sort=True):
        entry=group.entry_timestamp.min()
        if blocked is not None and entry<blocked:continue
        if rule=='model':chosen=group.loc[group.qualified & group.prediction.gt(ENTRY_THRESHOLD)].nlargest(2,'prediction');weight=.5
        elif rule=='momentum':chosen=group.loc[group.return_63.gt(0)].nlargest(2,'return_63');weight=.5
        elif rule=='equal_weight':chosen=group;weight=.2
        else:chosen=group.loc[group.symbol.eq('SPY')];weight=1.
        if chosen.empty:continue
        equity*=1+weight*float((chosen.target-cost/10000).sum())
        curve.append(equity);blocked=chosen.label_end.max();trades+=len(chosen);cycles+=1
    curve=np.array(curve)
    return {'net_return':float(equity-1),'max_drawdown':float((curve/np.maximum.accumulate(curve)-1).min()),'position_entries':trades,'rebalance_cycles':cycles}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=Path('research/daily_broad_training_20261210'));a=parser.parse_args();out=a.output_dir;out.mkdir(parents=True,exist_ok=False)
    source=Path('research/daily_panel_2016_20261209');manifest=json.loads((source/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Incomplete daily panel')
    raw={s:pd.read_parquet(source/f'{s}_daily.parquet') for s in UNIVERSE}
    schedule=nyse.schedule(start_date='2016-01-01',end_date='2026-12-31')
    protocol={'tradable_symbols':TARGETS,'training_universe':UNIVERSE,'features':FEATURES,'horizons_sessions':[1,5],
      'targets':'Next regular open to next close (1 session), or fifth regular close (5 sessions). Final daily OHLCV available at 00:20 New York on the following calendar day, before the next regular open.',
      'candidates':CANDIDATES,'windows':WINDOWS,'tuning_sessions':252,'minimum_tuning_trades':10,'entry_threshold':ENTRY_THRESHOLD,
      'cost_bps':10,'stress_cost_bps':20,'ridge_alpha':100,'catboost':'Same 300 depth-3 ordered trees, learning_rate=.03 L2=10 seed=42 has_time=True thread_count=1',
      'portfolio':'Long-only top two qualified forecasts above 15bps, 50% per slot, unused slots cash; block overlap until fixed exit.',
      'benchmarks':'Cash, equal-weight available current five (20% per slot), SPY, positive 63-session momentum top two; same timing and round-trip costs.',
      'historical_status':'Retrospective, current surviving universe selected today; not a point-in-time selection universe. Previously examined 2025-26 outcomes.',
      'prospective_validation_start':'2026-12-11','source_manifest':manifest}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('models').glob('*.pkl')}
    before=hashes();predictions=[];qualification=[]
    for horizon in [1,5]:
        data=pd.concat([daily_frame(raw[s],raw['SPY'],s,schedule,horizon) for s in UNIVERSE],ignore_index=True).sort_values(['timestamp','symbol'])
        for window,bounds in WINDOWS.items():
            fit,tune,test=split_panel(data,bounds)
            for candidate in CANDIDATES:
                training=fit if '_broad_' in candidate else fit.loc[fit.symbol.isin(TARGETS)]
                print('[FIT]',horizon,window,candidate,len(training),len(tune),len(test),flush=True)
                scored,q=fit_candidate(training,tune,test,candidate,features=FEATURES,minimum_tuning_trades=10)
                scored['candidate']=candidate;scored['window']=window;scored['horizon']=horizon
                # Keep momentum for a fixed simple ranking benchmark.
                predictions.append(scored.drop(columns=[c for c in FEATURES if c!='return_63']))
                qualification.append({'horizon':horizon,'window':window,'candidate':candidate,'fit_rows':len(training),
                  'fit_label_end':str(training.label_end.max()),'tuning_start':str(tune.timestamp.min()),
                  'tuning_label_end':str(tune.label_end.max()),'test_start':str(test.timestamp.min()),'qualification':q})
    pred=pd.concat(predictions,ignore_index=True);summaries=[];portfolios=[]
    for (horizon,candidate),group in pred.groupby(['horizon','candidate']):
        for scope,frame in [('walk_forward',group[group.window.ne('historical_test')]),('historical_test',group[group.window.eq('historical_test')])]:
            for symbol,part in frame.groupby('symbol'):summaries.append({'horizon':int(horizon),'candidate':candidate,'scope':scope,'symbol':symbol,**summarize(part)})
            portfolios.append({'horizon':int(horizon),'candidate':candidate,'scope':scope,
               'model_10bps':portfolio(frame,10),'model_20bps':portfolio(frame,20),
               'momentum_10bps':portfolio(frame,10,'momentum'),'equal_weight_10bps':portfolio(frame,10,'equal_weight'),'spy_10bps':portfolio(frame,10,'spy')})
    assert before==hashes()
    result={'protocol':protocol,'summaries':summaries,'portfolios':portfolios,'qualifications':qualification,'active_models_unchanged':True,'active_model_count':len(before)}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');pred.to_csv(out/'predictions.csv',index=False)
    rows=[{**{k:r[k] for k in ['horizon','candidate','scope','symbol','samples','mse_skill','rank_correlation']},'trades':r['guarded_10bps']['trades'],'net_return':r['guarded_10bps']['net_return']} for r in summaries]
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    print('[DONE]',out,flush=True)
if __name__=='__main__':main()
