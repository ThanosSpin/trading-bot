#!/usr/bin/env python3
"""Isolated fixed daily training-mix ablation; never alters frozen candidates."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_daily_broad_training import FEATURES,WINDOWS,daily_frame,split_panel
from evaluate_pooled_returns import new_estimator,trade_stats,summarize
from prepare_daily_research_panel import UNIVERSE,TARGETS
from predictive_model.time_features import nyse
from daily_portfolio_nav import replay_nav

TECH=('NVDA','AAPL','PLTR','MSFT','AVGO','AMD','ORCL','ADBE','CRM','INTC','CSCO','QCOM','TXN','MU','AMAT')
HEALTH=('ABBV','UNH','JNJ','MRK','PFE','LLY')
CANDIDATES=('five','broad','broad_target_weight_2','broad_target_weight_5','sector')


def training_subset(fit,candidate,symbol=None):
    if candidate=='five':return fit.loc[fit.symbol.isin(TARGETS)].copy()
    if candidate=='sector':
        members=UNIVERSE if symbol=='SPY' else HEALTH if symbol=='ABBV' else TECH
        return fit.loc[fit.symbol.isin(members)].copy()
    return fit.copy()


def weights(frame,candidate):
    multiplier={'broad_target_weight_2':2.,'broad_target_weight_5':5.}.get(candidate,1.)
    result=np.where(frame.symbol.isin(TARGETS),multiplier,1.)
    return result/result.mean()


def score(fit,tune,test,candidate):
    tune=tune.copy();test=test.copy();counts={}
    groups=list(test.symbol.unique()) if candidate=='sector' else [None]
    for symbol in groups:
        training=training_subset(fit,candidate,symbol).sort_values(['timestamp','symbol'])
        model=new_estimator('catboost')
        model.fit(training[list(FEATURES)],training.target,sample_weight=weights(training,candidate))
        counts[symbol or 'pooled']={'rows':len(training),'by_symbol':training.symbol.value_counts().to_dict(),
                                  'target_weight_share':float(weights(training,candidate)[training.symbol.isin(TARGETS)].sum()/len(training))}
        for frame in (tune,test):
            mask=frame.symbol.eq(symbol) if symbol else pd.Series(True,index=frame.index)
            if mask.any():frame.loc[mask,'prediction']=model.predict(frame.loc[mask,list(FEATURES)])
    test['baseline']=test.symbol.map(fit.groupby('symbol').target.mean());test['qualified']=False;q={}
    for symbol in test.symbol.unique():
        subset=tune.loc[tune.symbol.eq(symbol)].copy();subset['qualified']=True
        metrics=trade_stats(subset,'prediction')
        eligible=metrics['trades']>=10 and metrics['net_return']>0 and metrics['max_drawdown']>=-.20
        test.loc[test.symbol.eq(symbol),'qualified']=eligible
        q[symbol]={'eligible':bool(eligible),'tuning_rows':len(subset),'metrics':metrics}
    if not np.isfinite(test[['prediction','baseline']].to_numpy()).all():raise ValueError('Missing predictions')
    return test,{'fit':counts,'qualification':q}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path('research/daily_training_mix_20261211'));a=p.parse_args()
    out=a.output_dir;out.mkdir(parents=True,exist_ok=False)
    files=list(Path('models').glob('*.pkl'))+list(Path('research/daily_broad_training_20261210/frozen_candidates').glob('*.pkl'))
    before={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    protocol={'horizon_sessions':1,'candidates':CANDIDATES,'windows':WINDOWS,'features':FEATURES,
      'sector_groups':{'technology':TECH,'healthcare':HEALTH,'SPY':UNIVERSE},
      'weights':'Target rows 2x or 5x other rows, normalized to mean one; fit rows only.',
      'fixed':'Existing CatBoost hyperparameters, chronological splits, 252-session tuning, 10 minimum tuning trades, 15bps threshold, top two 50% slots; costs 10/20bps.',
      'limitations':'Exploratory retrospective ablation on current surviving universe and previously examined periods; not independent validation. No parameter selection from test results. No promotion or frozen shadow changes.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    raw={s:pd.read_parquet(Path('research/daily_panel_2016_20261209')/f'{s}_daily.parquet') for s in UNIVERSE}
    schedule=nyse.schedule(start_date='2016-01-01',end_date='2026-12-31')
    panel=pd.concat([daily_frame(raw[s],raw['SPY'],s,schedule,1) for s in UNIVERSE],ignore_index=True).sort_values(['timestamp','symbol'])
    predictions=[];diagnostics=[]
    for window,bounds in WINDOWS.items():
        fit,tune,test=split_panel(panel,bounds)
        for candidate in CANDIDATES:
            print('FIT',window,candidate,len(fit),len(tune),len(test),flush=True)
            scored,q=score(fit,tune,test,candidate);scored['candidate']=candidate;scored['window']=window
            predictions.append(scored.drop(columns=[c for c in FEATURES if c!='return_63']))
            diagnostics.append({'window':window,'candidate':candidate,'fit_label_end':str(fit.label_end.max()),'tuning_label_end':str(tune.label_end.max()),'test_start':str(test.timestamp.min()),**q})
            pd.concat(predictions).to_csv(out/'predictions.csv',index=False)
            (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    pred=pd.concat(predictions);results=[]
    for candidate,group in pred.groupby('candidate'):
        for scope,frame in [('development',group.loc[group.window.ne('historical_test')]),('historical_test',group.loc[group.window.eq('historical_test')])]:
            primary,curve,ledger=replay_nav(frame,raw,10);stress,_,_=replay_nav(frame,raw,20)
            pd.DataFrame(curve).to_csv(out/f'{candidate}_{scope}_nav.csv',index=False)
            results.append({'candidate':candidate,'scope':scope,'primary':primary,'stress':stress,'forecast_metrics':{s:summarize(f) for s,f in frame.groupby('symbol')}})
    after={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    if before!=after:raise RuntimeError('Existing model artifact changed')
    (out/'results.json').write_text(json.dumps({'results':results,'existing_artifacts_unchanged':True},indent=2)+'\n')
    lines=['# Daily training-mix ablation','','Exploratory historical results; frozen shadow and live models unchanged. See protocol.json for predeclared groups, weights and limitations.','','| Candidate | Period | Net 10bps | Drawdown | Net 20bps | Entries |','|---|---|---:|---:|---:|---:|']
    for r in results:
        v=r['primary'];lines.append(f"| {r['candidate']} | {r['scope']} | {v['net_return']:.2%} | {v['max_drawdown']:.2%} | {r['stress']['net_return']:.2%} | {v['entries']} |")
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
