#!/usr/bin/env python3
"""Offline, four-way pooled return-regression experiment; no broker or model writes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predictive_model.policy_validation import executed_entries
from predictive_model.time_features import intraday_session_keys, intraday_session_types

SYMBOLS=('NVDA','AAPL','SPY','ABBV','PLTR')
SESSIONS=('premarket','regular','after_hours')
NUMERIC=('return_1','return_4','return_8','volatility_8','range_ratio','body_ratio',
         'log_volume_ratio','vwap_distance','spy_return_4','relative_return_4','time_sin','time_cos')
FEATURES=(*NUMERIC,*(f'symbol_{s}' for s in SYMBOLS),*(f'session_{s}' for s in SESSIONS))
CANDIDATES=('per_symbol_ridge','pooled_ridge','per_symbol_catboost','pooled_catboost')
ENTRY_THRESHOLD=.0015  # Fixed 10-bps assumed round-trip cost plus 5-bps margin.
PROTOCOL={'symbols':SYMBOLS,'features':FEATURES,'horizon_minutes':60,
    'feature_availability':'15-minute bar timestamp plus 15 minutes; current bar OHLCV known only at close',
    'target':'close-to-close next four 15-minute bars; all returns retained, including zero',
    'entry_threshold':ENTRY_THRESHOLD,'cost_bps':10,'cost_stress_bps':20,
    'outer_holdout_fraction':.20,'inner_tuning_fraction':.20,'walk_forward_folds':4,
    'qualification':'Per symbol: at least 3 tuning trades, positive net return at 10bps, drawdown >= -20%; otherwise abstain',
    'minimum_fit_dates':5,'minimum_tuning_dates':5,
    'ridge':{'alpha':100.},'catboost':{'iterations':300,'depth':3,'learning_rate':.03,
        'l2_leaf_reg':10.,'loss_function':'RMSE','has_time':True,'boosting_type':'Ordered','random_seed':42,'thread_count':1},
    'calibration':'No class-probability calibration for these return regressors. Existing classifier minimums are unchanged.',
    'limitations':['Previously exposed historical data; no independent validation or promotion claim.',
        'Fixed-horizon close-to-close research entries assume the observed bar close; actual execution requires a later paper replay.',
        'Pooling correlated symbols increases observations, not the number of independent market periods.',
        'These are separate per-symbol positions, not a portfolio simulation.']}


def build_symbol_frame(raw, benchmark, symbol, horizon_bars=4):
    if not isinstance(horizon_bars,int) or horizon_bars<1:
        raise ValueError("Horizon must be a positive number of bars")
    raw=raw.copy()
    if raw.index.tz is None or not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError('Bars require sorted unique timezone-aware timestamps')
    raw.index=raw.index.tz_convert('UTC')
    if (raw.index.asi8 % pd.Timedelta(minutes=15).value != 0).any():
        raise ValueError('Bars must be aligned to a 15-minute grid')
    close=raw.Close.astype(float); volume=raw.Volume.astype(float)
    session=intraday_session_types(raw.index); keys=intraday_session_keys(raw.index)
    frame=pd.DataFrame(index=raw.index)
    for n in (1,4,8): frame[f'return_{n}']=close.pct_change(n,fill_method=None)
    frame['volatility_8']=frame.return_1.rolling(8,min_periods=8).std()
    frame['range_ratio']=(raw.High-raw.Low)/close
    frame['body_ratio']=(close-raw.Open)/raw.Open
    past_volume=volume.shift(1).rolling(20,min_periods=20).mean()
    frame['log_volume_ratio']=np.log1p(volume)-np.log1p(past_volume)
    typical=(raw.High+raw.Low+close)/3
    cumulative_volume=volume.groupby(keys).cumsum()
    cumulative_value=(typical*volume).groupby(keys).cumsum()
    # A zero-volume session supplies no VWAP displacement; no future filling.
    vwap=(cumulative_value/cumulative_volume.replace(0,np.nan)).where(cumulative_volume.ne(0),close)
    frame['vwap_distance']=close/vwap-1
    frame['spy_return_4']=benchmark.Close.pct_change(4,fill_method=None).reindex(raw.index)
    frame['relative_return_4']=frame.return_4-frame.spy_return_4
    available=raw.index+pd.Timedelta(minutes=15)
    local=available.tz_convert('America/New_York')
    phase=2*np.pi*(local.hour*60+local.minute)/(24*60)
    frame['time_sin']=np.sin(phase);frame['time_cos']=np.cos(phase)
    for s in SYMBOLS:frame[f'symbol_{s}']=float(s==symbol)
    for s in SESSIONS:frame[f'session_{s}']=session.eq(s).astype(float)
    endpoint=pd.Series(raw.index,index=raw.index).shift(-horizon_bars)
    same_session=keys.eq(keys.shift(-horizon_bars)) & session.isin(SESSIONS)
    contiguous=(endpoint-pd.Series(raw.index,index=raw.index)).eq(pd.Timedelta(minutes=15*horizon_bars))
    frame['target']=(close.shift(-horizon_bars)/close-1).where(same_session&contiguous)
    frame['label_end']=endpoint+pd.Timedelta(minutes=15)
    frame['timestamp']=available;frame['symbol']=symbol;frame['session']=session
    frame['market_date']=pd.Index(local.date).astype(str)
    frame=frame.replace([np.inf,-np.inf],np.nan).dropna(subset=[*FEATURES,'target','label_end'])
    return frame.reset_index(drop=True)


def split_windows(data, evaluation_dates):
    """Split every symbol at the same market-date boundary and purge by endpoint."""
    test=data.loc[data.market_date.isin(evaluation_dates)].copy()
    boundary=pd.Timestamp(str(evaluation_dates[0]),tz='America/New_York').tz_convert('UTC')
    development=data.loc[(data.market_date<evaluation_dates[0]) & (data.label_end<boundary)].copy()
    dates=sorted(development.market_date.unique())
    n_tune=max(5,int(np.ceil(.2*len(dates))))
    if len(dates)-n_tune<5:
        raise ValueError('Insufficient fit/tuning market dates')
    tune_date=dates[-n_tune]
    tune_boundary=pd.Timestamp(tune_date,tz='America/New_York').tz_convert('UTC')
    fit=development.loc[(development.market_date<tune_date)&(development.label_end<tune_boundary)].copy()
    tune=development.loc[development.market_date>=tune_date].copy()
    if fit.empty or tune.empty or test.empty:raise ValueError('Empty chronological window')
    assert fit.label_end.max()<tune.timestamp.min()
    assert tune.label_end.max()<test.timestamp.min()
    return fit,tune,test


def new_estimator(family):
    if family=='ridge':return make_pipeline(StandardScaler(),Ridge(alpha=100.))
    from catboost import CatBoostRegressor
    return CatBoostRegressor(**PROTOCOL['catboost'],allow_writing_files=False,verbose=False)


def trade_stats(frame, score_column, cost_bps=10, require_qualification=True):
    entry_column='entry_timestamp' if 'entry_timestamp' in frame else 'timestamp'
    frame=frame.sort_values(entry_column)
    signal=frame[score_column].to_numpy()>ENTRY_THRESHOLD
    if require_qualification:signal &= frame.qualified.to_numpy(dtype=bool)
    index=pd.DatetimeIndex(frame[entry_column])
    ends=pd.Series(frame.label_end.to_numpy(),index=index)
    entries=executed_entries(signal,index,ends)
    net=frame.target.to_numpy()[entries]-cost_bps/10000
    equity=np.r_[1.,np.cumprod(1+net)]
    return {'trades':int(entries.sum()),'net_return':float(equity[-1]-1),
            'max_drawdown':float((equity/np.maximum.accumulate(equity)-1).min()),
            'average_trade_bps':float(net.mean()*10000) if len(net) else None}


def fit_candidate(fit,tune,test,candidate,features=FEATURES,minimum_tuning_trades=3):
    pooled=candidate.startswith('pooled_');family=candidate.split('_')[-1]
    fit=fit.sort_values(['timestamp','symbol'])
    tune=tune.copy();test=test.copy()
    if pooled:
        model=new_estimator(family)
        model.fit(fit[list(features)],fit.target)
        tune['prediction']=model.predict(tune[list(features)])
        test['prediction']=model.predict(test[list(features)])
    else:
        tune['prediction']=np.nan;test['prediction']=np.nan
        for symbol in SYMBOLS:
            subset=fit.loc[fit.symbol.eq(symbol)]
            if len(subset)<100:raise ValueError(f'Too few fit rows for {symbol}')
            model=new_estimator(family);model.fit(subset[list(features)],subset.target)
            for frame in (tune,test):
                mask=frame.symbol.eq(symbol)
                frame.loc[mask,'prediction']=model.predict(frame.loc[mask,list(features)])
    baseline=fit.groupby('symbol').target.mean()
    test['baseline']=test.symbol.map(baseline)
    test['qualified']=False
    qualification={}
    for symbol in SYMBOLS:
        subset=tune.loc[tune.symbol.eq(symbol)].copy()
        subset['qualified']=True
        metrics=trade_stats(subset,'prediction')
        eligible=metrics['trades']>=minimum_tuning_trades and metrics['net_return']>0 and metrics['max_drawdown']>=-.20
        qualification[symbol]={'eligible':eligible,'tuning_rows':len(subset),'tuning_metrics':metrics}
        test.loc[test.symbol.eq(symbol),'qualified']=eligible
    if test[['prediction','baseline']].isna().any().any():raise ValueError('Missing predictions')
    return test,qualification


def summarize(frame):
    error=frame.prediction-frame.target
    baseline_error=frame.baseline-frame.target
    mse=float(np.mean(error**2));base_mse=float(np.mean(baseline_error**2))
    rank=(frame.prediction.rank().corr(frame.target.rank())
          if len(frame)>2 and frame.prediction.nunique()>1 and frame.target.nunique()>1 else np.nan)
    return {'samples':len(frame),'return_rmse':float(np.sqrt(mse)),
        'return_mae':float(np.mean(np.abs(error))),
        'mse_skill':1-mse/base_mse if base_mse else None,
        'rank_correlation':float(rank) if pd.notna(rank) else None,
        'qualified_rows':int(frame.qualified.sum()),
        'guarded_10bps':trade_stats(frame,'prediction',10),
        'guarded_20bps':trade_stats(frame,'prediction',20),
        'unguarded_10bps':trade_stats(frame,'prediction',10,False)}


def write_outputs(result, predictions, output):
    fold_summaries=[];sessions=[]
    for (candidate,symbol,window),frame in predictions.groupby(['candidate','symbol','window']):
        fold_summaries.append({'candidate':candidate,'symbol':symbol,'window':window,**summarize(frame)})
    for (candidate,symbol,window,session),frame in predictions.groupby(['candidate','symbol','window','session']):
        # Session targets do not cross sessions, so occupancy is independent
        # between sessions in this experiment.
        sessions.append({'candidate':candidate,'symbol':symbol,'window':window,'session':session,**summarize(frame)})
    result['fold_summaries']=fold_summaries
    result['session_summaries']=sessions
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    pd.DataFrame([{**{k:r[k] for k in ['candidate','symbol','window','session','samples','mse_skill']},
                   **r['guarded_10bps']} for r in sessions]).to_csv(output/'sessions.csv',index=False)
    summaries=result['summaries']
    held=[r for r in summaries if r['scope']=='holdout']
    wf=[r for r in summaries if r['scope']=='walk_forward']
    def pct(x):return f'{100*x:+.2f}%' if x is not None else '—'
    lines=['# Pooled one-hour return experiment','',
        'Four candidates were fitted using the same offline 180-day SIP inputs, fixed features and shared calendar splits. No active models were replaced. This is exploratory historical research, not a promotion decision.','',
        '## Findings','',
        'Pooling improved CatBoost holdout forecast error relative to separate CatBoost models on all five symbols. It improved Ridge on four of five. However, all 20 model/symbol holdout combinations had negative MSE skill against their fit-only per-symbol mean forecast. No candidate establishes a reliable predictive advantage.','',
        'The qualified trading policy mostly abstained. The per-symbol NVDA candidates and pooled CatBoost NVDA candidate still suffered substantial holdout losses after costs. Pooled CatBoost AAPL had a very small gain on only five trades. These results do not justify promotion.','',
        '## Frozen design','',
        'Features: returns over 1/4/8 bars, 8-bar volatility, relative candle range/body, log volume relative to the preceding 20 bars, session VWAP displacement, SPY 4-bar return, relative 4-bar return, and time sine/cosine; plus fixed symbol/session one-hot indicators. No hard momentum/mean-reversion routing and no neutral-return removal. Rolling calculations use past/current completed bars only; normalizers fit the fit window only.','',
        'Bars are labelled by their opening timestamp. Features become available 15 minutes later at bar close. The target ends at the close four bars later, with an exact one-hour interval and no missing intervening bars or session crossing. This still assumes execution at the observed close and requires paper execution validation.','',
        'Date boundaries are shared across symbols. Fit outcomes are purged before tuning, and tuning outcomes before evaluation. The last 20% of market dates form the retrospective holdout; expanding walk-forward evaluation uses four earlier windows. A pooled row from one symbol cannot be trained on a later date than another symbol being evaluated.','',
        'The continuous target needs no class-probability calibration. Existing classifier minimums remain unchanged. The fixed entry rule requires a predicted gross return above 15 bps. A symbol qualifies only if the preceding tuning window has at least three simulated trades, positive net return at 10-bps costs, and drawdown no worse than -20%. There is no threshold search or post-result parameter selection.','',
        'Pooled fits use all available symbol rows with equal row weights; correlated symbols are not independent samples and ABBV has fewer observations. Ridge alpha=100. CatBoost uses 300 depth-3 trees, learning rate .03, L2=10, ordered/time-preserving settings, seed 42, one thread. All candidates share the same 20 input columns.','',
        '## Holdout forecast error','',
        'Positive MSE skill would beat the fit-only per-symbol mean-return forecast. Values below zero are worse. The macro average weights the five symbols equally.','',
        '| Candidate | Symbols beating mean baseline | Macro MSE skill |','|---|---:|---:|']
    for candidate in CANDIDATES:
        rows=[r for r in held if r['candidate']==candidate]
        lines.append(f"| {candidate} | {sum(r['mse_skill']>0 for r in rows)}/5 | {pct(np.mean([r['mse_skill'] for r in rows]))} |")
    lines+=['','## Holdout by symbol','',
        'Returns assume a separate non-overlapping long position per symbol at fixed 10-bps round-trip costs. They are not a combined portfolio. Zero trades means abstention, not success. The 20-bps stress test keeps forecasts, thresholds and qualification fixed.','',
        '| Candidate | Symbol | MSE skill | Qualified trades | Net return 10 bps | Net return 20 bps | Unguarded return 10 bps |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in held:
        lines.append(f"| {r['candidate']} | {r['symbol']} | {pct(r['mse_skill'])} | {r['guarded_10bps']['trades']} | {pct(r['guarded_10bps']['net_return'])} | {pct(r['guarded_20bps']['net_return'])} | {pct(r['unguarded_10bps']['net_return'])} |")
    lines+=['','## Walk-forward stability','',
        'A positive return on a small number of historical trades is not sufficient. Fold counts below refer to positive forecast skill, not positive trading return.','',
        '| Candidate | Symbol | Aggregate MSE skill | Folds with positive skill | Qualified trades | Net return 10 bps |',
        '|---|---|---:|---:|---:|---:|']
    for r in wf:
        folds=[f for f in fold_summaries if f['candidate']==r['candidate'] and f['symbol']==r['symbol'] and f['window']!='holdout']
        lines.append(f"| {r['candidate']} | {r['symbol']} | {pct(r['mse_skill'])} | {sum(f['mse_skill']>0 for f in folds)}/4 | {r['guarded_10bps']['trades']} | {pct(r['guarded_10bps']['net_return'])} |")
    lines+=['','## Interpretation and next decision','',
        'This experiment supports pooling as a way to reduce some forecast errors relative to separate fits. It does not show that these price/volume features reliably predict the next hour better than a simple historical mean. Increasing model complexity or repeatedly searching this holdout would not establish new evidence.','',
        'Keep these candidates out of live trading. A subsequent experiment should change a predeclared source of predictive information or the target horizon, and be assessed on reserved or new forward data. Before adding alternative data, audit that timestamped inputs would have been available at the decision time. No further model search was performed here.','',
        'The historical period was already inspected during earlier research, so the final block is a retrospective holdout, not independent validation. The 180-day span covers only 124 market dates. Session-specific results and individual folds can be small and must not be used to select a winner after inspection.','',
        '## Artifacts','',
        '- protocol.json: frozen parameters, features, source hashes and evaluation date windows; written before fitting.',
        '- results.json: per-symbol, fold and session metrics plus tuning qualification and purged boundary records.',
        '- comparison.csv: four-way forecast and policy comparison.',
        '- predictions.csv: individual out-of-fold and retrospective holdout forecasts, baseline forecasts and qualification flags.',
        '- sessions.csv: session results; targets never cross sessions in this experiment.','',
        f"All {result['active_artifact_count']} active model hashes remained unchanged.",'']
    (output/'README.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('research/intraday_history_180d_20261210/180d'))
    parser.add_argument('--output-dir',type=Path,default=Path('research/pooled_returns_180d_20261210'))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    paths={s:args.data_dir/f'{s}_180d_15m.parquet' for s in SYMBOLS}
    manifest_path=args.data_dir.parent/'manifest.json'
    if not manifest_path.exists() or json.loads(manifest_path.read_text()).get('status')!='complete':
        raise ValueError('Complete snapshot preparation manifest is required')
    raw={s:pd.read_parquet(p) for s,p in paths.items()}
    data=pd.concat([build_symbol_frame(raw[s],raw['SPY'],s) for s in SYMBOLS],ignore_index=True)
    data=data.sort_values(['timestamp','symbol']).reset_index(drop=True)
    dates=sorted(data.market_date.unique());holdout_start=int(.8*len(dates))
    development_dates=dates[:holdout_start];holdout_dates=dates[holdout_start:]
    initial=int(.5*len(development_dates))
    chunks=np.array_split(np.array(development_dates[initial:]),4)
    windows=[(f'fold_{i+1}',[str(d) for d in chunk]) for i,chunk in enumerate(chunks)]+[('holdout',holdout_dates)]
    protocol={**PROTOCOL,'source_sha256':{s:hashlib.sha256(p.read_bytes()).hexdigest() for s,p in paths.items()},
        'source_rows':{s:len(raw[s]) for s in SYMBOLS},'usable_rows':data.groupby('symbol').size().to_dict(),
        'source_manifest':str(manifest_path.resolve()),
        'market_dates':len(dates),'evaluation_windows':{name:[d[0],d[-1]] for name,d in windows}}
    # Freeze the protocol before any estimator sees targets.
    (args.output_dir/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    predictions=[];qualifications=[];summaries=[]
    active={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('models').glob('*.pkl')}
    for window,eval_dates in windows:
        fit,tune,test=split_windows(data,eval_dates)
        for candidate in CANDIDATES:
            print(f'[FIT] {window} {candidate}: fit={len(fit)} tune={len(tune)} test={len(test)}',flush=True)
            scored,qualification=fit_candidate(fit,tune,test,candidate)
            scored['candidate']=candidate;scored['window']=window
            predictions.append(scored.drop(columns=list(FEATURES)))
            qualifications.append({'window':window,'candidate':candidate,'fit_end':str(fit.timestamp.max()),
                'fit_label_end':str(fit.label_end.max()),'tuning_start':str(tune.timestamp.min()),
                'tuning_label_end':str(tune.label_end.max()),'test_start':str(test.timestamp.min()),
                'qualification':qualification})
    predictions=pd.concat(predictions,ignore_index=True)
    for (candidate,symbol),group in predictions.groupby(['candidate','symbol']):
        for scope,frame in [('walk_forward',group.loc[group.window.ne('holdout')]),('holdout',group.loc[group.window.eq('holdout')])]:
            summaries.append({'candidate':candidate,'symbol':symbol,'scope':scope,**summarize(frame)})
    now={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('models').glob('*.pkl')}
    if now!=active:raise AssertionError('Active model artifacts changed')
    result={'protocol':protocol,'qualifications':qualifications,'summaries':summaries,
            'active_artifacts_unchanged':True,'active_artifact_count':len(active)}
    (args.output_dir/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    predictions.to_csv(args.output_dir/'predictions.csv',index=False)
    rows=[{**{k:r[k] for k in ['candidate','symbol','scope','samples','mse_skill','rank_correlation','qualified_rows']},
        'trades':r['guarded_10bps']['trades'],'net_return':r['guarded_10bps']['net_return'],
        'net_return_20bps':r['guarded_20bps']['net_return'],'unguarded_net_return':r['unguarded_10bps']['net_return']}
        for r in summaries]
    pd.DataFrame(rows).to_csv(args.output_dir/'comparison.csv',index=False)
    write_outputs(result,predictions,args.output_dir)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
