#!/usr/bin/env python3
"""Frozen 30-minute, two-hour and next-session return experiment; offline only."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_pooled_returns import (FEATURES, SYMBOLS, PROTOCOL as RETURN_PROTOCOL,
    ENTRY_THRESHOLD, build_symbol_frame, split_windows, fit_candidate, summarize)
from predictive_model.policy_validation import executed_entries
from predictive_model.time_features import nyse

HORIZONS=('30min','120min','next_session')
CANDIDATES=('pooled_ridge','pooled_catboost')


def next_regular_closes(raw, schedule):
    """Use the exact last 15-minute bar before the following scheduled close."""
    dates=[str(x.date()) for x in schedule.index]
    result={}
    for i,date in enumerate(dates[:-1]):
        close=pd.Timestamp(schedule.iloc[i+1].market_close).tz_convert('UTC')
        bar=close-pd.Timedelta(minutes=15)
        if bar in raw.index:
            result[date]=(float(raw.loc[bar,'Close']),close)
    return result


def common_horizon_frame(raw,benchmark,symbol,schedule):
    # The longest intraday horizon supplies the contiguous same-session cohort.
    frame=build_symbol_frame(raw,benchmark,symbol,horizon_bars=8)
    frame=frame.rename(columns={'target':'target_120min','label_end':'end_120min'})
    bar_index=pd.DatetimeIndex(frame.timestamp)-pd.Timedelta(minutes=15)
    frame['target_30min']=(raw.Close.shift(-2)/raw.Close-1).reindex(bar_index).to_numpy()
    end30=pd.Series(raw.index,index=raw.index).shift(-2)+pd.Timedelta(minutes=15)
    frame['end_30min']=pd.to_datetime(end30.reindex(bar_index).to_numpy(),utc=True)
    next_closes=next_regular_closes(raw,schedule)
    entry_price=raw.Close.reindex(bar_index).to_numpy(dtype=float)
    next_price=np.array([next_closes.get(d,(np.nan,None))[0] for d in frame.market_date])
    frame['target_next_session']=next_price/entry_price-1
    frame['end_next_session']=pd.to_datetime([next_closes.get(d,(None,pd.NaT))[1]
                                            for d in frame.market_date],utc=True)
    frame=frame.dropna(subset=[f'target_{h}' for h in HORIZONS]+[f'end_{h}' for h in HORIZONS]).copy()
    # Use the maximum across horizons for every split, not the short target's
    # end. Therefore all three experiments train on exactly the same rows.
    frame['label_end']=pd.concat([frame[f'end_{h}'] for h in HORIZONS],axis=1).max(axis=1)
    frame['target']=frame.target_120min  # Placeholder used only by split_windows.
    return frame


def horizon_view(frame,horizon):
    result=frame[[*FEATURES,'timestamp','symbol','session','market_date',
                  f'target_{horizon}',f'end_{horizon}']].copy()
    return result.rename(columns={f'target_{horizon}':'target',f'end_{horizon}':'label_end'})


def split_common_windows(data,evaluation_dates):
    fit,tune,test=split_windows(data,evaluation_dates)
    end=(pd.Timestamp(str(evaluation_dates[-1]),tz='America/New_York')+pd.DateOffset(days=1)).tz_convert('UTC')
    # Do not let a fold's long-horizon outcome cross into the next evaluation
    # fold, or into the final holdout. Apply this mask to every horizon.
    test=test.loc[test.label_end<end].copy()
    if test.empty:raise ValueError('No common test rows after endpoint purging')
    return fit,tune,test


def session_attribution(frame):
    frame=frame.sort_values('timestamp')
    index=pd.DatetimeIndex(frame.timestamp)
    ends=pd.Series(frame.label_end.to_numpy(),index=index)
    signal=(frame.prediction.to_numpy()>ENTRY_THRESHOLD)&frame.qualified.to_numpy(dtype=bool)
    entries=executed_entries(signal,index,ends)
    result={}
    for session in sorted(frame.session.unique()):
        mask=frame.session.to_numpy()==session
        subset=frame.loc[mask]
        mse=float(np.mean((subset.prediction-subset.target)**2))
        base=float(np.mean((subset.baseline-subset.target)**2))
        net=frame.target.to_numpy()[entries&mask]-.001
        equity=np.r_[1.,np.cumprod(1+net)]
        result[session]={'samples':len(subset),'mse_skill':1-mse/base if base else None,
            'trades':int((entries&mask).sum()),'net_return':float(equity[-1]-1)}
    return result


def write_report(result,output):
    summaries=result['summaries']
    def pct(x):return f'{100*x:+.2f}%' if x is not None else '—'
    held=[r for r in summaries if r['scope']=='holdout']
    lines=['# Return-horizon experiment','',
        'This offline experiment changes only the target horizon. Features, estimators, costs, entry threshold, tuning qualification and calendar windows are fixed. No active models are replaced.','',
        '## Protocol','',
        '- 30min and 120min: exactly two and eight contiguous 15-minute bars, respectively, within the same session.',
        '- next_session: the following scheduled trading day\'s regular-session close, using the exact last 15-minute bar before that close. It is not today\'s close for premarket entries.',
        '- Common entries exclude the final two hours of each session and any entry missing a next-session exit. Thus the results describe this matched opportunity set, not every possible 30-minute entry.\n- Features are available at the current 15-minute bar close. All three horizons use the same common valid entry rows and the same latest-endpoint purging.',
        '- All symbols share fit/tuning/evaluation market-date boundaries. Outcomes ending at or after the following boundary are purged, including test outcomes that would cross an evaluation fold or the holdout boundary.',
        '- Fixed predicted gross entry threshold: 15 bps. Fixed qualification: at least three prior tuning trades, positive net return at 10-bps round-trip costs, drawdown no worse than -20%. No parameter or threshold search.',
        '- Per-symbol fit-window mean-return forecasts are the baseline. A constant zero forecast is also reported as a second forecast baseline.',
        '- Separate non-overlapping long positions per symbol. No combined portfolio return is claimed. Next-session positions can span overnight; session results attribute globally simulated entries to their entry session.',
        '- Costs are stress-tested at 20 bps without retuning. Returns and raw errors across horizons differ in exposure and target variance and must not be ranked as equivalent strategies.',
        '- Existing classifier calibration minimums remain unchanged. Continuous return regression uses no class-probability calibration.','',
        'The data was already examined during previous research. These are retrospective tests, not independent validation. Next-session labels share exit prices across many entry rows, and symbols are correlated; row counts are not counts of independent outcomes. Close-based execution remains optimistic and would need forward paper validation.','',
        '## Holdout summary','',
        'Positive MSE skill beats the fit-only per-symbol mean forecast. Macro skill weights the five symbols equally. A zero-trade result is abstention, not a successful trading model.','',
        '| Horizon | Candidate | Symbols beating mean baseline | Macro MSE skill | Symbols beating zero baseline | Positive net policies with >=10 trades |',
        '|---|---|---:|---:|---:|---:|']
    for horizon in HORIZONS:
        for candidate in CANDIDATES:
            rows=[r for r in held if r['horizon']==horizon and r['candidate']==candidate]
            skill=[r['mse_skill'] for r in rows if r['mse_skill'] is not None]
            lines.append(f"| {horizon} | {candidate} | {sum(r['mse_skill'] is not None and r['mse_skill']>0 for r in rows)}/5 | {pct(np.mean(skill)) if skill else '—'} | {sum(r['zero_mse_skill'] is not None and r['zero_mse_skill']>0 for r in rows)}/5 | {sum(r['guarded_10bps']['trades']>=10 and r['guarded_10bps']['net_return']>0 for r in rows)} |")
    lines+=['','## Holdout by symbol','',
        '| Horizon | Candidate | Symbol | MSE skill | Trades | Net return 10 bps | Net return 20 bps | Unguarded return 10 bps |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in held:
        lines.append(f"| {r['horizon']} | {r['candidate']} | {r['symbol']} | {pct(r['mse_skill'])} | {r['guarded_10bps']['trades']} | {pct(r['guarded_10bps']['net_return'])} | {pct(r['guarded_20bps']['net_return'])} | {pct(r['unguarded_10bps']['net_return'])} |")
    lines+=['','## Holdout session breakdown','',
        'Trades are simulated across the complete symbol timeline before assigning them to their entry session. These counts sum separate symbol policies; no combined portfolio return is implied. Session slices are diagnostics and were not used to select or refit a policy.', '',
        '| Horizon | Candidate | Entry session | Scored rows | Macro MSE skill | Qualified entries | Symbols with positive attributed return and >=10 entries |',
        '|---|---|---|---:|---:|---:|---:|']
    for horizon in HORIZONS:
        for candidate in CANDIDATES:
            for session in ['premarket','regular','after_hours']:
                rows=[r for r in result['session_summaries'] if r['horizon']==horizon
                      and r['candidate']==candidate and r['scope']=='holdout' and r['session']==session]
                skill=[r['mse_skill'] for r in rows if r['mse_skill'] is not None]
                lines.append(f"| {horizon} | {candidate} | {session} | {sum(r['samples'] for r in rows)} | {pct(np.mean(skill)) if skill else '—'} | {sum(r['trades'] for r in rows)} | {sum(r['trades']>=10 and r['net_return']>0 for r in rows)} |")
    lines+=['','## Walk-forward stability','',
        '| Horizon | Candidate | Symbol | Aggregate MSE skill | Folds beating mean baseline | Trades | Net return 10 bps |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        if r['scope']!='walk_forward':continue
        folds=[f for f in result['fold_summaries'] if all(f[k]==r[k] for k in ['horizon','candidate','symbol']) and f['window']!='holdout']
        lines.append(f"| {r['horizon']} | {r['candidate']} | {r['symbol']} | {pct(r['mse_skill'])} | {sum(f['mse_skill'] is not None and f['mse_skill']>0 for f in folds)}/4 | {r['guarded_10bps']['trades']} | {pct(r['guarded_10bps']['net_return'])} |")
    profitable=sum(r['guarded_10bps']['trades']>=10 and r['guarded_10bps']['net_return']>0 for r in held)
    lines+=['','## Decision','',
        f"This run has {profitable} model/symbol holdout policies with positive net return and at least ten qualified trades at 10-bps costs. This is a descriptive screen, not a promotion rule or evidence of statistical significance.", '',
        'Small improvements over a fitted mean can coexist with worse error than a zero-return forecast, and abstention is not predictive success. Next-session positions must qualify on preceding tuning outcomes; their final evaluation returns must never override a failed qualification.', '',
        'The bounded horizon experiment should be judged as a complete set. Do not select a favorable horizon, symbol or session from this examined data and present it as independent validation. If no stable forecast and policy advantage remains, stop algorithm searches on this feature set. A subsequent experiment needs a predeclared new information source and reserved or new forward evaluation data.','']
    lines+=['','## Files','',
        '- protocol.json: written before fitting; fixed horizons, dates, source hashes and parameters.',
        '- results.json: per-symbol, fold and session metrics and preceding-window qualification.',
        '- predictions.csv: frozen predictions, baseline forecasts, target endpoints and qualification flags.',
        '- comparison.csv and sessions.csv: readable model and session comparisons.',
        '- verification.json: alignment, endpoint, source and active-artifact checks.','']
    (output/'README.md').write_text('\n'.join(lines))


def score_frame(frame):
    result=summarize(frame)
    zero=float(np.mean(frame.target**2))
    mse=float(np.mean((frame.prediction-frame.target)**2))
    result['zero_mse_skill']=1-mse/zero if zero else None
    result['unique_label_endpoints']=frame.label_end.nunique()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('research/intraday_history_180d_20261210/180d'))
    parser.add_argument('--output-dir',type=Path,default=Path('research/return_horizons_180d_20261210'))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    manifest_path=args.data_dir.parent/'manifest.json'
    if json.loads(manifest_path.read_text()).get('status')!='complete':raise ValueError('Incomplete snapshots')
    paths={s:args.data_dir/f'{s}_180d_15m.parquet' for s in SYMBOLS}
    raw={s:pd.read_parquet(p) for s,p in paths.items()}
    first=raw['SPY'].index.min().tz_convert('America/New_York').date()
    last=raw['SPY'].index.max().tz_convert('America/New_York').date()
    schedule=nyse.schedule(start_date=first,end_date=last+pd.Timedelta(days=7))
    data=pd.concat([common_horizon_frame(raw[s],raw['SPY'],s,schedule) for s in SYMBOLS],ignore_index=True)
    data=data.sort_values(['timestamp','symbol']).reset_index(drop=True)
    dates=[str(x.date()) for x in schedule.index if first<=x.date()<=last]
    development_dates=dates[:int(.8*len(dates))];holdout_dates=dates[len(development_dates):]
    chunks=np.array_split(np.array(development_dates[int(.5*len(development_dates)):]),4)
    windows=[(f'fold_{i+1}',[str(d) for d in chunk]) for i,chunk in enumerate(chunks)]+[('holdout',holdout_dates)]
    protocol={**RETURN_PROTOCOL,'horizons':HORIZONS,'candidates':CANDIDATES,'horizon_minutes':None,
        'target':'30/120-minute within-session returns; following trading day regular-close return',
        'common_entry_cohort':True,'latest_endpoint_purging':True,'test_window_endpoint_purging':True,
        'next_session_exit':'Exact last 15-minute bar close of the following scheduled trading day regular session',
        'source_sha256':{s:hashlib.sha256(p.read_bytes()).hexdigest() for s,p in paths.items()},
        'market_dates':len(dates),'evaluation_windows':{w:[d[0],d[-1]] for w,d in windows},
        'usable_rows':data.groupby(['symbol','session']).size().unstack(fill_value=0).to_dict(),
        'versions':{x:importlib.metadata.version(x) for x in ['numpy','pandas','scikit-learn','catboost']}}
    (args.output_dir/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def active_hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('models').glob('*.pkl')}
    before=active_hashes();predictions=[];qualification=[]
    for window,eval_dates in windows:
        common=split_common_windows(data,eval_dates)
        for horizon in HORIZONS:
            fit,tune,test=[horizon_view(f,horizon) for f in common]
            for candidate in CANDIDATES:
                print(f'[FIT] {window} {horizon} {candidate}: fit={len(fit)} tune={len(tune)} test={len(test)}',flush=True)
                scored,q=fit_candidate(fit,tune,test,candidate)
                scored['horizon']=horizon;scored['candidate']=candidate;scored['window']=window
                predictions.append(scored.drop(columns=list(FEATURES)))
                qualification.append({'window':window,'horizon':horizon,'candidate':candidate,
                    'fit_max_label_end':str(common[0].label_end.max()),'tuning_start':str(tune.timestamp.min()),
                    'tuning_max_label_end':str(common[1].label_end.max()),'test_start':str(test.timestamp.min()),
                    'qualification':q})
    predictions=pd.concat(predictions,ignore_index=True)
    summaries=[];folds=[];sessions=[]
    for (horizon,candidate,symbol),group in predictions.groupby(['horizon','candidate','symbol']):
        for scope,frame in [('walk_forward',group.loc[group.window.ne('holdout')]),('holdout',group.loc[group.window.eq('holdout')])]:
            identity={'horizon':horizon,'candidate':candidate,'symbol':symbol,'scope':scope}
            summaries.append({**identity,**score_frame(frame)})
            for session,metrics in session_attribution(frame).items():sessions.append({**identity,'session':session,**metrics})
        for window,frame in group.groupby('window'):
            folds.append({'horizon':horizon,'candidate':candidate,'symbol':symbol,'window':window,**score_frame(frame)})
    assert before==active_hashes(),'Active model artifacts changed'
    result={'protocol':protocol,'qualifications':qualification,'summaries':summaries,
            'fold_summaries':folds,'session_summaries':sessions,'active_model_count':len(before),'active_artifacts_unchanged':True}
    (args.output_dir/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    predictions.to_csv(args.output_dir/'predictions.csv',index=False)
    rows=[{**{k:r[k] for k in ['horizon','candidate','symbol','scope','samples','mse_skill','zero_mse_skill','rank_correlation','unique_label_endpoints']},
        'trades':r['guarded_10bps']['trades'],'net_return':r['guarded_10bps']['net_return'],
        'net_return_20bps':r['guarded_20bps']['net_return'],'unguarded_net_return':r['unguarded_10bps']['net_return']} for r in summaries]
    pd.DataFrame(rows).to_csv(args.output_dir/'comparison.csv',index=False)
    pd.DataFrame(sessions).to_csv(args.output_dir/'sessions.csv',index=False)
    write_report(result,args.output_dir)
    print(pd.DataFrame(rows).loc[lambda f:f.scope.eq('holdout')].to_string(index=False),flush=True)


if __name__=='__main__':main()
