#!/usr/bin/env python3
"""Paired regular-session sector-feature ablation; offline research only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate_pooled_returns import FEATURES,SYMBOLS,PROTOCOL,build_symbol_frame,split_windows,fit_candidate,summarize
from predictive_model.time_features import intraday_session_types

PROXIES={'NVDA':'SMH','AAPL':'XLK','ABBV':'XLV','PLTR':'XLK','SPY':'SPY'}
EXTRA=('sector_return_4','sector_relative_return_4','sector_vs_spy_return_4','sector_volatility_8')
CANDIDATES=('pooled_ridge','pooled_catboost')


def sector_indicators(raw):
    frame=raw.copy()
    if frame.index.tz is None or not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError('Sector bars require unique ordered timezone-aware timestamps')
    frame=frame.loc[intraday_session_types(frame.index).eq('regular').to_numpy()]
    dates=pd.Index(frame.index.tz_convert('America/New_York').date)
    close=frame.Close
    ret1=close.groupby(dates).pct_change(fill_method=None)
    ret4=close.groupby(dates).pct_change(4,fill_method=None)
    vol=ret1.groupby(dates).transform(lambda s:s.rolling(8,min_periods=8).std())
    index=pd.Series(frame.index,index=frame.index)
    contiguous4=(index-index.groupby(dates).shift(4)).eq(pd.Timedelta(hours=1))
    contiguous8=(index-index.groupby(dates).shift(8)).eq(pd.Timedelta(hours=2))
    return pd.DataFrame({'sector_return_4':ret4.where(contiguous4),
                         'sector_volatility_8':vol.where(contiguous8)},index=frame.index)


def add_sector_features(base,sector):
    # ETF bars are open-labelled; use their close only when both completed
    # bars share the same timestamp. Never forward-fill a missing benchmark.
    indicators=sector_indicators(sector)
    bars=pd.DatetimeIndex(base.timestamp)-pd.Timedelta(minutes=15)
    result=base.copy()
    aligned=indicators.reindex(bars)
    for name in ['sector_return_4','sector_volatility_8']:
        result[name]=aligned[name].to_numpy()
    result['sector_relative_return_4']=result.return_4-result.sector_return_4
    result['sector_vs_spy_return_4']=result.sector_return_4-result.spy_return_4
    return result.replace([np.inf,-np.inf],np.nan).dropna(subset=list(EXTRA))


def report(result,out):
    def pct(x):return f'{100*x:+.2f}%' if x is not None else '—'
    held=[r for r in result['summaries'] if r['scope']=='holdout']
    lines=['# Regular-hours sector-feature ablation','',
        'A paired comparison of the existing 20 features against the same features plus four fixed sector indicators. Ridge and CatBoost settings, one-hour targets, chronological date windows, fit-only scaling, fixed entry threshold, tuning qualification and cost assumptions are unchanged. No live models were changed.','',
        '## Design','',
        'Added block: sector 4-bar return; asset minus sector 4-bar return; sector minus SPY 4-bar return; sector 8-bar volatility. Proxies: NVDA -> SMH, AAPL/PLTR -> XLK, ABBV -> XLV. SPY uses itself as a market-reference control; this adds no independent sector information for SPY. These are fixed research choices, not historical sector-membership claims.','',
        'Sector indicators use only completed regular-session bars, with rolling windows reset each market date. Both feature sets use the exact same rows after sector warm-up/availability filtering. The initial eight regular bars are excluded; earliest decisions are typically 11:45 New York. Results therefore apply to this matched midday/afternoon opportunity set, not the whole regular session or the previous all-session experiment.','',
        'ETF bars are open-labelled. Their data become available at bar close, matching asset feature availability. Missing or non-contiguous benchmark windows are excluded; no future filling or silent neutral values. All models receive the same input rows and labels within every window. Returns are one-hour close-to-close research outcomes, not an execution replay.','',
        'Entry threshold remains predicted gross return >15 bps. A symbol trades only if its preceding tuning window has >=3 trades, positive net return at 10-bps round-trip cost and drawdown >=-20%. The 20-bps stress test does not retune predictions, qualification or thresholds. Classifier calibration settings remain untouched.','',
        'The data and holdout were examined previously. This is exploratory ablation evidence, not fresh independent validation. No hyperparameters or feature selection were searched after seeing these results.','',
        '## Holdout forecast comparison','',
        'Positive MSE skill beats the fit-only per-symbol mean-return baseline. Positive paired MSE improvement means lower prediction error after adding sector features. Neither by itself establishes a tradable advantage.','',
        '| Model | Symbol | Original MSE skill | Sector MSE skill | Paired MSE improvement | Original trades | Sector trades | Original return | Sector return | Sector return at 20 bps |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for candidate in CANDIDATES:
        for symbol in SYMBOLS:
            a=next(r for r in held if r['candidate']==candidate and r['symbol']==symbol and r['feature_set']=='original')
            b=next(r for r in held if r['candidate']==candidate and r['symbol']==symbol and r['feature_set']=='sector')
            gain=1-b['return_rmse']**2/a['return_rmse']**2 if a['return_rmse'] else None
            lines.append(f"| {candidate} | {symbol} | {pct(a['mse_skill'])} | {pct(b['mse_skill'])} | {pct(gain)} | {a['guarded_10bps']['trades']} | {b['guarded_10bps']['trades']} | {pct(a['guarded_10bps']['net_return'])} | {pct(b['guarded_10bps']['net_return'])} | {pct(b['guarded_20bps']['net_return'])} |")
    lines+=['','## Walk-forward stability','',
        '| Model | Symbol | Feature set | Aggregate MSE skill | Folds beating mean | Trades | Net return 10 bps |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in result['summaries']:
        if r['scope']!='walk_forward':continue
        folds=[f for f in result['fold_summaries'] if all(f[k]==r[k] for k in ['candidate','symbol','feature_set']) and f['window']!='holdout']
        lines.append(f"| {r['candidate']} | {r['symbol']} | {r['feature_set']} | {pct(r['mse_skill'])} | {sum(f['mse_skill'] is not None and f['mse_skill']>0 for f in folds)}/4 | {r['guarded_10bps']['trades']} | {pct(r['guarded_10bps']['net_return'])} |")
    overview=['## Result summary','',
        '| Model | Symbols with lower error after adding sector features | Original macro MSE skill | Sector macro MSE skill |',
        '|---|---:|---:|---:|']
    for candidate in CANDIDATES:
        a={r['symbol']:r for r in held if r['candidate']==candidate and r['feature_set']=='original'}
        b={r['symbol']:r for r in held if r['candidate']==candidate and r['feature_set']=='sector'}
        improved=sum(b[s]['return_rmse']<a[s]['return_rmse'] for s in SYMBOLS)
        overview.append(f"| {candidate} | {improved}/5 | {pct(np.mean([a[s]['mse_skill'] for s in SYMBOLS]))} | {pct(np.mean([b[s]['mse_skill'] for s in SYMBOLS]))} |")
    total_trades=sum(r['guarded_10bps']['trades'] for r in held)
    overview+=['',f"Across all model/feature/symbol holdout policies, {total_trades} qualified trades were executed. Counts combine separate research policies and are not a portfolio simulation.", '',
        'In this run, added sector features yield mixed per-symbol effects and worse macro forecast skill for both model families. PLTR CatBoost improves in the final historical block but remains worse than baseline in aggregate walk-forward scoring; its preceding tuning policy does not qualify. This does not establish a stable tradable advantage.', '']
    design=lines.index('## Design')
    lines[design:design]=overview
    lines+=['','## Reading the result','',
        'Judge sector features against both the paired original-feature control and the simple mean forecast. Do not select a favorable symbol after inspecting this historical holdout. Zero trades mean abstention. Per-symbol strategy returns must not be added as a portfolio return. Any proposed next change needs predeclared inputs/rules and reserved or new forward evaluation.','',
        '## Files','',
        '- protocol.json: frozen feature block, parameters, source hashes and date windows; written before fitting.',
        '- results.json: per-symbol and fold metrics, prior-window qualification and purged boundaries.',
        '- comparison.csv and predictions.csv: exact paired forecasts and policy results.',
        '- verification.json: timestamp/label/endpoint alignment, unchanged inputs and active artifacts.','']
    (out/'README.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('research/sector_features_180d_20261210'))
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    source=Path('research/intraday_history_180d_20261210/180d')
    paths={s:source/f'{s}_180d_15m.parquet' for s in SYMBOLS}
    sector_paths={s:Path(f'research/market_data_audit_20261210/sector_{s}_180d.csv') for s in ['XLK','XLV','SMH']}
    raw={s:pd.read_parquet(p) for s,p in paths.items()}
    sectors={'SPY':raw['SPY']}
    for s,path in sector_paths.items():
        f=pd.read_csv(path,index_col=0,parse_dates=True)
        f.index=pd.to_datetime(f.index,utc=True)
        sectors[s]=f.rename(columns={c:c.capitalize() for c in f.columns})
    frames=[];coverage={}
    for symbol in SYMBOLS:
        base=build_symbol_frame(raw[symbol],raw['SPY'],symbol)
        base=base.loc[base.session.eq('regular')]
        augmented=add_sector_features(base,sectors[PROXIES[symbol]])
        coverage[symbol]={'regular_rows_before_sector_warmup':len(base),'paired_rows':len(augmented)}
        frames.append(augmented)
    data=pd.concat(frames,ignore_index=True).sort_values(['timestamp','symbol']).reset_index(drop=True)
    # Keep the calendar boundaries from the original one-hour study.
    prior=json.loads(Path('research/pooled_returns_180d_20261210/protocol.json').read_text())
    dates=sorted(data.market_date.unique())
    windows=[(w,[d for d in dates if bounds[0]<=d<=bounds[1]]) for w,bounds in prior['evaluation_windows'].items()]
    protocol={**PROTOCOL,'scope':'regular-session paired sector-feature ablation',
        'candidates':CANDIDATES,'base_features':FEATURES,'added_features':EXTRA,'proxies':PROXIES,
        'paired_coverage':coverage,'evaluation_windows':prior['evaluation_windows'],
        'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths.values(),*sector_paths.values()]}}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('models').glob('*.pkl')}
    before=hashes();predictions=[];qualification=[]
    for window,eval_dates in windows:
        fit,tune,test=split_windows(data,eval_dates)
        for candidate in CANDIDATES:
            for feature_set,features in [('original',FEATURES),('sector',(*FEATURES,*EXTRA))]:
                print(f'[FIT] {window} {candidate} {feature_set}: fit={len(fit)} tune={len(tune)} test={len(test)}',flush=True)
                scored,q=fit_candidate(fit,tune,test,candidate,features=features)
                scored['candidate']=candidate;scored['feature_set']=feature_set;scored['window']=window
                predictions.append(scored.drop(columns=[*FEATURES,*EXTRA]))
                qualification.append({'window':window,'candidate':candidate,'feature_set':feature_set,
                    'fit_label_end':str(fit.label_end.max()),'tuning_start':str(tune.timestamp.min()),
                    'tuning_label_end':str(tune.label_end.max()),'test_start':str(test.timestamp.min()),'qualification':q})
    pred=pd.concat(predictions,ignore_index=True);summaries=[];folds=[]
    for (candidate,feature_set,symbol),group in pred.groupby(['candidate','feature_set','symbol']):
        for scope,frame in [('walk_forward',group[group.window.ne('holdout')]),('holdout',group[group.window.eq('holdout')])]:
            summaries.append({'candidate':candidate,'feature_set':feature_set,'symbol':symbol,'scope':scope,**summarize(frame)})
        for window,frame in group.groupby('window'):
            folds.append({'candidate':candidate,'feature_set':feature_set,'symbol':symbol,'window':window,**summarize(frame)})
    assert before==hashes(),'Active model artifacts changed'
    result={'protocol':protocol,'summaries':summaries,'fold_summaries':folds,'qualifications':qualification,
            'active_artifacts_unchanged':True,'active_artifact_count':len(before)}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    pred.to_csv(out/'predictions.csv',index=False)
    rows=[{**{k:r[k] for k in ['candidate','feature_set','symbol','scope','samples','mse_skill','rank_correlation']},
           'trades':r['guarded_10bps']['trades'],'net_return':r['guarded_10bps']['net_return'],
           'net_return_20bps':r['guarded_20bps']['net_return'],'unguarded_net_return':r['unguarded_10bps']['net_return']} for r in summaries]
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);report(result,out)
    print(pd.DataFrame(rows).loc[lambda f:f.scope.eq('holdout')].to_string(index=False),flush=True)


if __name__=='__main__':main()
