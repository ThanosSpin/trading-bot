#!/usr/bin/env python3
"""Audit trusted local shadow artifacts without fitting models or accessing brokers."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from predictive_model.policy_validation import executed_entries, threshold_entry_signals
from predictive_model.time_features import intraday_session_types

FAMILIES = ('xgb', 'shallow_xgb', 'logistic', 'constant')


def prediction_frame(evaluation):
    frame = pd.DataFrame(evaluation['predictions']).copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop('timestamp'), utc=True))
    frame['label_end'] = pd.to_datetime(frame['label_end'], utc=True)
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Saved predictions must have unique ordered timestamps')
    if not (frame.label_end > frame.index).all():
        raise ValueError('Invalid saved label endpoints')
    eligible = {f['fold']: f['threshold_eligible'] for f in evaluation['folds']}
    frame['threshold_eligible'] = frame.fold.map(eligible)
    if frame.threshold_eligible.isna().any():
        raise ValueError('Missing fold threshold eligibility')
    return frame


def align_predictions(frames):
    """Use exactly the same observations and reject incompatible targets."""
    common = frames[0].index
    for frame in frames[1:]:
        common = common.intersection(frame.index)
    common = common.sort_values()
    if common.empty:
        raise ValueError('No common prediction timestamps')
    result = [frame.loc[common].copy() for frame in frames]
    reference = result[0]
    for frame in result[1:]:
        if not np.array_equal(reference.actual.to_numpy(), frame.actual.to_numpy()):
            raise ValueError('Actual labels differ on common timestamps')
        if not np.array_equal(reference.label_end.to_numpy(), frame.label_end.to_numpy()):
            raise ValueError('Label endpoints differ on common timestamps')
        if not np.allclose(reference.forward_return, frame.forward_return, atol=1e-12, rtol=0):
            raise ValueError('Forward returns differ on common timestamps')
    return result


def probability_metrics(frame):
    truth = frame.actual.to_numpy(dtype=int)
    probability = frame.calibration_probability.to_numpy(dtype=float)
    baseline = frame.baseline_probability.to_numpy(dtype=float)
    brier = float(brier_score_loss(truth, probability))
    base_brier = float(brier_score_loss(truth, baseline))
    return {'samples': len(frame), 'event_rate': float(truth.mean()), 'brier': brier,
            'baseline_brier': base_brier, 'brier_skill': 1-brier/base_brier if base_brier else None,
            'logloss': float(log_loss(truth, probability, labels=[0, 1])),
            'auc': float(roc_auc_score(truth, probability)) if len(np.unique(truth)) == 2 else None,
            'mean_probability': float(probability.mean()),
            'mean_probability_bias': float(probability.mean()-truth.mean())}


def trade_metrics(frame, entries, cost_bps):
    returns = frame.forward_return.to_numpy(dtype=float)[entries]
    net = returns-cost_bps/10000.
    equity = np.r_[1., np.cumprod(1+net)]
    gains, losses = net[net>0].sum(), -net[net<0].sum()
    return {'trades': int(entries.sum()), 'cost_bps': cost_bps,
            'net_return': float(equity[-1]-1),
            'mean_net_trade_bps': float(net.mean()*10000) if len(net) else None,
            'profit_factor': float(gains/losses) if losses else None,
            'max_drawdown': float((equity/np.maximum.accumulate(equity)-1).min()),
            'win_rate': float((net>0).mean()) if len(net) else None,
            'entries_from_ineligible_tuning': int((entries & ~frame.threshold_eligible.to_numpy(dtype=bool)).sum())}


def diagnose(frame, mode):
    signal = frame.probability.to_numpy() >= frame.threshold.to_numpy()
    ends = pd.Series(frame.label_end.to_numpy(), index=frame.index)
    entries = executed_entries(signal, frame.index, ends)
    # Apply eligibility before simulating occupancy for the separately labelled
    # counterfactual. This is diagnostic only; the deployed policy is unchanged.
    eligible_signal = threshold_entry_signals(frame.probability.to_numpy(), frame.threshold.to_numpy(),
        threshold_eligible=frame.threshold_eligible.to_numpy(), require_qualified_threshold=True)
    eligible_entries = executed_entries(eligible_signal, frame.index, ends)
    sessions = (np.full(len(frame), 'daily', dtype=object) if mode=='daily'
                else intraday_session_types(frame.index).to_numpy())
    result = {'probability': probability_metrics(frame),
              'cost_sensitivity': {str(cost): trade_metrics(frame, entries, cost) for cost in [0,5,10,20]},
              'eligible_tuning_only_counterfactual': trade_metrics(frame, eligible_entries, 10),
              'qualified_cost_sensitivity': {str(cost): trade_metrics(frame, eligible_entries, cost) for cost in [0,5,10,20]},
              'qualified_sessions': {},
              'tuning_eligible_rows': int(frame.threshold_eligible.sum()),
              'sessions': {}}
    for session in sorted(set(sessions)):
        mask = sessions==session
        subset = frame.loc[mask]
        # Never restart occupancy independently for each session: assign the
        # globally simulated entries to their entry session.
        result['sessions'][session] = {**probability_metrics(subset),
                                      **trade_metrics(subset, entries[mask], 10)}
        result['qualified_sessions'][session] = trade_metrics(subset, eligible_entries[mask], 10)
    return result


def write_report(manifest, output):
    def pct(value):
        return f"{100*value:+.2f}%" if value is not None else "—"
    native=[r for r in manifest['results'] if r['scope']=='within_history_common_families']
    intraday=[r for r in native if r['history']=='180d' and '/intraday' in r['model']]
    models=sorted({r['model'] for r in intraday})
    lines=['# Saved-model prediction and policy audit', '',
        'No models were fitted, thresholds retuned, market data downloaded or active artifacts changed.', '',
        '## Findings', '',
        'The saved comparisons do not establish a model family suitable for promotion. Probability improvement is sporadic; returns after costs and later-period evidence do not consistently support it.', '',
        'AAPL momentum is a research lead, not a selected winner: logistic regression has modest positive out-of-fold Brier skill in the 180-day run, but negative net return at 10 bps. Its saved holdout Brier skill is negative. Regular-session probability quality is better than extended-session quality in this example, yet the regular-session trades still lose after costs.', '',
        'The evaluator can simulate entries from a fold even when no tuning threshold qualified. This materially affects some reported results. The qualified-tuning-only calculation is labelled post-hoc and is not an approved replacement policy.', '',
        '## Comparison method', '',
        'Every family within a history/model combination is evaluated on exactly the same timestamp intersection. Labels, label endpoints and forward returns must match. These are comparisons of full pipelines: feature selection and learned thresholds can differ by family.', '',
        'The five intraday models available in both history runs have no shared out-of-fold timestamps. Their 60-day out-of-fold dates begin after the 180-day out-of-fold dates finish. Consequently there is no matched-date intraday family comparison across history lengths in these artifacts. Within-history family comparisons remain valid. Matched-date XGBoost holdout diagnostics are available separately in analysis.json and the CSVs.', '',
        'Only XGBoost individual holdout predictions were serialized. Other families have aggregate holdout metrics, so their individual holdout dates and session breakdown cannot be independently re-aligned. These previously examined historical periods do not constitute fresh independent validation.', '',
        'Brier skill is improvement over the saved fit-only base-rate forecast; positive is better. Joint event probabilities are scored independently of the gated entry decision. Returns are fixed-horizon, non-overlapping research simulations, not portfolio execution replay.', '',
        '## 180-day intraday probabilities', '',
        '| Model | XGBoost skill | Shallow XGBoost skill | Logistic skill | Constant skill |',
        '|---|---:|---:|---:|---:|']
    for model in models:
        row={r['family']:r for r in intraday if r['model']==model}
        lines.append('| '+model+' | '+' | '.join(pct(row[f]['probability']['brier_skill']) for f in FAMILIES)+' |')
    lines+=['', '## 180-day intraday policy results', '',
        'Costs are assumed round-trip costs per entry. Zero trades means no evidence of a tradable advantage.', '',
        '| Model | Family | Trades | Before costs | After 10 bps | After 20 bps | Entries from unqualified tuning | Qualified-only trades | Qualified-only return |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in intraday:
        m=r['cost_sensitivity']['10']; q=r['eligible_tuning_only_counterfactual']
        lines.append(f"| {r['model']} | {r['family']} | {m['trades']} | {pct(r['cost_sensitivity']['0']['net_return'])} | {pct(m['net_return'])} | {pct(r['cost_sensitivity']['20']['net_return'])} | {m['entries_from_ineligible_tuning']} | {q['trades']} | {pct(q['net_return'])} |")
    lines+=['', '## AAPL momentum session example (180 days)', '',
        'Entries are simulated globally before attributing trades to their entry session. These are attribution results, not a simulation of disabling all other sessions. A position may finish in a later session.', '',
        '| Family | Session | Scored rows | Brier skill | Trades | Return after 10 bps |',
        '|---|---|---:|---:|---:|---:|']
    for r in intraday:
        if r['model']=='AAPL/intraday_mom' and r['family'] in ['xgb','logistic']:
            for session,m in r['sessions'].items():
                lines.append(f"| {r['family']} | {session} | {m['samples']} | {pct(m['brier_skill'])} | {m['trades']} | {pct(m['net_return'])} |")
    lines+=['', '## Daily family comparisons (180-day run artifacts)', '',
        'Daily inputs are identical between the paired runs. These are native daily out-of-fold results, not intraday returns.', '',
        'NVDA daily logistic illustrates temporal instability: a large positive out-of-fold policy return coexists with negative Brier skill and a strongly negative saved holdout return. Positive backtest return alone does not establish a reliable forecast.', '',
        '| Model | Family | Brier skill | Trades | Net return (10 bps) |',
        '|---|---|---:|---:|---:|']
    for r in native:
        if r['history']=='180d' and r['model'].endswith('/daily'):
            m=r['cost_sensitivity']['10']
            lines.append(f"| {r['model']} | {r['family']} | {pct(r['probability']['brier_skill'])} | {m['trades']} | {pct(m['net_return'])} |")
    lines+=['', '## Saved 180-day holdout aggregates (all families)', '',
        'These are the existing aggregate results, not newly aligned family holdout predictions. Small positive returns with very few trades do not establish a reliable edge.', '',
        '| Model | Family | Brier skill | Trades | Net return (10 bps) |',
        '|---|---|---:|---:|---:|']
    for r in manifest['saved_holdout_aggregates']:
        if r['history']=='180d':
            m=r['saved_metrics']
            lines.append(f"| {r['model']} | {r['family']} | {pct(m.get('brier_skill_score'))} | {m['trade_count']} | {pct(m['net_return'])} |")
    lines+=['', '## Recommended next action', '',
        'Keep every promotion gate in force. First make an explicitly tested policy choice about refusing entries when no tuning threshold qualifies, then replay that change without choosing thresholds on these evaluation outcomes. Do not select a model from the best observed session or a handful of profitable trades.', '',
        'If a subsequent feature or session experiment is pursued, predeclare it and evaluate on reserved dates or new forward observations. Do not treat repeated inspection of this history as fresh validation.', '',
        '## Files and verification', '',
        '- family_comparison.csv: within-history and available common-date comparisons, cost sensitivity and qualified-only counterfactuals.',
        '- session_diagnostics.csv: probability quality and global-entry session attribution.',
        '- holdout_family_aggregates.csv: saved aggregate holdout results for all four families.',
        '- analysis.json: complete metrics, source artifact hashes, date ranges and limitations.',
        '', 'The constant baseline can vary across folds as training base rates change; its pooled AUC need not equal 0.5. Profit factor is undefined when there are no losses, including no-trade cases.', '']
    (output/'README.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-run', default='20261210T205200')
    parser.add_argument('--experiment-run', default='20261210T205225')
    parser.add_argument('--output-dir', type=Path, default=Path('research/intraday_history_180d_20261210/policy_diagnostics'))
    args=parser.parse_args()
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=False)
    artifacts={}
    sources=[]
    for history,run in [('60d',args.control_run),('180d',args.experiment_run)]:
        for path in sorted((Path('models/.monthly_retrain_staging')/run).glob('*.pkl')):
            a=joblib.load(path)  # Only artifacts created locally by our shadow runs.
            key=f"{a['symbol']}/{a['mode']}"
            artifacts[(history,key)]=a
            sources.append(str(path))
    if not artifacts:
        raise ValueError('No saved artifacts found')
    results=[]
    unavailable_cross_history=[]
    holdout=[]
    keys=sorted({key for _,key in artifacts})
    for key in keys:
        available=[h for h in ['60d','180d'] if (h,key) in artifacts]
        all_frames=[]; identities=[]
        for history in available:
            artifact=artifacts[(history,key)]
            evaluations={'xgb':artifact['walk_forward_evaluation'], **artifact['model_comparisons']}
            frames=align_predictions([prediction_frame(evaluations[f]) for f in FAMILIES])
            for family,frame in zip(FAMILIES,frames):
                identities.append((history,family)); all_frames.append(frame)
                results.append({'model':key,'history':history,'family':family,'scope':'within_history_common_families',
                    'first_timestamp':str(frame.index.min()),'last_timestamp':str(frame.index.max()),
                    **diagnose(frame,artifact['mode'])})
            for family,metrics in artifact['holdout_comparisons'].items():
                holdout.append({'model':key,'history':history,'family':family,'saved_metrics':metrics})
        if len(available)==2:
            common=all_frames[0].index
            for frame in all_frames[1:]:
                common=common.intersection(frame.index)
            if common.empty:
                unavailable_cross_history.append({'model':key,'reason':'No shared out-of-fold timestamps across history windows',
                    'windows':[{'history':h,'start':str(f.index.min()),'end':str(f.index.max())}
                               for (h,family),f in zip(identities,all_frames) if family=='xgb']})
                continue
            for (history,family),frame in zip(identities,align_predictions(all_frames)):
                results.append({'model':key,'history':history,'family':family,'scope':'common_histories_and_families',
                    'first_timestamp':str(frame.index.min()),'last_timestamp':str(frame.index.max()),
                    **diagnose(frame,artifacts[(history,key)]['mode'])})
    # Holdout timestamps are retained for XGBoost only. Align these across
    # histories without claiming the other families can be aligned this way.
    for key in keys:
        identities=[]; frames=[]
        for history in ['60d','180d']:
            if (history,key) not in artifacts:
                continue
            a=artifacts[(history,key)]
            records=[{**r, 'fold':0, 'baseline_probability':a['baseline_probability']}
                     for r in a['holdout_evaluation']['predictions']]
            frame=prediction_frame({'predictions':records,
                'folds':[{'fold':0,'threshold_eligible':a['threshold_optimization']['eligible']}]})
            identities.append(history); frames.append(frame)
            results.append({'model':key,'history':history,'family':'xgb','scope':'native_holdout_xgb_only',
                'first_timestamp':str(frame.index.min()),'last_timestamp':str(frame.index.max()),
                **diagnose(frame,a['mode'])})
        if len(frames)==2 and not frames[0].index.intersection(frames[1].index).empty:
            for history,frame in zip(identities,align_predictions(frames)):
                results.append({'model':key,'history':history,'family':'xgb','scope':'common_holdout_histories_xgb_only',
                    'first_timestamp':str(frame.index.min()),'last_timestamp':str(frame.index.max()),
                    **diagnose(frame,artifacts[(history,key)]['mode'])})
    manifest={'scope':'Historical exploratory diagnostics; no training, threshold retuning, promotion or broker calls.',
        'sources':sources,'source_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},'unavailable_cross_history':unavailable_cross_history,'notes':[
            'Predictions and fit-only baseline priors were saved out of fold. Joint event probability is scored separately from the gated decision score.',
            'Common-history analysis intersects timestamps across every available family/history. It validates labels, returns and endpoints and simulates a common restricted entry universe.',
            'Training windows, regime thresholds and family-specific fit-only feature selection can differ. This is a pipeline comparison, not an isolated estimator comparison.',
            'Common dates cannot remove prior research exposure; none of these are new independent holdouts.',
            'Session trade results assign globally non-overlapping trades to the entry session. Positions may finish in a later session.',
            'Returns are fixed-horizon research simulations at assumed round-trip costs, not portfolio execution replay.',
            'The eligibility-only counterfactual is a new post-hoc policy diagnostic, not validated performance.',
            'Only XGBoost holdout predictions were serialized. Other families have saved aggregate holdout metrics, so their holdout dates/session breakdown cannot be independently re-aligned here.'
        ],'results':results,'saved_holdout_aggregates':holdout}
    (output/'analysis.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    family_rows=[]; session_rows=[]
    for r in results:
        identity={k:r[k] for k in ['model','history','family','scope','first_timestamp','last_timestamp']}
        family_rows.append({**identity,**r['probability'],**r['cost_sensitivity']['10'],
            'gross_return':r['cost_sensitivity']['0']['net_return'],
            'net_return_20bps':r['cost_sensitivity']['20']['net_return'],
            'eligible_only_trades':r['eligible_tuning_only_counterfactual']['trades'],
            'eligible_only_net_return':r['eligible_tuning_only_counterfactual']['net_return']})
        for session,metrics in r['sessions'].items():
            session_rows.append({**identity,'session':session,**metrics})
    pd.DataFrame(family_rows).to_csv(output/'family_comparison.csv',index=False)
    pd.DataFrame(session_rows).to_csv(output/'session_diagnostics.csv',index=False)
    pd.DataFrame([{**{k:r[k] for k in ['model','history','family']}, **r['saved_metrics']}
                  for r in holdout]).to_csv(output/'holdout_family_aggregates.csv',index=False)
    write_report(manifest, output)
    print(f'Saved {len(results)} aligned comparisons to {output}')


if __name__=='__main__':
    main()
