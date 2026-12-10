#!/usr/bin/env python3
"""Replay a fixed qualification guard on trusted saved shadow predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-run',default='20261210T205200')
    parser.add_argument('--experiment-run',default='20261210T205225')
    parser.add_argument('--output-dir',type=Path,
        default=Path('research/intraday_history_180d_20261210/qualified_threshold_test'))
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    active=root/'models'
    def hashes():
        return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in active.glob('*.pkl')}
    before=hashes()
    subprocess.run([sys.executable,str(root/'analyze_saved_model_policies.py'),
        '--control-run',args.control_run,'--experiment-run',args.experiment_run,
        '--output-dir',str(args.output_dir)],check=True,cwd=root)
    output=args.output_dir if args.output_dir.is_absolute() else root/args.output_dir
    analysis=json.loads((output/'analysis.json').read_text())
    comparisons=[]; session_rows=[]
    for result in analysis['results']:
        identity={k:result[k] for k in ['model','history','family','scope','first_timestamp','last_timestamp']}
        native=result['cost_sensitivity']['10']
        guarded=result['qualified_cost_sensitivity']['10']
        if guarded['entries_from_ineligible_tuning']:
            raise AssertionError('Guard admitted an unqualified entry')
        comparisons.append({**identity,'samples':result['probability']['samples'],
            'native_trades':native['trades'],'qualified_trades':guarded['trades'],
            'native_return':native['net_return'],'qualified_return':guarded['net_return'],
            'return_difference':guarded['net_return']-native['net_return'],
            'native_ineligible_entries':native['entries_from_ineligible_tuning'],
            'qualified_drawdown':guarded['max_drawdown'],
            'qualified_return_0bps':result['qualified_cost_sensitivity']['0']['net_return'],
            'qualified_return_20bps':result['qualified_cost_sensitivity']['20']['net_return']})
        for session,g in result['qualified_sessions'].items():
            n=result['sessions'][session]
            session_rows.append({**identity,'session':session,'native_trades':n['trades'],
                'qualified_trades':g['trades'],'native_return':n['net_return'],
                'qualified_return':g['net_return'],'qualified_ineligible_entries':g['entries_from_ineligible_tuning']})
    unchanged=before==hashes()
    if not unchanged:
        raise AssertionError('Active model artifacts changed during replay')
    frame=pd.DataFrame(comparisons)
    frame.to_csv(output/'qualification_comparison.csv',index=False)
    pd.DataFrame(session_rows).to_csv(output/'qualification_sessions.csv',index=False)
    summary={'rule':'Enter only when the frozen decision threshold is reached AND preceding tuning-window eligible is explicitly true.',
        'thresholds_retuned':False,'models_refitted':False,'active_models_unchanged':unchanged,
        'active_model_count':len(before),'comparisons':comparisons,
        'limitation':'Post-hoc historical policy experiment; no new independent validation. No live or monthly defaults changed. Non-XGBoost final holdout qualification metadata and predictions were not retained, so their guarded holdout results are unavailable.'}
    (output/'qualification_results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (output/'README.md').rename(output/'family_audit.md')
    def pct(x):return f'{100*x:+.2f}%'
    selected=frame[(frame.history=='180d') & (frame.scope=='within_history_common_families') & frame.model.str.contains('/intraday')]
    lines=['# Qualified-threshold shadow replay','',
        'The candidate rule refuses entry if the preceding tuning window did not produce an eligible threshold. Scores and thresholds are frozen. Missing or malformed qualification metadata also refuses entry. Qualification does not depend on evaluation outcomes.','',
        'This is an opt-in research rule. It has not been enabled in live inference or monthly retraining defaults. No models were fitted and no market data was downloaded.','',
        'The replay compares identical prediction rows. It re-simulates position occupancy after removing unqualified entry signals, so an earlier blocked trade can free capacity for a later qualified trade. Session results attribute globally simulated entries to their entry session. They are not independent session-only strategies.','',
        '## 180-day intraday out-of-fold comparison','',
        'All returns assume 10 basis points per round-trip entry. Models with zero trades do not demonstrate a profitable edge. Each row is a separate research policy; returns must not be added as a portfolio return.','',
        '| Model | Family | Original trades | Qualified trades | Original return | Qualified return | Qualified return at 20 bps |',
        '|---|---|---:|---:|---:|---:|---:|']
    for _,r in selected.iterrows():
        lines.append(f"| {r.model} | {r.family} | {r.native_trades} | {r.qualified_trades} | {pct(r.native_return)} | {pct(r.qualified_return)} | {pct(r.qualified_return_20bps)} |")
    lines+=['','## XGBoost saved holdout comparison (180 days)','',
        'Only XGBoost final holdout predictions and threshold qualification metadata were retained. No guarded holdout claims are made for other families.','',
        '| Model | Original trades | Qualified trades | Original return | Qualified return |',
        '|---|---:|---:|---:|---:|']
    held=frame[(frame.history=='180d') & (frame.scope=='native_holdout_xgb_only')]
    for _,r in held.iterrows():
        lines.append(f"| {r.model} | {r.native_trades} | {r.qualified_trades} | {pct(r.native_return)} | {pct(r.qualified_return)} |")
    lines+=['','## Interpretation','',
        'The guard enforces the meaning of threshold qualification; it is not guaranteed to improve returns. Removing an unqualified historical trade may remove a winner or a loser. Forecast quality is unchanged. An absence of trades is an abstention result, not evidence that the underlying forecasts improved.','',
        'The 180-day AAPL momentum logistic policy has a small positive out-of-fold guarded return on few trades, but its saved final holdout probabilities were worse than baseline and its guarded holdout cannot be reconstructed. This does not justify selecting or promoting that family.','',
        'Previously inspected historical data remains research data. The 60-day and 180-day intraday out-of-fold dates do not overlap; this replay compares original and guarded policies within each history. Available matched-date XGBoost holdout diagnostics are separately identified by scope in the CSV.','',
        'Next: keep promotion gates intact. Before any operational adoption, persist this explicit abstention decision with the artifact and verify the full paper execution path on new forward observations. No live change or promotion is justified by this replay.','',
        '## Verification and files','',
        f'All {len(before)} active artifact hashes remained unchanged. No guarded entry originated from unqualified tuning. Unit tests cover missing/malformed eligibility, preserved probabilities and qualified entries, walk-forward aggregation, and occupancy across session boundaries.','',
        '- qualification_comparison.csv: all histories, families and available holdout comparisons; 0/10/20-bps results.',
        '- qualification_sessions.csv: original versus guarded trades and returns by entry session.',
        '- qualification_results.json: frozen rule and replay results.',
        '- analysis.json: complete probability metrics, source hashes and 0/5/10/20-bps policy results.',
        '- family_audit.md: accompanying model-family audit.','']
    (output/'README.md').write_text('\n'.join(lines))
    print(selected[['model','family','native_trades','qualified_trades','native_return','qualified_return']].to_string(index=False))
    print('Active artifacts unchanged:',len(before))


if __name__=='__main__':
    main()
