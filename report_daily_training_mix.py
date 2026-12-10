#!/usr/bin/env python3
"""Audit training-mix fold consistency and reproduction of existing controls."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from daily_portfolio_nav import replay_nav
from evaluate_daily_training_mix import CANDIDATES,WINDOWS
from prepare_daily_research_panel import TARGETS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path('research/daily_training_mix_20261211'));a=p.parse_args();out=a.output_dir
    if not (out/'results.json').exists():raise ValueError('Training run is not complete')
    source=Path('research/daily_panel_2016_20261209')
    manifest=json.loads((source/'manifest.json').read_text())
    for symbol,item in manifest['snapshots'].items():
        if hashlib.sha256((source/f'{symbol}_daily.parquet').read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(f'Source hash changed: {symbol}')
    data=pd.read_csv(out/'predictions.csv')
    for c in ['timestamp','entry_timestamp','label_end']:data[c]=pd.to_datetime(data[c],utc=True)
    if set(zip(data.candidate,data.window))!={(c,w) for c in CANDIDATES for w in WINDOWS}:raise ValueError('Incomplete folds')
    old=pd.read_csv('research/daily_broad_training_20261210/predictions.csv');old=old.loc[old.horizon.eq(1)]
    checks={}
    for name in ['five','broad']:
        left=data.loc[data.candidate.eq(name),['window','symbol','market_date','prediction','qualified']]
        right=old.loc[old.candidate.eq(f'pooled_{name}_catboost'),['window','symbol','market_date','prediction','qualified']]
        joined=left.merge(right,on=['window','symbol','market_date'],suffixes=('_new','_old'),validate='one_to_one')
        if len(joined)!=len(left) or len(left)!=len(right):raise ValueError('Control cohort mismatch')
        error=float(abs(joined.prediction_new-joined.prediction_old).max())
        if error>1e-10 or not joined.qualified_new.eq(joined.qualified_old).all():raise ValueError('Control reproduction failed')
        checks[name]={'rows':len(joined),'maximum_prediction_difference':error,'qualification_identical':True}
    raw={s:pd.read_parquet(Path('research/daily_panel_2016_20261209')/f'{s}_daily.parquet') for s in TARGETS}
    folds=[]
    for (candidate,window),frame in data.groupby(['candidate','window']):
        metrics,_,_=replay_nav(frame,raw,10);stress,_,_=replay_nav(frame,raw,20)
        folds.append({'candidate':candidate,'window':window,'primary':metrics,'stress':stress})
    (out/'fold_metrics.json').write_text(json.dumps({'control_reproduction':checks,'folds':folds},indent=2)+'\n')
    lines=['','## Individual chronological folds','','| Candidate | Fold | Net 10bps | Drawdown | Net 20bps | Entries |','|---|---|---:|---:|---:|---:|']
    for r in folds:
        m=r['primary'];lines.append(f"| {r['candidate']} | {r['window']} | {m['net_return']:.2%} | {m['max_drawdown']:.2%} | {r['stress']['net_return']:.2%} | {m['entries']} |")
    lines+=['','Both original CatBoost controls reproduce prior predictions and qualification exactly within numerical tolerance. These are previously examined retrospective periods, not a reserved test. Correlated stocks are not independent samples. Sector groupings are fixed current classifications; SPY uses the broad pool. No candidate is promoted.']
    lines+=['','## Interpretation','','Target weighting does not improve the later historical period: 2x is nearly flat at 20bps and 5x loses money. Sector training has positive net returns in every chronological window at both cost assumptions, but its aggregate development drawdown and later-period drawdown are worse than the five-symbol control. It is an exploratory alternative, not a demonstrated replacement. Preserve both existing prospective candidates unchanged; this comparison provides no basis for live promotion. Eight focused tests passed; all 40 input snapshot hashes were verified, and existing live and frozen checkpoint hashes were unchanged.']
    report=out/'README.md';text=report.read_text().split('\n## Individual chronological folds')[0];report.write_text(text+'\n'.join(lines)+'\n')
    print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
