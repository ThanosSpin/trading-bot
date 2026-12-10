#!/usr/bin/env python3
"""Reproduce and save the two next-day CatBoost policies for isolated shadow use."""
import hashlib,json
from pathlib import Path
import joblib,numpy as np,pandas as pd
from prepare_daily_research_panel import UNIVERSE,TARGETS
from evaluate_daily_broad_training import FEATURES,daily_frame,split_panel,WINDOWS
from evaluate_pooled_returns import new_estimator
from predictive_model.time_features import nyse


def main():
 out=Path('research/daily_broad_training_20261210/frozen_candidates');out.mkdir(exist_ok=False)
 root=out.parent;r=json.loads((root/'results.json').read_text())
 raw={s:pd.read_parquet(f'research/daily_panel_2016_20261209/{s}_daily.parquet') for s in UNIVERSE}
 schedule=nyse.schedule(start_date='2016-01-01',end_date='2026-12-31')
 data=pd.concat([daily_frame(raw[s],raw['SPY'],s,schedule,1) for s in UNIVERSE],ignore_index=True).sort_values(['timestamp','symbol'])
 fit,tune,test=split_panel(data,WINDOWS['historical_test'])
 original=pd.read_csv(root/'predictions.csv');original['timestamp']=pd.to_datetime(original.timestamp,utc=True)
 manifest={}
 for candidate in ['pooled_five_catboost','pooled_broad_catboost']:
  training=fit if '_broad_' in candidate else fit[fit.symbol.isin(TARGETS)]
  training=training.sort_values(['timestamp','symbol'])
  model=new_estimator('catboost');model.fit(training[list(FEATURES)],training.target)
  predicted=test[['timestamp','symbol']].copy();predicted['reproduced']=model.predict(test[list(FEATURES)])
  saved=original[original.candidate.eq(candidate)&original.horizon.eq(1)&original.window.eq('historical_test')]
  joined=predicted.merge(saved[['timestamp','symbol','prediction']],on=['timestamp','symbol'],validate='one_to_one')
  assert len(joined)==len(test)
  np.testing.assert_allclose(joined.reproduced,joined.prediction,rtol=0,atol=1e-12)
  q=next(x for x in r['qualifications'] if x['horizon']==1 and x['window']=='historical_test' and x['candidate']==candidate)
  artifact={'schema':'daily_return_research_v1','candidate':candidate,'model':model,'features':FEATURES,
     'tradable_symbols':TARGETS,'horizon_sessions':1,'entry_rule':'next regular open; exit same regular close',
     'decision_threshold':.0015,'score_kind':'expected_return','qualification':q['qualification'],
     'baseline_returns':training.groupby('symbol').target.mean().to_dict(),
     'fit_label_end':q['fit_label_end'],'tuning_label_end':q['tuning_label_end'],
     'shadow_only':True,'deployment_eligible':False,'prospective_start':'2026-12-11',
     'note':'Frozen historical-test weights reproduced exactly; no 2025-26 refit after selection. Paper adapter required; incompatible with production classifier artifacts.'}
  path=out/f'{candidate}.pkl';joblib.dump(artifact,path)
  manifest[candidate]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'predictions_reproduced':len(joined)}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('[FROZEN]',manifest)
if __name__=='__main__':main()
