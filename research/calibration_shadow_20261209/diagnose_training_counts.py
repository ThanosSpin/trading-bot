import contextlib, io, json, hashlib
from pathlib import Path
import pandas as pd
import joblib
from predictive_model.policy_validation import prepare_binary_problem, purge_before, policy_window_boundaries, _fit_regime, _regime_mask
from predictive_model.model_evaluation import walk_forward_splits
from predictive_model.time_features import intraday_session_types
from config import MODEL_EVAL_WALK_FORWARD_FOLDS, MODEL_EVAL_GAP_BARS

root=Path.cwd()
result={'scope':'Offline sample diagnostics only; no estimator training or promotion. Cached inputs differ from PDF run.','cached_inputs':{},'cached_diagnostics':{},'original_run_successful_fold_counts':{}}
bench=pd.read_parquet('predictive_model/data_cache/SPY_60d_15m.parquet')
for symbol in ['NVDA','AAPL','SPY','ABBV','PLTR']:
 p=Path(f'predictive_model/data_cache/{symbol}_60d_15m.parquet')
 raw=pd.read_parquet(p)
 flat=(raw.High.gt(0)&raw.High.eq(raw.Low)&raw.Open.eq(raw.High)&raw.Close.eq(raw.High))
 sessions=intraday_session_types(raw.index)
 result['cached_inputs'][symbol]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':len(raw),'start':str(raw.index.min()),'end':str(raw.index.max()),'valid_flat_candles':{s:int((flat&sessions.eq(s)).sum()) for s in ['premarket','regular','after_hours']}}
 for mode in ['intraday_mr','intraday_mom']:
  label=f'{symbol}/{mode}'
  with contextlib.redirect_stdout(io.StringIO()):
   problem=prepare_binary_problem(raw,symbol,mode,True,bench)
  X=problem['X']; ends=problem['label_end']
  h=int(.8*len(X)); dev=purge_before(X.iloc[:h],ends,X.index[h])
  rows=[]
  for fold in walk_forward_splits(len(dev),MODEL_EVAL_WALK_FORWARD_FOLDS,max(MODEL_EVAL_GAP_BARS,4)):
   test=dev.iloc[fold['test_start']:fold['test_end']]
   development=purge_before(dev.iloc[:fold['train_end']],ends,test.index[0])
   row={'fold':fold['fold'],'development':len(development),'test':len(test)}
   try:
    c,t=policy_window_boundaries(development,mode,5)
    windows={'fit':purge_before(development.iloc[:c],ends,development.index[c]),'calibration':purge_before(development.iloc[c:t],ends,development.index[t]),'policy':development.iloc[t:]}
    regime=_fit_regime(windows['fit'],mode)
    row['before_routing']={k:len(v) for k,v in windows.items()}
    routed={k:v.loc[_regime_mask(v,regime,mode)] for k,v in windows.items()}
    row['after_routing']={k:len(v) for k,v in routed.items()}
    for key,target in [('direction',problem['direction']),('movement',problem['movement'])]:
     row[key+'_classes']={k:{str(a):int(b) for a,b in target.reindex(v.index).value_counts().items()} for k,v in routed.items()}
    issues=[]
    if min(row['after_routing'].values())<5: issues.append('Too few rows after purging/regime routing')
    for stage in ['direction','movement']:
     counts=row[stage+'_classes']
     if len(counts['fit'])<2 or len(counts['calibration'])<2 or min(counts['calibration'].values(),default=0)<5:
      issues.append('Insufficient calibration evidence: '+stage)
    row['issues']=issues
   except ValueError as exc: row['issues']=[str(exc)]
   rows.append(row)
  result['cached_diagnostics'][label]=rows
for p in sorted(Path('models/.monthly_retrain_staging/20261210T001041').glob('*intraday*.pkl')):
 a=joblib.load(p)
 result['original_run_successful_fold_counts'][p.stem]=[{k:f.get(k) for k in ['fold','train_samples','calibration_samples','policy_samples','test_rows_all_market_bars','direction_calibration_classes','movement_calibration_classes']} for f in a['walk_forward_evaluation']['folds']]
out=Path('research/calibration_shadow_20261209/sample_diagnostics.json')
out.write_text(json.dumps(result,indent=2)+'\n')
print('ABBV cached input:',result['cached_inputs']['ABBV'])
for label,rows in result['cached_diagnostics'].items():
 print(label,[(r['fold'],r.get('after_routing'),r['issues']) for r in rows])
print('Saved',out)
