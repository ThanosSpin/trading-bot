#!/usr/bin/env python3
"""Produce expected-return shadow forecasts. Never submit broker orders."""
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
import joblib,pandas as pd
from evaluate_daily_broad_training import daily_frame
from predictive_model.time_features import nyse


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--candidate',type=Path,required=True);p.add_argument('--asof',required=True)
 p.add_argument('--data-dir',type=Path,default=Path('research/daily_panel_2016_20261209'))
 p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 artifact=joblib.load(a.candidate)
 if artifact.get('schema')!='daily_return_research_v1' or artifact.get('shadow_only') is not True:raise ValueError('Expected isolated research candidate')
 asof=pd.Timestamp(a.asof).date();raw={}
 for symbol in artifact['tradable_symbols']:
  f=pd.read_parquet(a.data_dir/f'{symbol}_daily.parquet')
  raw[symbol]=f.loc[f.index.tz_convert('America/New_York').date<=asof]
 schedule=nyse.schedule(start_date=min(f.index.min().date() for f in raw.values()),end_date=asof+pd.Timedelta(days=20))
 generated=pd.Timestamp.now(tz='UTC');rows=[]
 for symbol in artifact['tradable_symbols']:
  f=daily_frame(raw[symbol],raw['SPY'],symbol,schedule,1,include_unlabelled=True)
  last=f.iloc[-1]
  if last.market_date!=str(asof):raise ValueError(f'Stale snapshot for {symbol}: {last.market_date}')
  if last.timestamp>generated:raise ValueError('Completed daily features are not yet available')
  forecast=float(artifact['model'].predict(last[list(artifact['features'])].to_frame().T.astype(float))[0])
  qualified=artifact['qualification'][symbol]['eligible']
  rows.append({'symbol':symbol,'expected_return':forecast,'expected_return_bps':forecast*10000,
    'tuning_qualified':qualified,'entry_eligible':bool(qualified and forecast>artifact['decision_threshold']),
    'feature_available':str(last.timestamp),'planned_entry':str(last.entry_timestamp),'planned_exit':str(last.label_end)})
 prospective=all(generated<=pd.Timestamp(r['planned_entry']) and generated>=pd.Timestamp(r['feature_available']) for r in rows) and asof>=pd.Timestamp(artifact['prospective_start']).date()-pd.Timedelta(days=1)
 ranked=sorted([r for r in rows if r['entry_eligible']],key=lambda r:r['expected_return'],reverse=True)[:2]
 result={'candidate':artifact['candidate'],'generated_at':str(generated),'asof':str(asof),
   'status':'prospective_shadow' if prospective else 'historical_preview_not_forward_evidence',
   'score_kind':'expected_return','daily_feed_availability_note':'Wait until 00:20 New York on the following calendar day for final daily OHLCV with the historical-feed delay.',
   'forecasts':rows,'hypothetical_top_two':[r['symbol'] for r in ranked],
   'orders_submitted':False,'deployment_eligible':False}
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with a.output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
