#!/usr/bin/env python3
"""Download a fixed broader daily training panel; market-data reads only."""
import argparse,functools,hashlib,json,os
from pathlib import Path
import pandas as pd
UNIVERSE=('NVDA','AAPL','SPY','ABBV','PLTR','MSFT','AMZN','GOOGL','META','AVGO','AMD','ORCL','ADBE','CRM','INTC','CSCO','QCOM','TXN','MU','AMAT','JPM','BAC','GS','MS','V','MA','UNH','JNJ','MRK','PFE','LLY','XOM','CVX','CAT','DE','HON','COST','WMT','PG','KO')
TARGETS=('NVDA','AAPL','SPY','ABBV','PLTR')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path('research/daily_panel_2016_20261209'));p.add_argument('--end-date',default='2026-12-10',help='Exclusive New York date; incomplete/current bars are removed');a=p.parse_args()
 a.output_dir.mkdir(parents=True,exist_ok=False)
 manifest={'status':'incomplete','universe':UNIVERSE,'tradable_symbols':TARGETS,
  'start':'2016-01-01T05:00:00Z','end_exclusive':'2026-12-10T05:00:00Z','feed':'sip','adjustment':'all',
  'universe_limitation':'Fixed current research training universe; retrospectively selected surviving names. Not a point-in-time stock-selection universe. No historical performance certification.',
  'future_validation_start':'2026-12-11','future_validation_note':'Prospective start only; future data cannot be backtested today. Historical 2025-2026 outcomes remain retrospective.', 'snapshots':{}}
 def save(): (a.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 end=pd.Timestamp(a.end_date).tz_localize('America/New_York').tz_convert('UTC')
 manifest['end_exclusive']=end.isoformat()
 now=pd.Timestamp.now(tz='UTC');request_end=min(end-pd.Timedelta(nanoseconds=1),now-pd.Timedelta(minutes=20))
 from predictive_model.time_features import nyse
 schedule=nyse.schedule(start_date='2016-01-01',end_date=a.end_date)
 close_by_date={str(d.date()):pd.Timestamp(row.market_close) for d,row in schedule.iterrows()}
 save();os.environ['APCA_RETRY_MAX']='0'
 from broker import get_trading_api
 api=get_trading_api();api._session.request=functools.partial(api._session.request,timeout=30)
 for symbol in UNIVERSE:
  print('[DOWNLOAD]',symbol,flush=True)
  try:
   bars=api.get_bars_iter(symbol,'1Day',start=manifest['start'],end=request_end.isoformat(),adjustment='all',feed='sip',limit=None)
   frame=pd.DataFrame([{'timestamp':b.t,'Open':b.o,'High':b.h,'Low':b.l,'Close':b.c,'Volume':b.v,'TradeCount':b.n,'VWAP':b.vw} for b in bars])
   if frame.empty: raise ValueError('No bars')
   frame.index=pd.to_datetime(frame.pop('timestamp'),utc=True);frame=frame.sort_index()
   dates=frame.index.tz_convert('America/New_York').date
   complete=[str(d)<a.end_date and str(d) in close_by_date and (pd.Timestamp(str(d)).tz_localize('America/New_York')+pd.DateOffset(days=1)+pd.Timedelta(minutes=20)).tz_convert('UTC')<=now for d in dates]
   frame=frame.loc[complete]
   if frame.empty:raise ValueError('No completed daily sessions')
   if not frame.index.is_unique or frame[['Open','High','Low','Close']].le(0).any().any():raise ValueError('Invalid bars')
   path=a.output_dir/f'{symbol}_daily.parquet';frame.to_parquet(path)
   manifest['snapshots'][symbol]={'status':'ok','rows':len(frame),'start':str(frame.index.min()),'end':str(frame.index.max()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
  except Exception as exc:manifest['snapshots'][symbol]={'status':'failed','type':type(exc).__name__,'message':str(exc)[:600]}
  save()
 manifest['status']='complete' if all(v['status']=='ok' for v in manifest['snapshots'].values()) else 'failed';save()
 print('[DONE]',manifest['status'],flush=True)
if __name__=='__main__':main()
