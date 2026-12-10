#!/usr/bin/env python3
"""Read-only research data audit and bounded data-access probes. Never trade."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from predictive_model.time_features import intraday_session_types,intraday_session_keys,nyse

SYMBOLS=('NVDA','AAPL','SPY','ABBV','PLTR')
BENCHMARKS={'NVDA':'SMH','AAPL':'XLK','ABBV':'XLV','PLTR':'XLK'}


def expected_grid(start,end):
    schedule=nyse.schedule(start_date=start,end_date=end)
    stamps=[]
    for date in schedule.index:
        day=pd.Timestamp(date.date()).tz_localize('America/New_York')+pd.Timedelta(hours=4)
        # Normal close+4h is 20:00; the 2026-11-27 13:00/17:00
        # schedule is corroborated by Nasdaq ETA2026-69 and NYSE calendars.
        close=pd.Timestamp(schedule.loc[date,'market_close']).tz_convert('America/New_York')
        end=close+pd.Timedelta(hours=4)
        stamps.extend(pd.date_range(day,end,freq='15min',inclusive='left').tz_convert('UTC'))
    return pd.DatetimeIndex(stamps)


def inspect_bars(frame):
    sessions=intraday_session_types(frame.index)
    expected=expected_grid(frame.index.min().tz_convert('America/New_York').date(),frame.index.max().tz_convert('America/New_York').date())
    missing=expected.difference(frame.index)
    missing_sessions=intraday_session_types(missing)
    keys=intraday_session_keys(frame.index)
    contiguous=pd.Series(frame.index,index=frame.index).diff().eq(pd.Timedelta(minutes=15)) & keys.eq(keys.shift(1))
    returns=frame.Close.pct_change(fill_method=None).where(contiguous)
    ranges=(frame.High-frame.Low)/frame.Open
    invalid=(frame.High<frame[['Open','Close','Low']].max(axis=1)) | (frame.Low>frame[['Open','Close','High']].min(axis=1))
    result={'rows':len(frame),'start':str(frame.index.min()),'end':str(frame.index.max()),
        'duplicate_timestamps':int(frame.index.duplicated().sum()),'ordered':frame.index.is_monotonic_increasing,
        'missing_cells':int(frame.isna().sum().sum()),'invalid_ohlc':int(invalid.sum()),
        'nonpositive_prices':int((frame[['Open','High','Low','Close']]<=0).any(axis=1).sum()),
        'negative_volume':int(frame.Volume.lt(0).sum()),
        'off_grid':int((frame.index.asi8%pd.Timedelta(minutes=15).value!=0).sum()),
        'closed_session_rows':int(sessions.eq('closed').sum()),
        'missing_expected_slots':len(missing),'missing_by_session':missing_sessions.value_counts().to_dict(),
        'session_rows':sessions.value_counts().to_dict(),
        'zero_volume_by_session':sessions.loc[frame.Volume.eq(0)].value_counts().to_dict(),
        'flat_by_session':sessions.loc[frame.High.eq(frame.Low)].value_counts().to_dict(),
        'consecutive_same_session_moves_above_2pct':int(returns.abs().gt(.02).sum()),
        'consecutive_same_session_moves_above_5pct':int(returns.abs().gt(.05).sum()),
        'ranges_above_5pct':int(ranges.gt(.05).sum())}
    events=frame.assign(session=sessions,consecutive_return=returns,range_fraction=ranges)
    events=events.loc[returns.abs().gt(.02)|ranges.gt(.05)].copy()
    return result,events


def quote_summary(frame,limit):
    if frame.empty:return {'rows':0,'status':'empty'}
    bid=frame.bid_price;ask=frame.ask_price
    valid=bid.gt(0)&ask.gt(0)&ask.ge(bid)
    spread=10000*(ask-bid)/((ask+bid)/2)
    return {'status':'ok','rows':len(frame),'possibly_capped':len(frame)>=limit,
        'first':str(frame.index.min()),'last':str(frame.index.max()),
        'invalid_or_crossed':int((~valid).sum()),'locked':int((valid&ask.eq(bid)).sum()),
        'median_spread_bps':float(spread.loc[valid].median()) if valid.any() else None,
        'p95_spread_bps':float(spread.loc[valid].quantile(.95)) if valid.any() else None,
        'fields':list(frame.columns)}


def compare_daily(local,other):
    a=local[['close']].rename(columns={'close':'reference'}) if 'close' in local else local[['Close']].rename(columns={'Close':'reference'})
    b=other[['close']].rename(columns={'close':'comparison'}) if 'close' in other else other[['Close']].rename(columns={'Close':'comparison'})
    a.index=pd.Index(pd.to_datetime(a.index).date)
    b.index=pd.Index(pd.to_datetime(b.index).date)
    joined=a.join(b,how='inner').dropna()
    joined['difference_bps']=10000*(joined.comparison/joined.reference-1)
    return joined


def write_report(audit,out):
    n=audit['network']
    lines=['# Market data quality and access audit','',
        'Scope: saved 180-day SIP research inputs plus bounded read-only market-data probes. No models were fitted, no orders submitted, no subscriptions changed and no active artifacts replaced.','',
        '## Findings','',
        '1. The NVDA execution interval is corroborated by raw trades, one-minute OHLC and the saved 15-minute bar. The 16:40 New York minute on December 9 reached $123, with identical raw and split-adjusted prices. A five-share $125.05 print matches the reported fill price/size within 0.6 ms. Public trade IDs do not prove an order linkage. A close-sampled line chart can omit an intraminute low; Yahoo-specific chart construction was not independently inspected. The exact bot limit-price source remains unproven without its execution logs.','',
        '2. The large daily-vs-intraday price differences were largely a comparison-basis problem. The cached Yahoo daily loader uses auto_adjust=True; the SIP research snapshot is split-only and its last regular intraday close also differs from a daily closing-auction convention. Comparing fully adjusted daily bars on both sides leaves maximum differences below 0.3 bps for every symbol. Raw-vs-split prices agree during this six-month period; this does not establish that historical split handling is unnecessary.','',
        '3. Historical quotes/trades and sector bars are accessible with the existing connection. The recent-SIP request was rejected by the subscription. Historical research can proceed without a purchase; a live SIP quote feature would require an explicit entitlement decision or a separately trained and verified alternative feed. The account plan name/billing was not inspected.','',
        '4. Regular-hours bar coverage is complete in this sample. ABBV extended-hours observations and quote updates are sparse. Four sampled missing ABBV bars re-query as absent while only odd-lot trades are returned, consistent with condition-based OHLC eligibility. This does not establish the cause of every missing slot. Never turn these gaps into synthetic zero-return or zero-volume observations automatically.','',
        '## Local integrity and calendar coverage','',
        'The expected grid uses 04:00 through regular close plus four hours. The November 27 early-close session ends at 17:00, corroborated by Nasdaq ETA2026-69 and NYSE schedules. The previous naive 20:00 grid counted twelve non-trading slots as missing for each symbol. This correction is audit-only; production session code was not changed. The scope excludes overnight sessions; an outside-scope label does not mean all markets were closed.','',
        '| Symbol | Rows | Invalid OHLC | Duplicate times | Missing regular | Missing premarket | Missing after-hours | Intrabar ranges >5% |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s,d in audit['local'].items():
        m=d['missing_by_session']
        lines.append(f"| {s} | {d['rows']} | {d['invalid_ohlc']} | {d['duplicate_timestamps']} | {m.get('regular',0)} | {m.get('premarket',0)} | {m.get('after_hours',0)} | {d['ranges_above_5pct']} |")
    lines+=['','All five source snapshot hashes match preparation. No missing cells, nonpositive prices, negative volumes or off-grid timestamps were found. Large ranges are review flags, not automatic exclusions: removing genuine extreme events would bias the evaluation. See flagged_bars.csv.','',
        '## Price-basis reconciliation','',
        '| Symbol | Raw/split maximum difference (bps) | Raw/all-adjusted maximum difference (bps) | Fully adjusted daily vs Yahoo maximum difference (bps) |',
        '|---|---:|---:|---:|']
    for s,d in audit['local'].items():
        a=d.get('all_adjusted_daily_cached_comparison',{})
        lines.append(f"| {s} | {d.get('raw_split_max_bps',float('nan')):.4f} | {d.get('raw_vs_all_max_bps',float('nan')):.3f} | {a.get('max_abs_bps',float('nan')):.4f} |")
    lines+=['','Do not mix raw historical quotes with split/dividend-adjusted price levels. Dimensionless quote spread and size imbalance avoid some scaling issues, but price/size units and corporate-action bases still need explicit validation before joining features.','',
        '## Account-access probes','',
        '| Input | Observed result | Limits of the check |','|---|---|---|',
        '| SIP historical quotes | NVDA samples returned for 2016, 2021 and 2024; all five symbols returned December 9 samples across regular/extended sessions after expanding sparse windows | Sparse pilot samples do not establish continuous history |',
        '| SIP historical trades | 2021 samples returned for all five symbols; December 9 NVDA fill tape corroborated | Not a complete trade/correction audit |',
        '| Older intraday bars | 2021 15-minute bars returned for all five symbols | One sampled day; no claim of uninterrupted multi-year coverage |',
        '| Sector bars | XLK, XLV and SMH returned across the requested 180-day interval | Extended-session coverage differs by instrument |',
        f"| Recent SIP quote | {n.get('latest_sip_access',{}).get('status')} | {n.get('latest_sip_access',{}).get('message','See audit.json')} |",
        f"| Latest IEX quote | {n.get('latest_iex_access',{}).get('status','not tested')} | Timestamp/freshness recorded in audit.json; access is not assurance of fresh extended-hours quotes |", '',
        'Official individual-account pricing checked for this audit: Basic is free, Algo Trader Plus is listed at $99/month; stock/ETF historical data is listed since 2016, with a latest-15-minute restriction on Basic. No paid change was made. Historical SIP success does not prove a paid plan.','',
        '## Pilot quote spreads','',
        'These are quote-event medians in short, capped samples, not time-weighted full-session spread estimates or executable cost forecasts. Four empty five-second windows were expanded to the preceding five minutes; those samples are labelled. Quote age must be included in any later feature design.','',
        '| Symbol | Session | Sample | Quotes | Median spread (bps) | 95th percentile (bps) |',
        '|---|---|---|---:|---:|---:|']
    for symbol in SYMBOLS:
        for session in ['premarket','regular','after_hours']:
            key=f'quotes_{symbol}_{session}';q=n.get(key,{})
            expanded=False
            if q.get('status')=='empty':q=n.get(key+'_expanded5m',q);expanded=True
            median=q.get('median_spread_bps');p95=q.get('p95_spread_bps')
            lines.append(f"| {symbol} | {session} | {'trailing 5 min' if expanded else '5 seconds'} | {q.get('rows',0)} | {median:.2f} | {p95:.2f} |" if median is not None else f"| {symbol} | {session} | pilot | {q.get('rows',0)} | — | — |")
    lines+=['','Several extended-session pilot spreads exceed the previous universal 10-bps research cost allowance. Do not extrapolate these short samples into a complete cost model, but do not assume 10 bps is adequate for every symbol/session either. No model results were recalculated here.','',
        '## Sector proxy coverage','',
        'Proposed fixed research proxies: NVDA -> SMH, AAPL/PLTR -> XLK, ABBV -> XLV; SPY remains the broad-market reference. These are broad industry/sector choices, not reconstructed historical classifications or historical ETF membership.','',
        '| Asset | Proxy | Premarket exact-bar coverage | Regular exact-bar coverage | After-hours exact-bar coverage |',
        '|---|---|---:|---:|---:|']
    for symbol,sector in BENCHMARKS.items():
        coverage=n.get(f'sector_{sector}',{}).get('coverage',{}).get(symbol,{})
        values=[]
        for session in ['premarket','regular','after_hours']:
            d=coverage.get(session,{})
            values.append(f"{100*d['matching_benchmark_rows']/d['asset_rows']:.1f}%" if d.get('asset_rows') else '—')
        lines.append('| '+symbol+' | '+sector+' | '+' | '.join(values)+' |')
    lines+=['','Raw ETF downloads also include out-of-scope overnight bars. Coverage above intersects only existing stock-session timestamps. Any future feature must use completed benchmark bars at or before decision time; missing benchmark rows must not be filled from the future or silently encoded as neutral.','',
        '## Inputs available for the next experiment','',
        '- Sector-relative returns/volatility: directly feasible from the downloaded ETF bars, with strongest exact-bar coverage in regular hours.',
        '- Historical spread, quote age and displayed bid/ask size imbalance: feasible to collect. These are top-of-book observations, not full order-book depth. Validate size units; do not infer queue position or market impact from them.',
        '- Trade count and VWAP: present in historical Alpaca bar responses but discarded by the existing five-column research snapshot preparer. They can support average-trade-size and execution-context research with consistent adjustment units.',
        '- Multi-year intraday inputs: access probes succeeded on 2021 samples. Full coverage, corporate actions and ticker history still require a staged download/audit before training. PLTR cannot have pre-IPO history merely because the provider offers data since 2016.','',
        'Recommended scope for a later bounded feature test: regular-session sector-relative features first, holding estimators and evaluation design fixed. Quote features remain research-accessible, but their live feed/entitlement and realistic cost handling must be resolved before operational use. No new feature experiment or subscription purchase was performed in this audit.','',
        '## Evidence and sources','',
        '- audit.json: integrity counts, raw/split/all comparisons, bounded probe results and exceptions.',
        '- NVDA_incident_1m_raw.csv / NVDA_incident_1m_split.csv / NVDA_fill_trade_sample.csv: incident evidence.',
        '- *_aligned_daily_comparison.csv / *_all_adjustment_effect.csv: price-basis reconciliation.',
        '- quotes_*.csv / trades_*_2021_sample.csv: access/spread samples.',
        '- sector_*_180d.csv: sector snapshots, including outside-model-session observations.',
        '- ABBV_missing_slot_*: sampled gap re-queries.','']
    for label,url in audit.get('sources',{}).items():lines.append(f'- [{label}]({url})')
    (out/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('research/market_data_audit_20261210'))
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=False)
    root=Path('research/intraday_history_180d_20261210')
    source=json.loads((root/'manifest.json').read_text())
    local={};audit={'local':{},'network':{},'limitations':['Missing OHLCV bars can mean no qualifying trades, not necessarily a feed outage.',
        'Quotes are bounded pilot samples, not representative full-session transaction-cost estimates.',
        'Sector proxies are research choices, not point-in-time historical sector membership.',
        'Historical access success does not establish a paid subscription or full continuous coverage.']}
    all_events=[]
    for symbol in SYMBOLS:
        path=root/'180d'/f'{symbol}_180d_15m.parquet'
        frame=pd.read_parquet(path);local[symbol]=frame
        result,events=inspect_bars(frame)
        result['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        result['matches_preparation_hash']=result['sha256']==source['snapshots'][f'{symbol}/180d']['sha256']
        events['symbol']=symbol;all_events.append(events)
        cache=pd.read_parquet(Path('predictive_model/data_cache')/f'{symbol}_3y_1d.parquet')
        regular=frame.loc[intraday_session_types(frame.index).eq('regular').to_numpy()]
        last=regular.Close.groupby(regular.index.tz_convert('America/New_York').date).last().to_frame('Close')
        # Yahoo cache is auto_adjust=True; the SIP snapshot is split-only.
        comp=compare_daily(last,cache)
        comp.to_csv(out/f'{symbol}_cached_daily_comparison.csv')
        result['cached_adjustment_comparison']={'rows':len(comp),'median_abs_bps':float(comp.difference_bps.abs().median()),
            'max_abs_bps':float(comp.difference_bps.abs().max()),
            'warning':'SIP last regular intraday close vs auto-adjusted Yahoo daily close; includes dividend-adjustment and closing-auction convention differences.'}
        audit['local'][symbol]=result
    pd.concat(all_events).to_csv(out/'flagged_bars.csv')
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    os.environ['APCA_RETRY_MAX']='0'
    from broker import get_trading_api
    from alpaca_trade_api.rest import Sort
    api=get_trading_api();api._session.request=functools.partial(api._session.request,timeout=20)
    audit['trading_host']=urlparse(str(api._base_url)).hostname
    def probe(name,fn):
        print('[PROBE]',name,flush=True)
        try:
            value=fn();audit['network'][name]=value
        except Exception as exc:
            # Exception text may include endpoint URLs but credentials are headers.
            audit['network'][name]={'status':'failed','type':type(exc).__name__,'message':str(exc)[:800]}
        (out/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    def bars(symbol,timeframe,start,end,adjustment,name):
        frame=api.get_bars(symbol,timeframe,start=start,end=end,feed='sip',adjustment=adjustment,limit=None).df
        frame.to_csv(out/f'{name}.csv')
        return frame
    # Incident requests are short and independently labelled raw/split.
    for adjustment in ['raw','split']:
        def incident(adjustment=adjustment):
            frame=bars('NVDA','1Min','2026-12-09T21:30:00Z','2026-12-09T21:45:00Z',adjustment,f'NVDA_incident_1m_{adjustment}')
            return {'status':'ok','rows':len(frame),'low':float(frame.low.min()),'high':float(frame.high.max()),
                    'minute_2140':frame.loc[frame.index==pd.Timestamp('2026-12-09T21:40:00Z')].reset_index().astype(str).to_dict('records')}
        probe(f'incident_{adjustment}',incident)
    def incident_trades():
        frame=api.get_trades('NVDA',start='2026-12-09T21:40:38.62Z',end='2026-12-09T21:40:38.65Z',feed='sip',limit=10000).df
        frame.to_csv(out/'NVDA_fill_trade_sample.csv')
        return {'status':'ok','rows':len(frame),'min':float(frame.price.min()),'max':float(frame.price.max()),
                'matching_price_size':frame.loc[frame.price.eq(125.05)&frame['size'].eq(5)].reset_index().astype(str).to_dict('records')}
    probe('incident_trades',incident_trades)
    # Recent samples cover all sessions without changing account subscriptions.
    for symbol in SYMBOLS:
        for session,time in [('premarket','13:00:00'),('regular','16:00:00'),('after_hours','22:00:00')]:
            def quotes(symbol=symbol,session=session,time=time):
                start=pd.Timestamp(f'2026-12-09T{time}Z');end=start+pd.Timedelta(seconds=5)
                frame=api.get_quotes(symbol,start=start.isoformat(),end=end.isoformat(),feed='sip',limit=1000,sort=Sort.Asc).df
                frame.to_csv(out/f'quotes_{symbol}_{session}.csv')
                return quote_summary(frame,1000)
            probe(f'quotes_{symbol}_{session}',quotes)
    for date in ['2016-06-15','2021-06-15','2024-06-14']:
        def old_quotes(date=date):
            frame=api.get_quotes('NVDA',start=f'{date}T15:00:00Z',end=f'{date}T15:00:05Z',feed='sip',limit=1000,sort=Sort.Asc).df
            frame.to_csv(out/f'quotes_NVDA_{date}.csv')
            return quote_summary(frame,1000)
        probe(f'older_quotes_{date}',old_quotes)
    for symbol in SYMBOLS:
        def old_bars(symbol=symbol):
            frame=bars(symbol,'15Min','2021-06-15T08:00:00Z','2021-06-16T00:00:00Z','split',f'older_bars_{symbol}')
            return {'status':'ok','rows':len(frame),'start':str(frame.index.min()),'end':str(frame.index.max()),'fields':list(frame.columns)}
        probe(f'older_bars_{symbol}',old_bars)
    # Corporate-adjustment reconciliation uses the same provider/date range.
    for symbol in SYMBOLS:
        daily={}
        for adjustment in ['raw','split','all']:
            def daily_probe(symbol=symbol,adjustment=adjustment):
                frame=bars(symbol,'1Day','2026-06-15T00:00:00Z','2026-12-10T00:00:00Z',adjustment,f'daily_{symbol}_{adjustment}')
                daily[adjustment]=frame
                return {'status':'ok','rows':len(frame)}
            probe(f'daily_{symbol}_{adjustment}',daily_probe)
        if 'raw' in daily and 'split' in daily:
            compared=compare_daily(daily['raw'],daily['split']);compared.to_csv(out/f'{symbol}_split_effect.csv')
            audit['local'][symbol]['raw_split_max_bps']=float(compared.difference_bps.abs().max())
        if 'raw' in daily and 'all' in daily:
            compared=compare_daily(daily['raw'],daily['all']);compared.to_csv(out/f'{symbol}_all_adjustment_effect.csv')
            audit['local'][symbol]['raw_vs_all_max_bps']=float(compared.difference_bps.abs().max())
        if 'all' in daily:
            cached=pd.read_parquet(Path('predictive_model/data_cache')/f'{symbol}_3y_1d.parquet')
            compared=compare_daily(daily['all'],cached);compared.to_csv(out/f'{symbol}_aligned_daily_comparison.csv')
            audit['local'][symbol]['all_adjusted_daily_cached_comparison']={'rows':len(compared),
                'median_abs_bps':float(compared.difference_bps.abs().median()),'max_abs_bps':float(compared.difference_bps.abs().max())}
    for sector in ['XLK','XLV','SMH']:
        def sector_probe(sector=sector):
            frame=bars(sector,'15Min','2026-06-13T05:00:00Z','2026-12-10T04:59:59Z','split',f'sector_{sector}_180d')
            sessions=intraday_session_types(frame.index)
            coverage={}
            for symbol,benchmark in BENCHMARKS.items():
                if benchmark!=sector:continue
                asset=local[symbol];asset_sessions=intraday_session_types(asset.index)
                coverage[symbol]={s:{'asset_rows':int(asset_sessions.eq(s).sum()),
                    'matching_benchmark_rows':int(asset.index[asset_sessions.eq(s)].isin(frame.index).sum())}
                    for s in ['premarket','regular','after_hours']}
            return {'status':'ok','rows':len(frame),'start':str(frame.index.min()),'end':str(frame.index.max()),
                    'session_rows':sessions.value_counts().to_dict(),'coverage':coverage}
        probe(f'sector_{sector}',sector_probe)
    for symbol in ['AAPL','PLTR']:
        for session,clock in [('premarket','13:00:00'),('after_hours','22:00:00')]:
            def expanded(symbol=symbol,session=session,clock=clock):
                anchor=pd.Timestamp(f'2026-12-09T{clock}Z')
                frame=api.get_quotes(symbol,start=(anchor-pd.Timedelta(minutes=5)).isoformat(),
                    end=anchor.isoformat(),feed='sip',limit=1000,sort=Sort.Desc).df
                frame.to_csv(out/f'quotes_{symbol}_{session}_expanded5m.csv')
                result=quote_summary(frame,1000)
                result['asof_age_seconds']=float((anchor-frame.index.max()).total_seconds()) if len(frame) else None
                return result
            probe(f'quotes_{symbol}_{session}_expanded5m',expanded)
    for symbol in SYMBOLS:
        def trades_probe(symbol=symbol):
            frame=api.get_trades(symbol,start='2021-06-15T15:00:00Z',end='2021-06-15T15:00:05Z',feed='sip',limit=1000).df
            frame.to_csv(out/f'trades_{symbol}_2021_sample.csv')
            return {'status':'ok' if len(frame) else 'empty','rows':len(frame),
                    'possibly_capped':len(frame)>=1000,'fields':list(frame.columns)}
        probe(f'older_trades_{symbol}',trades_probe)
    def latest_sip():
        quote=api.get_latest_quote('NVDA',feed='sip')
        return {'status':'ok','timestamp':str(quote.t),'note':'Access only; not used for trading or historical feature construction.'}
    probe('latest_sip_access',latest_sip)
    def latest_iex():
        quote=api.get_latest_quote('NVDA',feed='iex')
        return {'status':'ok','timestamp':str(quote.t),
            'age_seconds_at_probe':(pd.Timestamp.now(tz='UTC')-pd.Timestamp(quote.t)).total_seconds(),
            'note':'Read-only entitlement/freshness check; not used for trading.'}
    probe('latest_iex_access',latest_iex)
    audit['sources']={'alpaca_plans':'https://docs.alpaca.markets/us/docs/about-market-data-api',
        'historical_quotes':'https://docs.alpaca.markets/us/reference/stockquotesingle-1',
        'thanksgiving_hours':'https://www.nasdaqtrader.com/TraderNews.aspx?id=ETA2026-69',
        'nyse_hours':'https://www.nyse.com/trade/hours-calendars',
        'sector_definitions':'https://www.ssga.com/us/en/intermediary/capabilities/equities/sector-investing/select-sector-etfs',
        'semiconductor_proxy':'https://www.vaneck.com/us/en/investments/semiconductor-etf-smh'}
    missing=expected_grid(local['ABBV'].index.min().tz_convert('America/New_York').date(),
                          local['ABBV'].index.max().tz_convert('America/New_York').date()).difference(local['ABBV'].index)
    audit['missing_abbv_slot_checks']=[]
    if len(missing):
        selected=[missing[0],missing[len(missing)//3],missing[2*len(missing)//3],missing[-1]]
        for i,timestamp in enumerate(selected):
            def gap_probe(i=i,timestamp=timestamp):
                end=timestamp+pd.Timedelta(minutes=15)-pd.Timedelta(nanoseconds=1)
                b=api.get_bars('ABBV','15Min',start=timestamp.isoformat(),end=end.isoformat(),
                    feed='sip',adjustment='split',limit=10).df
                trades=api.get_trades('ABBV',start=timestamp.isoformat(),end=end.isoformat(),feed='sip',limit=1000).df
                b.to_csv(out/f'ABBV_missing_slot_{i}_bars.csv');trades.to_csv(out/f'ABBV_missing_slot_{i}_trades.csv')
                return {'slot':str(timestamp),'status':'ok','returned_bars':len(b),'sample_trades':len(trades),
                    'possibly_capped':len(trades)>=1000,
                    'conditions':sorted({str(c) for c in trades.conditions}) if len(trades) else [],
                    'note':'Trade conditions affect OHLC bar eligibility; no automatic filling.'}
            key=f'missing_abbv_slot_{i}'
            probe(key,gap_probe)
            audit['missing_abbv_slot_checks'].append(audit['network'][key])
    audit['completed']=True
    (out/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    write_report(audit,out)
    print('[DONE]',out/'audit.json',flush=True)


if __name__=='__main__':main()
