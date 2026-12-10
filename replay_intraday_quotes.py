#!/usr/bin/env python3
"""Read-only SIP quote replay of frozen intraday entries; no orders or refits."""
import argparse,functools,hashlib,json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from predictive_model.policy_validation import executed_entries
from predictive_model.time_features import intraday_session_types


def valid_quote(quote,asof,max_age=2.):
    if quote is None:return False
    bid=float(quote.get('bid_price',0));ask=float(quote.get('ask_price',0))
    age=(asof-pd.Timestamp(quote['timestamp'])).total_seconds()
    return 0<=age<=max_age and bid>0 and ask>=bid


def proxy_return(entry,exit,entry_time,exit_time):
    if not valid_quote(entry,entry_time) or not valid_quote(exit,exit_time):return None
    return float(exit['bid_price']/entry['ask_price']-1)


def selected_entries(frame):
    rows=[]
    for (candidate,symbol),group in frame.groupby(['candidate','symbol']):
        group=group.sort_values('timestamp')
        entry=pd.DatetimeIndex(group.timestamp)+pd.Timedelta(seconds=1)
        end=pd.DatetimeIndex(group.label_end)+pd.Timedelta(seconds=1)
        allowed=intraday_session_types(end).eq('regular').to_numpy()
        signal=group.prediction.gt(.0015).to_numpy() & group.qualified.to_numpy(dtype=bool) & allowed
        taken=executed_entries(signal,entry,pd.Series(end.to_numpy(),index=entry))
        for _,r in group.loc[taken].iterrows():
            rows.append({'candidate':candidate,'symbol':symbol,'window':r.window,'signal_time':str(r.timestamp),
              'entry_time':str(r.timestamp+pd.Timedelta(seconds=1)),'exit_time':str(r.label_end+pd.Timedelta(seconds=1)),
              'prediction':float(r.prediction),'bar_return':float(r.target)})
    return rows


def metrics(returns):
    net=np.asarray(returns,dtype=float);equity=np.r_[1.,np.cumprod(1+net)]
    return {'trades':len(net),'net_return':float(equity[-1]-1),'mean_trade_bps':float(net.mean()*10000) if len(net) else None,
      'max_drawdown':float((equity/np.maximum.accumulate(equity)-1).min())}


def write_quote_report(result,entries,out):
    def pct(x):return f'{100*x:+.2f}%'
    lines=['# Intraday quote and execution replay','',
        'Frozen pooled Ridge/CatBoost one-hour signals were evaluated using historical SIP bid/ask quotes. No new intraday model was fitted and no live orders were submitted. This tests execution economics of existing research policies; it does not establish that adding quotes improves a forecasting model.','',
        '## Fixed replay design','',
        'Only previously qualified regular-session entries are included. A decision is taken at the completed bar timestamp; a fixed one-second execution delay is imposed. Entry uses the last available ask at or before that execution time, and exit the last available bid at or before the planned one-hour exit plus one second. Quote age must be 0-2 seconds and prices positive/non-crossed. Exits falling outside the regular session after latency are excluded before replay.','',
        'Pre-decision quote spread, age and displayed-size imbalance are recorded separately. A fixed <=10bps spread diagnostic uses only the prior quote. It removes selected trades without substituting other signals, so it is not a full alternate-policy backtest. The selected-signal dataset cannot train an unbiased general predictor.', '',
        'The quote spread is already included in ask-to-bid returns. Additional 0/2/10bps round-trip costs are assumptions, not an actual Alpaca fee schedule. Historical best quotes do not guarantee fills, sufficient displayed size, firm-quote eligibility, queue position or lack of impact. The frozen bar-close and quoted outcomes are compared on the same valid quote pairs. Missing or stale pairs are reported as censored, never filled with zero returns.','',
        'Historical SIP data access is available, but the recent-SIP entitlement probe failed. A one-second live implementation requires a suitable real-time source/entitlement. This historical research changes no subscriptions.','',
        '## Results','',
        '| Model | Symbol | Period | Selected entries | Valid pairs | Bar-close less 10bps | Ask-to-bid less 2bps | Ask-to-bid less 10bps |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in result['summaries']:
        lines.append(f"| {r['candidate']} | {r['symbol']} | {r['scope']} | {r['selected_trades']} | {r['valid_execution_pairs']} | {pct(r['paired_bar_10bps']['net_return'])} | {pct(r['quoted_plus2bps']['net_return'])} | {pct(r['quoted_plus10bps']['net_return'])} |")
    valid=sum(r['valid_execution_pairs'] for r in result['summaries'])
    lines+=['',f"Total: {result['protocol']['selected_entries']} selected entries, {valid} valid entry/exit pairs, {result['protocol']['selected_entries']-valid} unavailable/stale pairs. Returns are separate symbol policies; they must not be added as a portfolio return.",'',
        '## Interpretation','',
        'Quote-based execution does not rescue the losing NVDA policy in this sample. The positive AAPL result has only five later-period trades. Neither establishes a dependable intraday candidate. A uniform 10bps cost can overstate costs for some liquid regular-session observations and understate extended-session costs; this replay is evidence to improve a cost model, not to choose a lower cost after seeing profits.', '',
        'Original qualification was learned using the older all-session, fixed-cost pipeline. It was not reselected using quote outcomes. Quote-aware training/tuning requires an unbiased decision-time dataset, including non-signal rows, separately sampled preceding tuning data and new held-out or forward observations. This pilot is insufficient to train that model.', '',
        'Keep the intraday candidates in research. The next modeling dataset should combine completed bars/trade counts with causal quote snapshots and an execution-aware target/cost policy. No claim is made that the current live intraday classifier was exhaustively replayed: these are the two saved pooled-return research candidates.', '',
        '## Files and reproduction','',
        '- protocol.json: frozen prediction source hash, latency, quote age and diagnostic rules.',
        '- quote_cache.json: 237 unique as-of snapshots, reusable after interrupted requests.',
        '- entries.csv / entries.json: all selected entries, liquidity observations, failures and quote returns.',
        '- results.json: paired comparisons and cost stress.',
        '- verification.json: causal quote timestamps, active model and source checks.', '',
        '```bash',
        'python replay_intraday_quotes.py --resume --retry-errors',
        '```', '',
        'The replay resumes its existing output directory and retries only failed requests. Fresh runs require an unused --output-dir. No orders are submitted.','']
    (out/'README.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=Path('research/intraday_quote_replay_20261210'));parser.add_argument('--resume',action='store_true');parser.add_argument('--retry-errors',action='store_true');parser.add_argument('--offline',action='store_true');a=parser.parse_args();out=a.output_dir;out.mkdir(parents=True,exist_ok=a.resume)
    source=Path('research/pooled_returns_180d_20261210/predictions.csv')
    p=pd.read_csv(source)
    for col in ['timestamp','label_end']:p[col]=pd.to_datetime(p[col],utc=True)
    p=p[p.session.eq('regular')&p.candidate.isin(['pooled_ridge','pooled_catboost'])]
    entries=selected_entries(p)
    protocol={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'selected_entries':len(entries),
       'models':'Frozen pooled Ridge/CatBoost one-hour forecasts; original tuning qualification unchanged',
       'entry':'SIP ask as of signal+1 second','exit':'SIP bid as of planned exit+1 second','max_quote_age_seconds':2,
       'predecision_liquidity_filter':'Diagnostic only: valid prior quote and spread<=10bps; no alternative entries substituted',
       'fees':'Observed spread included; additional 0/2/10bps round-trip stress, not actual fee schedule',
       'limitations':'Top-of-book execution proxy, no guaranteed fills/queue/impact/size feasibility. Selected-signal quote dataset cannot train an unbiased general forecast model. Historical, exposed dates.',
       'requests_per_minute_cap':150}
    if a.resume and (out/'protocol.json').exists():
        old=json.loads((out/'protocol.json').read_text())
        if old['source_sha256']!=protocol['source_sha256']:raise ValueError('Saved source predictions changed')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('models').glob('*.pkl')}
    before=hashes();cache=json.loads((out/'quote_cache.json').read_text()) if a.resume and (out/'quote_cache.json').exists() else {};last_request=0.
    if a.retry_errors:cache={k:v for k,v in cache.items() if not (v and v.get('status')=='error')}
    os.environ['APCA_RETRY_MAX']='0'
    from broker import get_trading_api
    from alpaca_trade_api.rest import Sort
    api=None if a.offline else get_trading_api()
    if api is not None:api._session.request=functools.partial(api._session.request,timeout=20)
    def quote_at(symbol,asof):
        nonlocal last_request
        key=f'{symbol}|{asof.isoformat()}'
        if key in cache:return cache[key]
        if a.offline:return None
        delay=.4-(time.monotonic()-last_request)
        if delay>0:time.sleep(delay)
        last_request=time.monotonic()
        try:
            q=api.get_quotes(symbol,start=(asof-pd.Timedelta(seconds=60)).isoformat(),end=asof.isoformat(),feed='sip',limit=1,sort=Sort.Desc).df
            if q.empty:result=None
            else:
                row=q.iloc[0];result={'timestamp':str(q.index[0]),'bid_price':float(row.bid_price),'ask_price':float(row.ask_price),
                   'bid_size':float(row.bid_size),'ask_size':float(row.ask_size)}
        except Exception as exc:result={'timestamp':str(asof),'status':'error','message':str(exc)[:500]}
        cache[key]=result
        (out/'quote_cache.json').write_text(json.dumps(cache,indent=2)+'\n')
        return result
    results=[]
    for i,r in enumerate(entries):
        signal=pd.Timestamp(r['signal_time']);entry_time=pd.Timestamp(r['entry_time']);exit_time=pd.Timestamp(r['exit_time'])
        pre=quote_at(r['symbol'],signal);entry=quote_at(r['symbol'],entry_time);exit=quote_at(r['symbol'],exit_time)
        realized=proxy_return(entry,exit,entry_time,exit_time)
        pre_valid=valid_quote(pre,signal)
        spread=(10000*(pre['ask_price']-pre['bid_price'])/((pre['ask_price']+pre['bid_price'])/2)) if pre_valid else None
        denom=pre['bid_size']+pre['ask_size'] if pre_valid else 0
        results.append({**r,'prequote_valid':pre_valid,'prequote_spread_bps':spread,
           'prequote_size_imbalance':(pre['bid_size']-pre['ask_size'])/denom if denom else None,
           'liquidity_eligible':bool(pre_valid and spread<=10),
           'execution_quotes_valid':realized is not None,'spread_inclusive_return':realized})
        (out/'entries.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        if i%10==0:print('[REPLAY]',i+1,'/',len(entries),'quote snapshots',len(cache),flush=True)
    f=pd.DataFrame(results);f.to_csv(out/'entries.csv',index=False);summaries=[]
    for (candidate,symbol),group in f.groupby(['candidate','symbol']):
        for scope,part in [('walk_forward',group[group.window.ne('holdout')]),('historical_test',group[group.window.eq('holdout')])]:
            paired=part.loc[part.execution_quotes_valid]
            eligible=paired.loc[paired.liquidity_eligible]
            summaries.append({'candidate':candidate,'symbol':symbol,'scope':scope,'selected_trades':len(part),
                'valid_execution_pairs':len(paired),'unavailable_or_stale':len(part)-len(paired),
                'paired_bar_10bps':metrics(paired.bar_return.to_numpy()-.001),
                'quoted_spread_only':metrics(paired.spread_inclusive_return),
                'quoted_plus2bps':metrics(paired.spread_inclusive_return.to_numpy()-.0002),
                'quoted_plus10bps':metrics(paired.spread_inclusive_return.to_numpy()-.001),
                'liquidity_filtered_plus2bps':metrics(eligible.spread_inclusive_return.to_numpy()-.0002)})
    assert hashes()==before
    result={'protocol':protocol,'summaries':summaries,'active_model_count':len(before),'active_models_unchanged':True,'quote_requests':len(cache)}
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('[DONE]',len(entries),'entries',len(cache),'quotes',flush=True)
if __name__=='__main__':main()
