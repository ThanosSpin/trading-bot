"""Daily marked-to-market verification of the frozen daily research policies."""
import numpy as np
import pandas as pd
from evaluate_pooled_returns import ENTRY_THRESHOLD


def replay_nav(frame,raw,cost_bps=10,rule='model'):
    if frame.empty:return {'net_return':0.,'max_drawdown':0.,'entries':0,'exit_cycles':0},[],[]
    start=frame.entry_timestamp.min().tz_convert('America/New_York').date()
    end=frame.label_end.max().tz_convert('America/New_York').date()
    prices={}
    for symbol,bars in raw.items():
        p=bars.copy();p.index=p.index.tz_convert('America/New_York').date;prices[symbol]=p
    dates=[d for d in prices['SPY'].index if start<=d<=end]
    signals={date:part for date,part in frame.groupby(frame.entry_timestamp.dt.tz_convert('America/New_York').dt.date)}
    cash=1.;positions=[];curve=[];events=[];half_fee=cost_bps/20000.;entries=cycles=0
    buy_hold=rule.startswith('buy_hold_');base_rule=rule.removeprefix('buy_hold_')
    for day in dates:
        if not positions and day in signals and (not buy_hold or entries==0):
            group=signals[day]
            if base_rule=='model':chosen=group.loc[group.qualified & group.prediction.gt(ENTRY_THRESHOLD)].nlargest(2,'prediction');weight=.5
            elif base_rule=='momentum':chosen=group.loc[group.return_63.gt(0)].nlargest(2,'return_63');weight=.5
            elif base_rule=='equal_weight':chosen=group;weight=.2
            else:chosen=group.loc[group.symbol.eq('SPY')];weight=1.
            budget=cash
            for _,r in chosen.iterrows():
                price=float(prices[r.symbol].loc[day,'Open'])
                # Slot weights include entry fees, so there is no fee borrowing.
                notional=budget*weight/(1+half_fee);units=notional/price
                cash-=notional*(1+half_fee)
                exit_day=end if buy_hold else r.label_end.tz_convert('America/New_York').date()
                positions.append({'symbol':r.symbol,'units':units,'exit_day':exit_day})
                events.append({'day':str(day),'action':'buy','symbol':r.symbol,'price':price,'notional':notional,'fee':notional*half_fee})
                entries+=1
        exiting=[]
        for position in positions:
            if position['exit_day']==day:
                price=float(prices[position['symbol']].loc[day,'Close']);value=position['units']*price
                cash+=value*(1-half_fee);exiting.append(position)
                events.append({'day':str(day),'action':'sell','symbol':position['symbol'],'price':price,'notional':value,'fee':value*half_fee})
        if exiting:cycles+=1
        positions=[x for x in positions if x not in exiting]
        value=cash+sum(x['units']*float(prices[x['symbol']].loc[day,'Close']) for x in positions)
        if cash<-1e-10:raise AssertionError('Unfunded cash balance')
        curve.append({'day':str(day),'nav':value,'cash':cash,'positions':len(positions)})
    if positions:raise AssertionError('Unclosed position at evaluation end')
    nav=np.r_[1.,[x['nav'] for x in curve]]
    return {'net_return':float(nav[-1]-1),'max_drawdown':float((nav/np.maximum.accumulate(nav)-1).min()),
        'entries':entries,'exit_cycles':cycles,'evaluation_start':str(start),'last_evaluation_date':str(end),'first_trade_date':events[0]['day'] if events else None},curve,events
