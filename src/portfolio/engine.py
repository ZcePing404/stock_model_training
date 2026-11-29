from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
from config import COST_BPS, BASE_BPS, MODELS, TICKERS
START, END = pd.Timestamp('2024-01-01'), pd.Timestamp('2026-01-01')


def read_prices(path):
    if not path.is_file():
        raise FileNotFoundError(f'Original OHLCV missing: {path}. Restore it or use --prices PATH; do not redownload for this backtest.')
    raw = pd.read_csv(path, usecols=['date','ticker','open','close'])
    raw = raw[raw.ticker.isin(TICKERS+['SPY'])].copy()
    raw['date'] = pd.to_datetime(raw.date, errors='raise').dt.normalize()
    raw = raw[(raw.date >= '2016-01-01') & (raw.date < END)]
    if raw.duplicated(['date','ticker']).any():
        raise ValueError('Duplicate OHLCV date/ticker rows')
    for col in ['open','close']:
        raw[col] = pd.to_numeric(raw[col], errors='raise')
        if not np.isfinite(raw[col]).all() or (raw[col]<=0).any():
            raise ValueError(f'Invalid adjusted {col} prices')
    panels = []
    for col in ['open','close']:
        p = raw.pivot(index='date', columns='ticker', values=col).sort_index().reindex(columns=TICKERS+['SPY'])
        if p.isna().any().any() or p.empty:
            raise ValueError(f'Incomplete {col} price panel. Use data/processed/aligned_ohlcv.csv from the original preprocessing; no forward filling.')
        panels.append(p)
    o,c = panels
    if c.index.min() > pd.Timestamp('2016-01-15') or c.index.max() < pd.Timestamp('2025-12-24'):
        raise ValueError('Expected original 2016–2025 market data')
    return o,c


def load_signals(out, h, close):
    chosen = pd.read_csv(out/'best_configurations.csv')
    selected = chosen.loc[chosen.horizon_days == h].copy()
    if len(selected)!=4 or set(selected.model)!=set(MODELS):
        raise ValueError(f'Expected one validation-selected configuration per model for horizon {h}')
    result, ref = {}, None
    for m in MODELS:
        r = selected.loc[selected.model==m].iloc[0]
        tag = f'{m}_{h}d_w{int(r.selected_input_window_days)}'
        if r.job_tag != tag or r.feature_mode not in ('mi_16','mi_24','mi_32','all_196'):
            raise ValueError(f'Invalid selected configuration: {tag}')
        f = pd.read_csv(out/'predictions'/f'{tag}.csv', parse_dates=['origin_date','target_date'])
        keys = ['origin_date','ticker']
        f = f.sort_values(keys).reset_index(drop=True)
        if f.duplicated(keys).any() or set(f.ticker)!=set(TICKERS):
            raise ValueError(f'{tag}: duplicate or missing tickers')
        if not ((f.model==m)&(f.horizon_days==h)&(f.input_window_days==r.selected_input_window_days)).all():
            raise ValueError(f'{tag}: prediction metadata mismatch')
        if not (f.groupby('origin_date').ticker.nunique()==len(TICKERS)).all():
            raise ValueError(f'{tag}: incomplete origin panel')
        if not ((f.origin_date>=START)&(f.target_date<END)&(f.target_date>f.origin_date)).all():
            raise ValueError(f'{tag}: invalid forecast dates')
        oi = close.index.get_indexer(f.origin_date); ti = close.index.get_indexer(f.target_date)
        if (oi<0).any() or (ti<0).any() or not np.all(ti-oi==h):
            raise ValueError(f'{tag}: dates/horizon do not match original price calendar')
        ci = close.columns.get_indexer(f.ticker)
        a,b = close.to_numpy()[oi,ci],close.to_numpy()[ti,ci]
        if not np.allclose(a,f.origin_adj_close,rtol=2e-5,atol=2e-5) or not np.allclose(b,f.actual_target_adj_close,rtol=2e-5,atol=2e-5):
            raise ValueError(f'{tag}: saved adjusted prices disagree with raw OHLCV; use the original data')
        if not np.allclose((b/a-1)*100,f.actual_return_pct,rtol=2e-4,atol=0.002):
            raise ValueError(f'{tag}: actual return mismatch')
        if not np.isfinite(f.predicted_return_pct).all():
            raise ValueError(f'{tag}: nonfinite forecast')
        k = f[keys+['target_date']]
        if ref is None: ref = k
        elif not ref.equals(k): raise ValueError(f'{tag}: forecast dates/stocks do not match other models')
        result[m] = f.pivot(index='origin_date',columns='ticker',values='predicted_return_pct').reindex(columns=TICKERS)/100
    idx = result[MODELS[0]].index
    pos = close.index.get_indexer(idx)
    if not np.all(np.diff(pos)==1): raise ValueError(f'{h}d forecast origins are not consecutive trading sessions')
    return result,selected


def feasible(w, cap):
    return np.isfinite(w).all() and abs(w.sum()-1)<1e-6 and w.min()>=-1e-7 and w.max()<=cap+1e-7


def project_cap(w, cap):
    # Euclidean projection onto the capped simplex; used for numerical cleanup/start points.
    lo,hi = float(np.min(w)-cap),float(np.max(w))
    for _ in range(65):
        mid=(lo+hi)/2
        if np.clip(w-mid,0,cap).sum()>1: lo=mid
        else: hi=mid
    return np.clip(w-(lo+hi)/2,0,cap)


def optimize(mu, cov, prev, cap, minimum_variance=False):
    n=len(prev); equal=np.ones(n)/n
    # Positive common scaling improves numerical conditioning without changing weights.
    c = cov / max(float(np.mean(np.diag(cov))),1e-12)
    u = mu / max(float(np.max(np.abs(mu))),1e-12)
    def fun(w):
        q=max(float(w@c@w),1e-15)
        return q if minimum_variance else -float(u@w)/np.sqrt(q)
    def jac(w):
        cw=c@w; q=max(float(w@cw),1e-15)
        return 2*cw if minimum_variance else -u/np.sqrt(q)+(u@w)*cw/q**1.5
    starts=[project_cap(prev,cap),equal]
    if not minimum_variance:
        # Multi-start is particularly useful for all-negative forecasts.
        order=np.argsort(-u/np.sqrt(np.diag(c)),kind='stable'); v=np.zeros(n); remaining=1.
        for i in order:
            v[i]=min(cap,remaining); remaining-=v[i]
            if remaining<1e-12: break
        starts.append(v)
    candidates=[]
    for x in starts:
        res=minimize(fun,x,jac=jac,method='SLSQP',bounds=[(0,cap)]*n,
                     constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],
                     options={'maxiter':150,'ftol':1e-10})
        if res.success and feasible(res.x,cap): candidates.append(project_cap(res.x,cap))
    if candidates:
        return min(candidates,key=fun),'optimized'
    # Explicit feasible fallback. No assertion of global optimum for nonconvex max Sharpe.
    return project_cap(prev,cap),'fallback_previous_feasible'


def bounds(signals, price_index, execution):
    idx=signals[MODELS[0]].index
    shift=1 if execution=='next-open' else 0
    first=price_index.get_loc(idx[0])+shift
    last=min(price_index.get_loc(idx[-1])+shift+1,len(price_index)-1)
    return first,last


def make_schedule(signals, idx, first, last, execution, rebalance):
    shift=int(execution=='next-open')
    origins=signals[MODELS[0]].index
    avail={idx.get_loc(d)+shift:d for d in origins if idx.get_loc(d)+shift < last}
    if first not in avail: raise ValueError('No signal for initial execution date')
    if rebalance=='daily':
        if not all(i in avail for i in range(first,last)): raise ValueError('Missing daily signal')
        schedule={i:avail[i] for i in range(first,last)}
    elif rebalance=='monthly':
        # First executable session of each calendar month, with initial partial month included.
        locs=[i for i in range(first,last) if i==first or idx[i].to_period('M')!=idx[i-1].to_period('M')]
        if not all(i in avail for i in locs): raise ValueError('Missing monthly signal')
        schedule={i:avail[i] for i in locs}
    else:
        interval=int(rebalance)
        last=first+(last-first)//interval*interval
        if last<=first: raise ValueError('No complete requested holding period')
        locs=range(first,last,interval)
        if not all(i in avail for i in locs): raise ValueError('Missing fixed-period signal')
        schedule={i:avail[i] for i in locs}
    return schedule,last


def simulate(signals, selected, o, c, tickers, h, rebalance, cov_window, execution, cap, capital, destination, first=None,last=None):
    idx=c.index; p=o if execution=='next-open' else c
    own_first,own_last=bounds(signals,idx,execution)
    first=own_first if first is None else first
    # A fixed holding strategy may finish its final complete holding period
    # after the last available signal: no new signal is needed while holding.
    if rebalance=='126' and last is None:
        last_signal_exec=idx.get_loc(signals[MODELS[0]].index[-1])+int(execution=='next-open')
        own_last=min(first+((last_signal_exec-first)//126+1)*126,len(idx)-1)
    last=own_last if last is None else last
    if first<own_first or last>own_last or last<=first: raise ValueError('Invalid requested common investment dates')
    schedule,last=make_schedule(signals,idx,first,last,execution,rebalance)
    if len(schedule)<1: raise ValueError('Empty schedule')
    # Close-to-close daily risk estimates use only information through signal origin.
    hist=c[tickers].pct_change(fill_method=None)
    asset_prices=p[tickers].to_numpy(); spy=p.SPY.to_numpy()
    n=len(tickers); equal=np.ones(n)/n
    strategies=MODELS+['EqualWeight','SPY','MinimumVariance']
    stock_strategies=[s for s in strategies if s!='SPY']
    weights={s:equal.copy() for s in stock_strategies}
    prev_target={s:equal.copy() for s in stock_strategies}
    wealth={(s,b):capital for s in strategies for b in COST_BPS}
    daily=[]; alloc=[]; decisions=[]
    for i in range(first,last):
        is_rebalance=i in schedule
        origin=schedule.get(i); gross={}; turn={}
        realized=asset_prices[i+1]/asset_prices[i]-1
        if is_rebalance:
            j=idx.get_loc(origin)
            if j<cov_window: raise ValueError(f'Insufficient historical covariance observations at {origin}')
            sample=hist.iloc[j-cov_window+1:j+1]
            if len(sample)!=cov_window or not np.isfinite(sample.to_numpy()).all(): raise ValueError('Invalid risk estimation sample')
            cov=sample.cov().to_numpy(); cov=.9*cov+.1*np.diag(np.diag(cov))+np.eye(n)*1e-7
            # Approximate horizon covariance by scaling daily covariance. At rf=0
            # this common scalar does not affect the max-Sharpe optimal weights.
            cov=cov*h
        for s in stock_strategies:
            pre=weights[s].copy(); target=pre.copy(); status='hold'
            if is_rebalance:
                mu=signals[s].loc[origin,tickers].to_numpy() if s in MODELS else np.zeros(n)
                if s=='EqualWeight': target=equal.copy(); status='equal_weight'
                else: target,status=optimize(mu,cov,prev_target[s],cap,minimum_variance=s=='MinimumVariance')
                if not feasible(target,cap): raise RuntimeError(f'Infeasible target {s} {idx[i]}')
                prev_target[s]=target.copy()
                decisions.append(dict(strategy=s,origin_date=origin,execution_date=idx[i],status=status,
                                      max_target_weight=target.max(),sum_target_weights=target.sum(),
                                      forecast_cross_section_std_pct=float(mu.std()*100) if s in MODELS else np.nan))
            # Initial deployment is excluded consistently; drift is not rebalancing.
            turnover=0. if i==first else float(np.abs(target-pre).sum())
            if not is_rebalance and turnover>1e-10: raise RuntimeError('Unexpected trade between rebalances')
            if turnover>2+1e-8: raise RuntimeError('Invalid turnover')
            r=float(target@realized); gross[s]=r; turn[s]=turnover
            weights[s]=target*(1+realized)/(1+r)
            if not np.isfinite(weights[s]).all() or abs(weights[s].sum()-1)>1e-7: raise RuntimeError('Invalid drifted holdings')
            for k,ticker in enumerate(tickers):
                alloc.append(dict(strategy=s,execution_date=idx[i],origin_date=origin if is_rebalance else pd.NaT,
                                  rebalance=is_rebalance,ticker=ticker,pre_weight=pre[k] if i!=first else np.nan,target_weight=target[k] if is_rebalance else np.nan,
                                  holding_weight=target[k],end_weight=weights[s][k]))
        gross['SPY']=float(spy[i+1]/spy[i]-1); turn['SPY']=0.
        for s in strategies:
            for bps in COST_BPS:
                v=wealth[s,bps]; cost=v*turn[s]*bps/10000
                # Proposal's turnover-cost convention: cost on pretrade wealth,
                # then remaining wealth earns holding return. Fractional shares assumed.
                new=(v-cost)*(1+gross[s]); wealth[s,bps]=new
                daily.append(dict(strategy=s,cost_bps=bps,execution_date=idx[i],outcome_date=idx[i+1],
                                  signal_origin_date=origin if is_rebalance and s!='SPY' else pd.NaT,
                                  rebalance=bool(is_rebalance and s!='SPY'),gross_return=gross[s],
                                  net_return=new/v-1,turnover=turn[s],transaction_cost=cost,
                                  starting_wealth=v,ending_wealth=new))
    daily=pd.DataFrame(daily); allocations=pd.DataFrame(alloc); decisions=pd.DataFrame(decisions)
    metrics=[]; equity=[]
    for (s,b),g in daily.groupby(['strategy','cost_bps'],sort=False):
        g=g.sort_values('outcome_date'); r=g.net_return.to_numpy(); v=np.r_[capital,g.ending_wealth.to_numpy()]
        dd=v/np.maximum.accumulate(v)-1; sd=float(np.std(r,ddof=1)) if len(r)>1 else np.nan
        metrics.append(dict(strategy=s,cost_bps=b,horizon_days=h,rebalance=rebalance,cov_window_days=cov_window,
                            execution=execution,first_execution_date=idx[first],last_outcome_date=idx[last],
                            n_daily_outcomes=len(r),n_allocation_decisions=int(g.rebalance.sum()),
                            cumulative_return_pct=100*(v[-1]/capital-1),annualized_return_pct=100*((v[-1]/capital)**(252/len(r))-1),
                            annualized_volatility_pct=100*sd*np.sqrt(252),annualized_sharpe=float(np.mean(r)/sd*np.sqrt(252)) if sd>0 else np.nan,
                            max_drawdown_pct=100*dd.min(),average_daily_turnover_pct=100*g.turnover.mean(),
                            total_turnover_pct=100*g.turnover.sum(),total_transaction_cost=g.transaction_cost.sum(),
                            final_wealth=v[-1],optimizer_fallbacks=int(((decisions.strategy==s)&(decisions.status!='optimized')&(decisions.status!='equal_weight')).sum())))
        for date,val,d in zip([idx[first]]+list(g.outcome_date),v,dd): equity.append(dict(strategy=s,cost_bps=b,date=date,wealth=val,drawdown_pct=100*d))
    metrics=pd.DataFrame(metrics); equity=pd.DataFrame(equity)
    metrics['total_one_way_turnover_pct']=metrics.total_turnover_pct/2
    metrics['average_daily_one_way_turnover_pct']=metrics.average_daily_turnover_pct/2
    metrics['average_two_way_turnover_per_charged_rebalance_pct']=metrics.total_turnover_pct/(metrics.n_allocation_decisions-1).where(metrics.n_allocation_decisions>1)
    metrics['average_one_way_turnover_per_charged_rebalance_pct']=metrics.average_two_way_turnover_per_charged_rebalance_pct/2
    # Core invariants: every strategy/cost shares the same dates, initial deployment free,
    # no costs on hold dates, higher trading costs never improve ending wealth.
    assert daily.groupby(['strategy','cost_bps']).size().nunique()==1
    assert (daily.loc[~daily.rebalance,'transaction_cost']==0).all()
    assert (daily.loc[daily.execution_date==idx[first],'transaction_cost']==0).all()
    assert (daily.loc[daily.cost_bps==0,'transaction_cost']==0).all()
    for _,g in metrics.groupby('strategy'):
        assert np.all(np.diff(g.sort_values('cost_bps').final_wealth)<=1e-7)
    destination.mkdir(parents=True,exist_ok=True)
    metrics.loc[metrics.cost_bps.isin([0,BASE_BPS])].to_csv(destination/'portfolio_metrics.csv',index=False)
    metrics.to_csv(destination/'transaction_cost_sensitivity.csv',index=False)
    daily.to_csv(destination/'daily_strategy_returns.csv',index=False)
    allocations.to_csv(destination/'portfolio_weights.csv',index=False)
    decisions.to_csv(destination/'optimization_diagnostics.csv',index=False)
    equity.to_csv(destination/'equity_curves.csv',index=False)
    settings=dict(horizon_days=h,rebalance=rebalance,cov_window_days=cov_window,execution=execution,
                  first_execution_date=str(idx[first].date()),last_outcome_date=str(idx[last].date()),
                  first_signal_origin=str(next(iter(schedule.values())).date()),last_signal_origin=str(list(schedule.values())[-1].date()),
                  n_allocation_dates=len(schedule),n_stocks=n,tickers=tickers,capital=capital,max_target_weight=cap,risk_free_rate=0,
                  cost_bps=list(COST_BPS),base_cost_bps=BASE_BPS,covariance_diagonal_shrinkage=.1,covariance_daily_ridge=1e-7,
                  selected_configurations=selected[['model','job_tag','feature_mode','selected_input_window_days','validation_rmse_pp']].to_dict('records'),
                  notes=['All forecasts are saved predictions; no retraining.',
                         'Next-open uses close-to-close forecasts as signals for open-to-open holdings; same-close is idealized. Monthly strategies use forecasts as allocation signals, not exact monthly holding-return forecasts.',
                         'No new signals after last available origin; monthly end may be partial. Fixed-period runs retain complete holdings only, which may finish after the last signal.',
                         'Fully invested, fractional shares; target cap applies at rebalance, drift may exceed cap.',
                         'Costs approximate buy/sell notional using pre-cost weights; initial deployment and final liquidation excluded.',
                         'MinimumVariance is a supplementary risk-only benchmark; all stock strategies share rebalance dates.',
                         'Additional 10 stocks retrospectively selected.',
                         '126-day strategy chosen after inspecting forecast results; exploratory. SLSQP multi-start does not guarantee global optimum.'])
    (destination/'run_settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    charts(destination,metrics,equity)
    for strategy,g in allocations[allocations.rebalance].groupby('strategy'):
        piv=g.pivot(index='execution_date',columns='ticker',values='holding_weight');ax=piv.plot.area(figsize=(11,5),linewidth=0,colormap='tab20');ax.set(ylabel='Target weight',title=f'{strategy} allocations at rebalancing');ax.legend(ncol=5,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.17));ax.figure.tight_layout();ax.figure.savefig(destination/'charts'/f'weights_{strategy}.png',dpi=300,bbox_inches='tight');plt.close(ax.figure)
    print(f'{destination}: {len(schedule)} allocation dates, {last-first} daily outcomes; {idx[first].date()} to {idx[last].date()}')
    print(metrics.loc[metrics.cost_bps==BASE_BPS,['strategy','cumulative_return_pct','annualized_sharpe','max_drawdown_pct','optimizer_fallbacks']].to_string(index=False))
    return metrics


def charts(out,metrics,equity):
    d=out/'charts'; d.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(d/name,dpi=300); plt.close(fig)
    base=equity[equity.cost_bps==BASE_BPS]
    for col,name,label in [('wealth','equity_curves.png','Portfolio value'),('drawdown_pct','drawdown.png','Drawdown (%)')]:
        fig,ax=plt.subplots(figsize=(11,5))
        for s,g in base.groupby('strategy',sort=False): ax.plot(g.date,g[col],label=s,lw=1.3)
        ax.set(title=f'{label} | 0.10% cost per traded value',ylabel=label); ax.grid(alpha=.2); ax.legend(ncol=3); save(fig,name)
    b=metrics[metrics.cost_bps==BASE_BPS]
    for col,name,label in [('annualized_sharpe','portfolio_sharpe.png','Annualized Sharpe (rf=0)'),('average_daily_turnover_pct','turnover.png','Average daily turnover (%)')]:
        fig,ax=plt.subplots(figsize=(10,4)); ax.bar(b.strategy,b[col]); ax.set_ylabel(label); ax.set_title(label+' | 0.10% costs'); ax.tick_params(axis='x',rotation=20); ax.axhline(0,color='gray',lw=.7); save(fig,name)
    for col in ['cumulative_return_pct','max_drawdown_pct','annualized_volatility_pct']:
        fig,ax=plt.subplots(figsize=(10,5));ax.bar(b.strategy,b[col]);ax.tick_params(axis='x',rotation=20);ax.set(ylabel=col.replace('_',' '),title='Portfolio comparison | 10 bps');save(fig,col+'.png')
    fig,ax=plt.subplots(figsize=(8,5))
    for r in b.itertuples():ax.scatter(r.annualized_volatility_pct,r.annualized_return_pct,label=r.strategy)
    ax.set(xlabel='Annualized volatility (%)',ylabel='Annualized return (%)',title='Risk-return comparison | 10 bps');ax.legend();save(fig,'risk_return.png')
    fig,ax=plt.subplots(figsize=(10,5))
    for s,g in metrics.groupby('strategy',sort=False): ax.plot(g.cost_bps/100,g.cumulative_return_pct,marker='o',label=s)
    ax.set(xlabel='Cost per traded value (%)',ylabel='Cumulative return (%)',title='Transaction-cost sensitivity'); ax.legend(ncol=3); ax.grid(alpha=.2); save(fig,'cost_sensitivity.png')

