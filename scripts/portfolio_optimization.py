import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config
from src.portfolio.engine import read_prices,load_signals,bounds,simulate


def main():
    out=config.OUTPUT_DIR;dest=out/'portfolio';o,c=read_prices(config.PROCESSED_DIR/'aligned_ohlcv.csv')
    sig={h:load_signals(out,h,c) for h in [1,126]};limits=[bounds(s[0],c.index,'next-open') for s in sig.values()];first=max(x[0] for x in limits);last=min(x[1] for x in limits)
    records=[]
    for h,r,w in config.PORTFOLIO_CONFIGURATIONS:
        label=f'{h}d_{r}_cov{w}';s,b=sig[h]
        for period,a,z in [('full',None,None),('matched',first,last)]:
            if h==126 and period=='full':continue # same dates as matched (shorter horizon availability)
            folder=dest/period/label
            print(f'Running {period} {label}',flush=True)
            m=simulate(s,b,o,c,config.TICKERS,h,r,w,'next-open',config.MAX_STOCK_WEIGHT,config.INITIAL_CAPITAL,folder,a,z)
            m.insert(0,'period',period);m.insert(1,'configuration',label);records.append(m)
    combined=pd.concat(records,ignore_index=True);combined.to_csv(dest/'transaction_cost_sensitivity.csv',index=False);combined[combined.cost_bps.isin([0,config.BASE_BPS])].to_csv(dest/'portfolio_metrics.csv',index=False)
    matched=combined[combined.period=='matched'];matched.to_csv(dest/'matched_period_comparison.csv',index=False)
    a=matched[matched.configuration=='126d_daily_cov252'].set_index(['strategy','cost_bps']);b=matched[matched.configuration=='126d_monthly_cov252'].set_index(['strategy','cost_bps']);cols=['cumulative_return_pct','annualized_sharpe','max_drawdown_pct','average_daily_turnover_pct','total_transaction_cost'];d=a[cols].add_suffix('_daily').join(b[cols].add_suffix('_monthly'))
    for col in cols:d[col+'_daily_minus_monthly']=a[col]-b[col]
    d.reset_index().to_csv(dest/'daily_vs_monthly.csv',index=False)
    chart=dest/'charts';chart.mkdir(exist_ok=True)
    for col in ['cumulative_return_pct','annualized_sharpe','average_daily_turnover_pct']:
        pivot=matched[matched.cost_bps==config.BASE_BPS].pivot(index='strategy',columns='configuration',values=col)[['126d_daily_cov252','126d_monthly_cov252']];ax=pivot.plot.bar(figsize=(10,5),rot=20);ax.set_ylabel(col.replace('_',' '));ax.set_title('126-day forecasts: daily vs monthly | matched dates, 10 bps');ax.figure.tight_layout();ax.figure.savefig(chart/(col+'_daily_vs_monthly.png'),dpi=300);plt.close(ax.figure)

if __name__=='__main__':main()
