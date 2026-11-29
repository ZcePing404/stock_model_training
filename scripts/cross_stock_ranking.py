from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = ('XGBoost', 'LSTM', 'PatchTST', 'StockMixer')
HORIZONS = (1, 5, 21, 63, 126, 252)
TICKERS = ('AAPL','MSFT','AMZN','GOOGL','META','NVDA','JPM','JNJ','XOM','WMT',
           'AAL','KSS','OXY','VFC','NWL','FMC','SLB','HAL','KHC','CCL')
ROOT = Path(__file__).resolve().parents[1]
KEYS = ['origin_date', 'ticker', 'target_date']


def load_selected(out: Path) -> pd.DataFrame:
    f = pd.read_csv(out/'best_configurations.csv')
    required = ['model','horizon_days','selected_input_window_days','feature_mode','validation_rmse_pp','job_tag']
    if not set(required).issubset(f.columns) or f[required].isna().any().any():
        raise ValueError('Missing configuration columns or values in best_configurations.csv')
    if len(f) != 24 or set(zip(f.model, f.horizon_days)) != {(m,h) for m in MODELS for h in HORIZONS}:
        raise ValueError('Expected exactly 24 distinct selected model/horizon configurations')
    for r in f.itertuples():
        if r.selected_input_window_days not in (20,60,120) or r.feature_mode not in ('mi_16','mi_24','mi_32','all_196'):
            raise ValueError(f'Invalid configuration: {r.job_tag}')
        if r.job_tag != f'{r.model}_{r.horizon_days}d_w{r.selected_input_window_days}' or not np.isfinite(r.validation_rmse_pp):
            raise ValueError(f'Inconsistent selection: {r.job_tag}')
    return f


def load_predictions(out, r):
    path = out/'predictions'/f'{r.job_tag}.csv'
    cols = KEYS + ['model','horizon_days','input_window_days','actual_return_pct','predicted_return_pct']
    f = pd.read_csv(path, usecols=cols, parse_dates=['origin_date','target_date'])
    if f.empty or f[cols].isna().any().any() or not np.isfinite(f[['actual_return_pct','predicted_return_pct']].to_numpy(dtype=float)).all():
        raise ValueError(f'{path}: empty or invalid prediction data')
    if not ((f.model==r.model)&(f.horizon_days==r.horizon_days)&(f.input_window_days==r.selected_input_window_days)).all():
        raise ValueError(f'{path}: metadata inconsistent with best_configurations.csv')
    if set(f.ticker) != set(TICKERS) or f.duplicated(['origin_date','ticker']).any():
        raise ValueError(f'{path}: invalid stock universe or duplicate origin/ticker')
    if not ((f.origin_date>=pd.Timestamp('2024-01-01'))&(f.target_date<pd.Timestamp('2026-01-01'))&(f.target_date>f.origin_date)).all():
        raise ValueError(f'{path}: dates outside test boundaries')
    g=f.groupby('origin_date')
    if not (g.ticker.nunique()==len(TICKERS)).all() or not (g.target_date.nunique()==1).all():
        raise ValueError(f'{path}: incomplete stock panels or inconsistent target dates')
    return f.sort_values(KEYS).reset_index(drop=True)


def rank_ic(pred: pd.DataFrame, actual: pd.DataFrame) -> pd.Series:
    """Pearson correlation of average ranks, one row (origin) at a time."""
    if not pred.index.equals(actual.index) or not pred.columns.equals(actual.columns):
        raise ValueError('Unaligned cross-sectional matrices')
    p=pred.rank(axis=1,method='average',ascending=False)
    a=actual.rank(axis=1,method='average',ascending=False)
    p=p.sub(p.mean(axis=1),axis=0)
    a=a.sub(a.mean(axis=1),axis=0)
    den=np.sqrt(p.pow(2).sum(axis=1)*a.pow(2).sum(axis=1))
    return (p.mul(a).sum(axis=1)/den.where(den>0)).clip(-1,1)


def evaluate(out, selected):
    all_daily=[]
    for h in HORIZONS:
        ref=None
        for m in MODELS:
            r=next(selected.loc[(selected.model==m)&(selected.horizon_days==h)].itertuples(index=False))
            f=load_predictions(out,r)
            aligned=f[KEYS+['actual_return_pct']]
            if ref is None:
                ref=aligned.copy()
            elif not aligned[KEYS].equals(ref[KEYS]) or not np.allclose(aligned.actual_return_pct,ref.actual_return_pct,rtol=0,atol=1e-7):
                raise ValueError(f'{r.job_tag}: model dates, stocks or realized returns differ within horizon')
            p=f.pivot(index='origin_date',columns='ticker',values='predicted_return_pct').reindex(columns=TICKERS)
            a=f.pivot(index='origin_date',columns='ticker',values='actual_return_pct').reindex(columns=TICKERS)
            n_p=p.nunique(axis=1); n_a=a.nunique(axis=1)
            ic=rank_ic(p,a)
            target=f.groupby('origin_date').target_date.first().reindex(p.index)
            d=pd.DataFrame({'origin_date':p.index,'target_date':target.to_numpy(), 'model':m,'horizon_days':h,
                            'input_window_days':r.selected_input_window_days,'feature_mode':r.feature_mode,'job_tag':r.job_tag,
                            'n_stocks':len(TICKERS),'n_unique_predictions':n_p.to_numpy(),'n_unique_actual_returns':n_a.to_numpy(),
                            'rank_ic':ic.to_numpy(), 'ic_defined':ic.notna().to_numpy(),
                            'undefined_reason':np.select([(n_p==1)&(n_a==1),n_p==1,n_a==1],
                             ['both_constant','constant_predictions','constant_actual_returns'],default='')})
            assert len(d)*len(TICKERS)==len(f)
            all_daily.append(d)
    daily=pd.concat(all_daily,ignore_index=True)
    daily['common_valid_date']=daily.groupby(['horizon_days','origin_date']).ic_defined.transform('all')
    rows=[]
    for (m,h),d in daily.groupby(['model','horizon_days'],sort=False):
        valid=d.rank_ic.dropna(); common=d.loc[d.common_valid_date,'rank_ic']
        rows.append(dict(model=m,horizon_days=h,input_window_days=d.input_window_days.iloc[0],feature_mode=d.feature_mode.iloc[0],
                         job_tag=d.job_tag.iloc[0],n_stocks=len(TICKERS),n_dates=len(d),n_valid_dates=len(valid),
                         n_undefined_dates=len(d)-len(valid),valid_dates_pct=100*len(valid)/len(d),
                         n_constant_prediction_dates=int((d.n_unique_predictions==1).sum()),
                         n_constant_actual_dates=int((d.n_unique_actual_returns==1).sum()),
                         mean_rank_ic=valid.mean(),median_rank_ic=valid.median(),std_rank_ic=valid.std(ddof=1),
                         positive_ic_pct=100*(valid>0).mean() if len(valid) else np.nan,
                         mean_unique_predictions=d.n_unique_predictions.mean(),
                         n_common_valid_dates=len(common),mean_rank_ic_common_dates=common.mean()))
    summary=pd.DataFrame(rows)
    return daily,summary


def charts(summary,dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest.mkdir(parents=True,exist_ok=True)
    for col,title,filename,cmap,lo,hi,fmt in [
        ('mean_rank_ic','Mean daily Spearman Rank IC (valid dates)','rank_ic_heatmap.png','RdBu',-1,1,'.3f'),
        ('valid_dates_pct','Rank IC coverage (% of forecast-origin dates)','rank_ic_coverage.png','Blues',0,100,'.1f'),
        ('mean_rank_ic_common_dates','Mean Rank IC on dates valid for all four models','rank_ic_common_dates.png','RdBu',-1,1,'.3f')]:
        p=summary.pivot(index='model',columns='horizon_days',values=col).reindex(index=MODELS,columns=HORIZONS)
        fig,ax=plt.subplots(figsize=(9,3.6)); cm=plt.get_cmap(cmap).copy(); cm.set_bad('#dddddd')
        im=ax.imshow(p.to_numpy(dtype=float),vmin=lo,vmax=hi,cmap=cm,aspect='auto')
        for i in range(len(MODELS)):
            for j in range(len(HORIZONS)):
                v=p.iloc[i,j]
                dark=(abs(v)>.65 if lo<0 else v>65) if pd.notna(v) else False
                ax.text(j,i,format(v,fmt) if pd.notna(v) else 'N/A',ha='center',va='center',color='white' if dark else 'black')
        ax.set(xticks=range(len(HORIZONS)),xticklabels=[f'{h}d' for h in HORIZONS],yticks=range(len(MODELS)),yticklabels=MODELS,title=title,xlabel='Forecast horizon')
        fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(dest/filename,dpi=300); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,default=ROOT/'outputs',help='Existing merged outputs folder')
    ap.add_argument('--no-charts',action='store_true')
    args=ap.parse_args(); out=args.output_dir.resolve()
    selected=load_selected(out)
    daily,summary=evaluate(out,selected)
    dest=out/'cross_stock_ranking'; dest.mkdir(parents=True,exist_ok=True)
    daily.to_csv(dest/'daily_rank_ic.csv',index=False,float_format='%.10g',date_format='%Y-%m-%d')
    summary.to_csv(dest/'rank_ic_summary.csv',index=False,float_format='%.10g')
    if not args.no_charts: charts(summary,dest/'charts')
    print(summary[['model','horizon_days','mean_rank_ic','n_valid_dates','n_dates','mean_rank_ic_common_dates']].to_string(index=False))
    print(f'\nCompleted {len(summary)} selected configurations, {len(daily)} model-origin rows. Results: {dest}')
    print('Undefined ICs are excluded from means, not replaced with zero. Compare coverage and common-date means.')
    print('Descriptive results only: overlapping horizons and retrospectively expanded stock universe limit interpretation.')

if __name__=='__main__':
    main()
