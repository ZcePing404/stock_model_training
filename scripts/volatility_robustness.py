from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import score

MODELS = ('XGBoost', 'LSTM', 'PatchTST', 'StockMixer')
HORIZONS = (1, 5, 21, 63, 126, 252)
ORIGINAL = ('AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'NVDA', 'JPM', 'JNJ', 'XOM', 'WMT')
STRESS = ('AAL', 'KSS', 'OXY', 'VFC', 'NWL', 'FMC', 'SLB', 'HAL', 'KHC', 'CCL')
REGIMES = ('Low', 'Medium', 'High')
KEYS = ['ticker', 'origin_date', 'target_date']
START, TRAIN_END, TEST_START, END = map(pd.Timestamp, ('2016-01-01', '2022-01-01', '2024-01-01', '2026-01-01'))
VOL_WINDOW = 20


def load_regimes(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing original prices: {path}. Restore the original file or pass --prices PATH; do not redownload just for this evaluation.')
    raw = pd.read_csv(path, usecols=['date', 'ticker', 'close'], dtype={'ticker': str})
    spy = raw.loc[raw.ticker.str.strip().str.upper() == 'SPY', ['date', 'close']].copy()
    spy['date'] = pd.to_datetime(spy.date, errors='raise').dt.normalize()
    spy['close'] = pd.to_numeric(spy.close, errors='raise')
    spy = spy.loc[(spy.date >= START) & (spy.date < END)].sort_values('date').reset_index(drop=True)
    if spy.empty or spy.date.duplicated().any() or spy.date.isna().any():
        raise ValueError('SPY dates missing, duplicated, or empty.')
    if not np.isfinite(spy.close).all() or (spy.close <= 0).any():
        raise ValueError('Invalid SPY adjusted closing prices.')
    if spy.date.min() > START + pd.Timedelta(days=14) or spy.date.max() < END - pd.Timedelta(days=7):
        raise ValueError('SPY prices must cover the original 2016-2025 period.')
    spy['daily_return_pct'] = spy.close.pct_change(fill_method=None) * 100
    spy['volatility_20d_annualized_pct'] = spy.daily_return_pct.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std(ddof=1) * np.sqrt(252)
    vol = spy.volatility_20d_annualized_pct
    train = vol.loc[(spy.date >= START) & (spy.date < TRAIN_END)].dropna()
    if len(train) < 1400 or len(spy) < 2400:
        raise ValueError('SPY history appears incomplete; restore the original historical data.')
    lo, hi = train.quantile([1/3, 2/3]).to_numpy()
    if not 0 < lo < hi:
        raise ValueError('Invalid volatility thresholds.')
    spy['regime'] = pd.cut(vol, [-np.inf, lo, hi, np.inf], labels=REGIMES, right=True)
    spy['split'] = np.where(spy.date < TRAIN_END, 'train', np.where(spy.date < TEST_START, 'validation', 'test'))
    thresholds = dict(market='SPY', volatility_window_days=VOL_WINDOW, annualization_days=252,
                      train_start=str(START.date()), train_end_inclusive='2021-12-31',
                      lower_quantile=1/3, upper_quantile=2/3, lower_threshold_pct=lo,
                      upper_threshold_pct=hi, n_training_volatility_dates=len(train))
    return spy, thresholds


def load_selected(out):
    chosen = pd.read_csv(out / 'best_configurations.csv')
    required = {'model', 'horizon_days', 'selected_input_window_days', 'feature_mode', 'validation_rmse_pp', 'job_tag'}
    if missing := required - set(chosen):
        raise ValueError(f'Missing selection columns: {sorted(missing)}')
    expected = {(m, h) for m in MODELS for h in HORIZONS}
    if len(chosen) != 24 or set(zip(chosen.model, chosen.horizon_days)) != expected:
        raise ValueError('Expected exactly 24 unique validation-selected model/horizon pairs.')
    if chosen[list(required)].isna().any().any() or not np.isfinite(chosen.validation_rmse_pp).all():
        raise ValueError('Missing/invalid selected configuration fields.')
    for r in chosen.itertuples():
        if r.selected_input_window_days not in (20, 60, 120) or r.feature_mode not in ('mi_16', 'mi_24', 'mi_32', 'all_196'):
            raise ValueError(f'Invalid configuration: {r.job_tag}')
        if r.job_tag != f'{r.model}_{r.horizon_days}d_w{r.selected_input_window_days}':
            raise ValueError(f'Inconsistent selected job tag: {r.job_tag}')
    return chosen


def load_predictions(out, row, tickers):
    path = out / 'predictions' / f'{row.job_tag}.csv'
    cols = KEYS + ['model', 'horizon_days', 'input_window_days', 'actual_return_pct', 'predicted_return_pct']
    f = pd.read_csv(path, usecols=cols, parse_dates=['origin_date', 'target_date'])
    if f[cols].isna().any().any() or not np.isfinite(f[['actual_return_pct', 'predicted_return_pct']]).all().all():
        raise ValueError(f'{path}: missing or invalid values')
    if not ((f.model == row.model) & (f.horizon_days == row.horizon_days) & (f.input_window_days == row.selected_input_window_days)).all():
        raise ValueError(f'{path}: metadata does not match selected configuration')
    if set(f.ticker) != set(ORIGINAL + STRESS):
        raise ValueError(f'{path}: expected full original 20-stock panel')
    f = f.loc[f.ticker.isin(tickers)].copy()
    if f.duplicated(['ticker', 'origin_date']).any():
        raise ValueError(f'{path}: duplicate stock/origin')
    if not ((f.origin_date >= TEST_START) & (f.target_date < END) & (f.target_date > f.origin_date)).all():
        raise ValueError(f'{path}: dates outside test boundaries')
    if not (f.groupby('origin_date').ticker.nunique() == len(tickers)).all() or not (f.groupby('origin_date').target_date.nunique() == 1).all():
        raise ValueError(f'{path}: incomplete or inconsistent daily panel')
    return f.sort_values(KEYS).reset_index(drop=True)


def group_metrics(f):
    y = f.actual_return_pct.to_numpy(dtype=float)
    p = f.predicted_return_pct.to_numpy(dtype=float)
    if not len(y):
        return dict(n_forecasts=0, n_dates=0, n_nonzero_actual=0, n_actual_up=0, n_actual_down=0,
                    **{k: np.nan for k in ('rmse', 'mae', 'da_pct', 'balanced_da_pct', 'up_recall_pct', 'down_recall_pct', 'baseline_zero_rmse', 'rmse_vs_zero_return_pct', 'always_up_da_pct', 'always_down_da_pct')})
    m = score(y, p)
    zero = float(np.sqrt(np.mean(y*y)))
    up, down = int((y > 0).sum()), int((y < 0).sum())
    nz = up + down
    return dict(n_forecasts=len(y), n_dates=f.origin_date.nunique(), n_nonzero_actual=nz,
                n_actual_up=up, n_actual_down=down,
                **{k: m[k] for k in ('rmse', 'mae', 'da_pct', 'balanced_da_pct', 'up_recall_pct', 'down_recall_pct')},
                baseline_zero_rmse=zero, rmse_vs_zero_return_pct=100*(1-m['rmse']/zero) if zero > 0 else np.nan,
                always_up_da_pct=100*up/nz if nz else np.nan, always_down_da_pct=100*down/nz if nz else np.nan)


def evaluate(out, chosen, spy, horizons, cohort):
    tickers = ORIGINAL + STRESS if cohort == 'all' else ORIGINAL
    rows = []
    lookup = spy.set_index('date').regime
    for h in horizons:
        reference = None
        for model in MODELS:
            row = chosen.loc[(chosen.model == model) & (chosen.horizon_days == h)].iloc[0]
            f = load_predictions(out, row, tickers)
            if reference is None:
                reference = f
            elif not reference[KEYS].equals(f[KEYS]) or not np.allclose(reference.actual_return_pct, f.actual_return_pct, rtol=0, atol=1e-7):
                raise ValueError(f'{row.job_tag}: keys or actual returns differ from other models at {h}d')
            f['regime'] = f.origin_date.map(lookup)
            if f.regime.isna().any():
                dates = f.loc[f.regime.isna(), 'origin_date'].unique()[:5]
                raise ValueError(f'{row.job_tag}: missing SPY regime on forecast origins {dates}; no forecasts were silently dropped.')
            overall = group_metrics(f)
            parts = []
            for regime in REGIMES:
                g = f.loc[f.regime == regime]
                m = group_metrics(g)
                parts.append(m)
                rows.append(dict(cohort=cohort, model=model, horizon_days=h, input_window_days=int(row.selected_input_window_days),
                                 feature_mode=row.feature_mode, job_tag=row.job_tag, regime=regime, n_stocks=len(tickers) if len(g) else 0,
                                 **m, status='descriptive' if len(g) else 'no_observations'))
            # A partition must reproduce the original full-sample metrics exactly (within rounding).
            if sum(m['n_forecasts'] for m in parts) != len(f) or sum(m['n_dates'] for m in parts) != overall['n_dates']:
                raise ValueError(f'{row.job_tag}: partition counts do not reconcile')
            nonempty = [m for m in parts if m['n_forecasts']]
            rmse = np.sqrt(sum(m['n_forecasts']*m['rmse']**2 for m in nonempty)/len(f))
            mae = sum(m['n_forecasts']*m['mae'] for m in nonempty)/len(f)
            if not np.allclose([rmse, mae], [overall['rmse'], overall['mae']], rtol=1e-10, atol=1e-10):
                raise ValueError(f'{row.job_tag}: metrics do not reconcile')
            if overall['n_nonzero_actual']:
                da = sum(m['n_nonzero_actual']*m['da_pct'] for m in parts if m['n_nonzero_actual'])/overall['n_nonzero_actual']
                if not np.isclose(da, overall['da_pct']):
                    raise ValueError(f'{row.job_tag}: DA does not reconcile')
            print(f'  {row.job_tag}: {len(f):,} forecasts; dates Low/Medium/High = ' + '/'.join(str(m['n_dates']) for m in parts))
    table = pd.DataFrame(rows)
    groups = table.groupby(['horizon_days', 'regime'])
    table['rmse_rank'] = groups.rmse.rank(method='min', ascending=True)
    table['da_rank'] = groups.da_pct.rank(method='min', ascending=False)
    return table


def summarize(table):
    rows = []
    for (h, model), g in table.groupby(['horizon_days', 'model'], sort=False):
        r = g.set_index('regime')
        low, high = r.loc['Low'], r.loc['High']
        rows.append(dict(cohort=low.cohort, model=model, horizon_days=h, job_tag=low.job_tag,
                         input_window_days=low.input_window_days, feature_mode=low.feature_mode,
                         low_n_dates=low.n_dates, medium_n_dates=r.loc['Medium','n_dates'], high_n_dates=high.n_dates,
                         low_rmse=low.rmse, high_rmse=high.rmse,
                         high_minus_low_rmse=high.rmse-low.rmse,
                         rmse_change_pct=100*(high.rmse/low.rmse-1) if low.rmse > 0 else np.nan,
                         low_da_pct=low.da_pct, high_da_pct=high.da_pct, high_minus_low_da_pp=high.da_pct-low.da_pct,
                         low_rmse_skill_pct=low.rmse_vs_zero_return_pct, high_rmse_skill_pct=high.rmse_vs_zero_return_pct,
                         high_minus_low_rmse_skill_pp=high.rmse_vs_zero_return_pct-low.rmse_vs_zero_return_pct,
                         low_rmse_rank=low.rmse_rank, medium_rmse_rank=r.loc['Medium','rmse_rank'], high_rmse_rank=high.rmse_rank,
                         low_da_rank=low.da_rank, medium_da_rank=r.loc['Medium','da_rank'], high_da_rank=high.da_rank))
    return pd.DataFrame(rows)


def charts(table, spy, thresholds, destination, horizons, cohort):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    destination.mkdir(parents=True, exist_ok=True)
    colors = ['#378D78', '#D6A044', '#B95858']
    test = spy.loc[spy.split == 'test']
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(test.date, test.volatility_20d_annualized_pct, color='#285C83', lw=1, label='SPY 20-day volatility')
    for key, color, label in [('lower_threshold_pct', colors[0], 'Training lower threshold'), ('upper_threshold_pct', colors[2], 'Training upper threshold')]:
        ax.axhline(thresholds[key], color=color, ls='--', label=f'{label}: {thresholds[key]:.2f}%')
    ax.set(title='SPY volatility at forecast origin | 2024–2025', ylabel='Annualized volatility (%)', xlabel='Date')
    ax.legend(fontsize=8); ax.grid(alpha=.2); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(destination/'spy_volatility_timeline.png', dpi=300); plt.close(fig)
    for metric, label, filename in [('rmse','RMSE (return percentage points)','rmse_by_regime.png'), ('da_pct','Directional accuracy (%)','da_by_regime.png')]:
        ncols = min(3, len(horizons)); nrows = (len(horizons)+ncols-1)//ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.8*ncols, 3.6*nrows+0.5), squeeze=False)
        for ax, h in zip(axes.flat, horizons):
            sub = table.loc[table.horizon_days == h].set_index(['model','regime'])
            x = np.arange(len(MODELS))
            for j, regime in enumerate(REGIMES):
                vals = [sub.loc[(m,regime),metric] for m in MODELS]
                ax.bar(x+(j-1)*.24, vals, width=.23, color=colors[j])
            if metric == 'da_pct': ax.set_ylim(0,100)
            ax.set(title=f'{h}-day horizon', ylabel=label, xticks=x, xticklabels=['XGB','LSTM','PatchTST','StockMixer'])
            ax.tick_params(axis='x', labelsize=8); ax.grid(axis='y',alpha=.2)
        for ax in list(axes.flat)[len(horizons):]: ax.axis('off')
        fig.suptitle(f'Selected models | {cohort} cohort | origin-date volatility regimes')
        fig.legend(handles=[Patch(color=c,label=r) for c,r in zip(colors,REGIMES)], loc='lower center', ncol=3)
        fig.tight_layout(rect=(0,.06,1,.94)); fig.savefig(destination/filename,dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(max(6,1.0*len(horizons)+2), 6))
    rank = table.pivot(index=['model','regime'], columns='horizon_days', values='rmse_rank').reindex(index=pd.MultiIndex.from_product([MODELS,REGIMES]),columns=horizons)
    # Discrete, muted blue palette: darker shades indicate better RMSE ranks.
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(['#203752', '#6E8DA8', '#A8B9CC', '#E1E5E9'])
    cmap.set_bad('#FFFFFF')
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
    im = ax.imshow(rank.to_numpy(dtype=float), cmap=cmap, norm=norm,
                   aspect='auto', interpolation='nearest')
    # Subtle white cell borders; no rank numbers inside the cells.
    ax.set_xticks(np.arange(-0.5, len(horizons), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rank), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(which='minor', bottom=False, left=False)
    ax.set(xticks=range(len(horizons)), xticklabels=[f'{h}d' for h in horizons],
           yticks=range(len(rank)), yticklabels=[f'{m} | {r}' for m,r in rank.index],
           title='RMSE rank within each horizon and regime')
    cbar = fig.colorbar(im, ax=ax, ticks=[1, 2, 3, 4], drawedges=True)
    cbar.set_label('RMSE rank')
    fig.tight_layout()
    fig.savefig(destination/'rmse_rank_heatmap.png', dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, default=ROOT/'outputs', help='Existing merged results folder')
    ap.add_argument('--prices', type=Path, default=ROOT/'data'/'processed'/'aligned_ohlcv.csv', help='Original adjusted historical CSV')
    ap.add_argument('--horizons', type=int, nargs='+', choices=HORIZONS, default=list(HORIZONS))
    ap.add_argument('--cohort', choices=['all','original'], default='all')
    ap.add_argument('--no-charts', action='store_true', help='Write CSVs only')
    args = ap.parse_args()
    out = args.output_dir.resolve(); horizons = sorted(set(args.horizons))
    chosen = load_selected(out)
    spy, thresholds = load_regimes(args.prices.resolve())
    print(f"Fixed SPY training thresholds: {thresholds['lower_threshold_pct']:.4f}% / {thresholds['upper_threshold_pct']:.4f}%")
    table = evaluate(out, chosen, spy, horizons, args.cohort)
    summary = summarize(table)
    dest = out/'volatility_robustness'
    if args.cohort == 'original': dest = dest/'original'
    if horizons != list(HORIZONS): dest = dest/('horizons_'+'_'.join(map(str,horizons)))
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([thresholds]).to_csv(dest/'volatility_thresholds.csv',index=False,float_format='%.10g')
    spy.to_csv(dest/'spy_volatility_regimes.csv',index=False,float_format='%.10g')
    table.to_csv(dest/'regime_metrics.csv',index=False,float_format='%.10g')
    summary.to_csv(dest/'robustness_summary.csv',index=False,float_format='%.10g')
    if not args.no_charts: charts(table,spy,thresholds,dest/'charts',horizons,args.cohort)
    print(f'Completed {len(summary)} selected configurations; {len(table)} evaluation rows ({(table.n_forecasts>0).sum()} nonempty).')
    print(f'Results: {dest}')
    print('All results are descriptive; long-horizon targets overlap. Regimes describe the forecast origin only.')
    if args.cohort == 'all': print('Caution: the additional 10 stocks were selected retrospectively; use --cohort original for sensitivity.')


if __name__ == '__main__':
    main()
