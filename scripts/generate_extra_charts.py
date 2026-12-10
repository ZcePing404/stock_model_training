
import sys
import argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config

plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'font.size':10,'savefig.dpi':300})


def save(fig, path):
    # Save a white-background 300 DPI PNG and release memory.
    path.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(path,dpi=300,bbox_inches='tight');plt.close(fig)


def bar(table,path,title,ylabel):
    ax=table.plot.bar(figsize=(10,5),rot=0,color=[config.MODEL_COLORS.get(c,plt.get_cmap('tab10')(i%10)) for i,c in enumerate(table.columns)]);ax.set(title=f'{title}',ylabel=ylabel);ax.legend(fontsize=8);save(ax.figure,path)


def heat(table,path,title,label):
    fig,ax=plt.subplots(figsize=(max(7,len(table.columns)*.8),max(3,len(table)*.36)));im=ax.imshow(table.to_numpy(dtype=float),aspect='auto',cmap='viridis');ax.set_xticks(range(len(table.columns)),table.columns,rotation=35,ha='right');ax.set_yticks(range(len(table)),table.index);ax.set_title(f'{title}');fig.colorbar(im,ax=ax,label=label);save(fig,path)


def data_charts(out):
    """Use actual aligned data and selection records."""
    d=out/'charts'/'data';p=pd.read_csv(config.PROCESSED_DIR/'aligned_ohlcv.csv',parse_dates=['date']).pivot(index='date',columns='ticker',values='close')
    for ticker in p:
        fig,ax=plt.subplots(figsize=(10,4));ax.plot(p.index,p[ticker]);ax.set(title=f'{ticker} | historical adjusted close',ylabel='Adjusted price (USD)',xlabel='Trading date');save(fig,d/'historical_prices'/f'{ticker}.png')
    norm=p/p.iloc[0]*100;ax=norm.plot(figsize=(12,6),logy=True,colormap='tab20');ax.set(title='Normalized historical performance (log scale)',ylabel='Index (first date = 100)');ax.legend(ncol=4,fontsize=7);save(ax.figure,d/'normalized_performance.png')
    fig,ax=plt.subplots(figsize=(10,2));start=p.index.min();end=p.index.max()
    for label,a,b,c in [('Train',start,pd.Timestamp(config.TRAIN_END),'#7298bd'),('Validation',pd.Timestamp(config.TRAIN_END),pd.Timestamp(config.VALIDATION_END),'#c49a53'),('Test',pd.Timestamp(config.VALIDATION_END),end,'#3b8974')]:
        ax.axvspan(a,b,color=c,alpha=.8);ax.text(a+(b-a)/2,.5,label,ha='center',va='center',color='white')
    ax.set(xlim=(start,end),yticks=[],title='Chronological split (target dates also restricted)');save(fig,d/'split_timeline.png')
    audit=pd.read_csv(out/'preprocessing/feature_missing_audit.csv');fig,ax=plt.subplots(figsize=(8,4));cols=['missing_before','missing_after_ffill','missing_after'];ax.bar(['Before','After forward-fill','After warm-up zero-fill'],audit[cols].sum());ax.set(title='Original feature missing-value audit',ylabel='Stock-date-feature cells');save(fig,d/'missing_values.png')
    fs=pd.read_csv(out/'feature_selection_summary.csv');freq=fs[fs.phase=='refit'].groupby('feature').size().nlargest(30).sort_values();ax=freq.plot.barh(figsize=(9,8));ax.set(title='Most frequently selected features (all 72 refits)',xlabel='Number of configurations');save(ax.figure,d/'feature_frequency.png')
    # Top 20 charts generated during feature_selection.py, 12 phases/horizons.


def training_charts(out):
    """Keep trial-level and selected learning curves."""
    d=out/'charts'/'training';summary=pd.read_csv(out/'overfitting_summary.csv')
    import optuna
    for r in summary.itertuples():
        tag=r.job_tag;trial=pd.read_csv(out/'optuna'/f'trials_{tag}.csv');trial=trial[trial.state=='COMPLETE'].sort_values('number');fig,ax=plt.subplots(figsize=(8,4));ax.scatter(trial.number+1,trial.value,label='Trial RMSE',s=18);ax.plot(trial.number+1,trial.value.cummin(),label='Best so far');ax.axvline(config.N_STARTUP_TRIALS+.5,ls='--',color='gray',label='TPE starts (uninterrupted run)');ax.set(title=f'{tag} | Optuna history',xlabel='Trial number',ylabel='Validation RMSE (pp)');ax.legend();save(fig,d/'optuna'/f'{tag}.png')
        try:
            study=optuna.load_study(study_name=tag,storage=f"sqlite:///{(out/'optuna'/f'{tag}.db').resolve().as_posix()}")
            importance=optuna.importance.get_param_importances(study,evaluator=optuna.importance.FanovaImportanceEvaluator(seed=config.SEED));fig,ax=plt.subplots(figsize=(8,5));q=pd.Series(importance).sort_values();ax.barh(q.index,q.values);ax.set(title=f'{tag} | exploratory fANOVA importance',xlabel='Estimated relative importance');save(fig,d/'hyperparameter_importance'/f'{tag}.png')
        except (ValueError,RuntimeError,KeyError) as e: print(f'Importance unavailable for {tag}: {e}')
        for phase in ['development','refit']:
            history=pd.read_csv(out/'histories'/f'{tag}_{phase}.csv');fig,ax=plt.subplots(figsize=(8,4));ax.plot(history.step,history.train_rmse,label='Training RMSE');
            if phase=='development':ax.plot(history.step,history.validation_rmse,label='Validation RMSE');ax.axvline(history.loc[history.validation_rmse.idxmin(),'step'],ls='--',color='gray',label='Best recorded step')
            ax.set(title=f'{tag} | {phase}',xlabel='Boosting round' if r.model=='XGBoost' else 'Epoch',ylabel='RMSE (pp)');ax.legend();save(fig,d/phase/f'{tag}.png')
    b=pd.read_csv(out/'best_configurations.csv');sel=summary[summary.job_tag.isin(b.job_tag)];bar(sel.pivot(index='horizon_days',columns='model',values='train_validation_gap'),d/'generalization_gap.png','Selected models: training–validation gap','RMSE gap (pp)')
    bar(pd.crosstab(summary.model,summary.feature_mode),d/'feature_modes.png','Feature modes across 72 configurations','Count')


def forecast_charts(out):
    """Aggregate results over the full stock universe."""
    d=out/'charts'/'forecasting';best=pd.read_csv(out/'best_configurations.csv');allm=pd.read_csv(out/'all_metrics.csv');allm['job_tag']=allm.apply(lambda r:f"{r.model}_{int(r.horizon_days)}d_w{int(r.input_window_days)}",axis=1);m=allm[allm.job_tag.isin(best.job_tag)]
    for col,title in [('rmse','RMSE (pp)'),('mae','MAE (pp)'),('da_pct','Directional accuracy (%)'),('balanced_da_pct','Balanced directional accuracy (%)')]:bar(m.pivot(index='horizon_days',columns='model',values=col),d/f'{col}.png',f'Validation-selected models | {title}',title)
    for h,g in m.groupby('horizon_days'):
        bar(g.set_index('model')[['up_recall_pct','down_recall_pct']],d/f'recall_{h}d.png',f'{h}d | UP and DOWN recall','Recall (%)')
        bar(g.set_index('model')[['actual_up_pct','predicted_up_pct']],d/f'up_percentage_{h}d.png',f'{h}d | actual vs predicted UP','Percentage (%)')
        bar(g.set_index('model')[['actual_return_std_pp','predicted_return_std_pp']],d/f'variability_{h}d.png',f'{h}d | return variability','Standard deviation (pp)')
        s=pd.read_csv(out/'per_stock_metrics.csv');s=s[s.horizon_days==h].merge(best[['model','horizon_days','selected_input_window_days']],on=['model','horizon_days']);s=s[s.input_window_days==s.selected_input_window_days];heat(s.pivot(index='ticker',columns='model',values='rmse'),d/f'per_stock_rmse_{h}d.png',f'{h}d | per-stock RMSE','RMSE (pp)')
    for model,g in allm.groupby('model'):
        bar(g.pivot(index='horizon_days',columns='input_window_days',values='rmse'),d/f'windows_{model}.png',f'{model} | separately optimized windows','RMSE (pp)')
    bar(m.pivot(index='horizon_days',columns='model',values='rmse_vs_zero_return_pct'),d/'zero_baseline.png','RMSE improvement vs zero return','Improvement (%)')
    bar(m.pivot(index='horizon_days',columns='model',values='rmse_vs_historical_mean_pct'),d/'mean_baseline.png','RMSE improvement vs historical mean','Improvement (%)')


def report_line_charts(out):
    """Chapter 5 figures using validation-selected configurations only."""
    best = pd.read_csv(out / 'best_configurations.csv')
    metrics = pd.read_csv(out / 'all_metrics.csv')
    metrics['job_tag'] = metrics.apply(lambda r: f"{r.model}_{int(r.horizon_days)}d_w{int(r.input_window_days)}", axis=1)
    selected = metrics[metrics.job_tag.isin(best.job_tag)]
    horizons = [1, 5, 21, 63, 126, 252]
    models = ['XGBoost', 'LSTM', 'PatchTST', 'StockMixer']

    def make_line_chart(table, ylabel, baseline, filename, xlabel='Forecast horizon (trading days)'):
        if np.isinf(table.to_numpy()).any():
            raise ValueError(f'Infinite values for {filename}')
        if table.isna().any().any():
            print(f'{filename}: undefined values are omitted from the plotted lines.')
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for model in models:
            ax.plot(range(len(horizons)), table[model], marker='o', linewidth=1.8, markersize=6, label=model)
        ax.axhline(baseline, color='grey', linewidth=1)
        ax.set(xticks=range(len(horizons)), xticklabels=horizons, xlabel=xlabel, ylabel=ylabel)
        ax.grid(False)
        ax.legend(ncol=2, loc='upper left')
        path = out / 'charts' / 'chapter5' / filename
        save(fig, path)
        print(f'Saved {path}')

    for col, ylabel, baseline, filename in [
        ('balanced_da_pct', 'Balanced DA (%)', 50, 'figure_5_05_balanced_da.png'),
        ('rmse_vs_zero_return_pct', 'RMSE improvement (%)', 0, 'figure_5_06_rmse_improvement_zero.png'),
    ]:
        table = selected.pivot(index='horizon_days', columns='model', values=col).reindex(index=horizons, columns=models)
        make_line_chart(table, ylabel, baseline, filename)

    rank_ic = pd.read_csv(out / 'cross_stock_ranking' / 'rank_ic_summary.csv')
    rank_ic = rank_ic[rank_ic['job_tag'].isin(best['job_tag'])]
    table = rank_ic.pivot(index='horizon_days', columns='model', values='mean_rank_ic_common_dates').reindex(index=horizons, columns=models)
    make_line_chart(table, 'Mean Rank IC (common dates)', 0, 'figure_5_09_rank_ic_common_dates.png', xlabel='Horizon (trading days)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--chapter5-only', action='store_true', help='Generate only Chapter 5 line charts (Figures 5.5, 5.6 and 5.9)')
    args = parser.parse_args()
    report_line_charts(config.OUTPUT_DIR)
    if not args.chapter5_only:
        data_charts(config.OUTPUT_DIR); training_charts(config.OUTPUT_DIR); forecast_charts(config.OUTPUT_DIR)

if __name__=='__main__':main()
