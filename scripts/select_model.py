import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import config
from src.utils.integrity import write_json


def main():
    out = config.OUTPUT_DIR;
    b = pd.read_csv(out / 'best_configurations.csv');
    base = pd.read_csv(out / 'baseline_metrics.csv');
    z = base[(base.split == 'validation') & (base.baseline == 'RandomWalk_ZeroReturn')].rename(columns={'input_window_days': 'selected_input_window_days', 'rmse': 'zero_validation_rmse'})
    z = b.merge(z[['model', 'horizon_days', 'selected_input_window_days', 'zero_validation_rmse']], on=['model', 'horizon_days', 'selected_input_window_days'], validate='one_to_one')
    z['relative_validation_rmse'] = z.validation_rmse_pp / z.zero_validation_rmse
    if len(z) != 24 or not np.isfinite(z.relative_validation_rmse).all() or (z.zero_validation_rmse <= 0).any():
        raise ValueError('Incomplete architecture comparison')
    ranks = z.groupby('model').relative_validation_rmse.mean().reindex(config.MODELS).sort_values(kind='stable').rename('mean_relative_validation_rmse').reset_index()
    ranks['rank'] = range(1, 5)
    ranks.to_csv(out / 'architecture_selection.csv', index=False)
    z.to_csv(out / 'architecture_selection_details.csv', index=False)
    winner = ranks.model.iloc[0]
    write_json(out / 'representative_model.json', 
               {'architecture': winner, 
                'model_schema_version': config.MODEL_SCHEMA_VERSION, 
                'criterion': 'Equal-weight mean relative validation RMSE across six horizons; lower is better; selection does not use test results', 
                'models': {str(r.horizon_days): {'job_tag': r.job_tag, 'model_directory': 'models/' + r.job_tag, 'settings': 'jobs/' + r.job_tag + '/settings.json'} for r in b[b.model == winner].itertuples()}, 
                'note': 'Validation-based selection; not guaranteed to dominate all test metrics.'})

    if (out / 'portfolio/portfolio_metrics.csv').is_file():
        t = pd.read_csv(out / 'all_metrics.csv').rename(columns={'input_window_days':'selected_input_window_days'});f=b.merge(t,on=['model','horizon_days','selected_input_window_days']);rank=pd.read_csv(out / 'cross_stock_ranking/rank_ic_summary.csv');f=f.merge(rank[['model','horizon_days','mean_rank_ic']],on=['model','horizon_days']);p=pd.read_csv(out / 'portfolio/portfolio_metrics.csv');p=p.rename(columns={'experiment':'configuration'}) if 'configuration' not in p else p;p=p[(p.cost_bps==config.BASE_BPS)&(p.period=='matched')].rename(columns={'strategy':'model'});summary=f.merge(p,on=['model','horizon_days'])
        for metric,ascending in [('rmse',True),('da_pct',False),('mean_rank_ic',False),('cumulative_return_pct',False),('annualized_sharpe',False)]:
            summary[metric+'_rank']=summary.groupby('configuration')[metric].rank(method='min',ascending=ascending)
        summary.to_csv(out / 'forecast_portfolio_summary.csv',index=False)
    else:
        print('Portfolio results not present; skipping combined summary.')
    ax=ranks.set_index('model').mean_relative_validation_rmse.plot.bar(figsize=(8,4),rot=0);ax.set(ylabel='Mean relative validation RMSE',title='Representative architecture selection');ax.figure.tight_layout();ax.figure.savefig(out/'representative_model_summary.png',dpi=300);plt.close(ax.figure)
    print('Selected by validation only:',winner)

if __name__=='__main__':main()
