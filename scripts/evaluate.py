import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import config
from src.data.panel import load_panel
from src.evaluation.metrics import score, baseline_scores, nonoverlapping_mask, historical_mean
from src.utils.integrity import read_json


def forecast_scores(actual, prediction, mean):
    # Return forecasting metrics, with skill relative to the same sample baselines.
    result = score(actual, prediction)
    for key, baseline in [('zero_return', np.zeros_like(actual)), ('historical_mean', mean)]:
        rmse = score(actual, baseline)['rmse']
        result[f'rmse_vs_{key}_pct'] = 100*(1-result['rmse']/rmse) if rmse else np.nan
    return result


def main():
    # Write compact evaluation tables instead of duplicate per-job metric exports.
    panel=load_panel(); out=config.OUTPUT_DIR
    metrics=[]; baseline=[]; individual=[]; overlap=[]; validation=[]; settings_rows=[]; features=[]; tuning=[]
    for path in sorted((out/'jobs').glob('*/settings.json')):
        s=read_json(path);tag=path.parent.name;h,w=s['horizon_days'],s['input_window_days'];idx=panel.indices(h,w);te=idx['test']
        f=pd.read_csv(out/'predictions'/f'{tag}.csv',parse_dates=['origin_date','target_date']);meta=panel.meta(te,h)
        if not f[['ticker','origin_date','target_date']].equals(meta[['ticker','origin_date','target_date']]):raise ValueError(f'{tag}: forecast keys differ')
        for col in ('actual_return_pct','origin_adj_close','actual_target_adj_close'):
            if not np.allclose(f[col],meta[col],rtol=1e-6,atol=1e-6):raise ValueError(f'{tag}: {col} differs')
        if not ((f.model==s['model'])&(f.horizon_days==h)&(f.input_window_days==w)).all():raise ValueError(f'{tag}: prediction metadata differs')
        actual=f.actual_return_pct.to_numpy();pred=f.predicted_return_pct.to_numpy()
        if not np.isfinite(pred).all():raise ValueError(f'{tag}: nonfinite predictions')
        mean=historical_mean(panel,idx['refit'],te,h)
        info={k:s[k] for k in ['model','horizon_days','input_window_days','feature_mode','selected_features','selected_step']}
        metrics.append({**info,**forecast_scores(actual,pred,mean)})
        bt=baseline_scores(panel,idx['refit'],te,h,'test');bv=baseline_scores(panel,idx['train'],idx['validation'],h,'validation')
        baseline.extend({**info,**b} for b in bt+bv)
        validation.append(read_json(path.parent/'validation.json'))
        for ticker in panel.tickers:
            mask=f.ticker.eq(ticker).to_numpy();individual.append({**info,'ticker':ticker,**forecast_scores(actual[mask],pred[mask],mean[mask])})
        mask=nonoverlapping_mask(te,panel.n_stocks,h)
        overlap.append({**info,'n_dates':int(mask.sum()//panel.n_stocks),**forecast_scores(actual[mask],pred[mask],mean[mask])})
        settings_rows.append({**info,'job_tag':tag,'validation_rmse_pp':s['best_validation_rmse'],'parameters_json':json.dumps(s['parameters'],sort_keys=True)})
        for phase,ranking_phase in [('development','train'),('refit','refit')]:
            rank=pd.read_csv(config.PROCESSED_DIR/f'mi_{h}d_{ranking_phase}.csv').reset_index().set_index('feature')
            names=s[phase+'_selected_features']
            for position,name in enumerate(names):
                features.append({**info,'job_tag':tag,'phase':phase,'feature':name,'input_position':position,'mi_rank':int(rank.loc[name,'index'])+1,'mi_score':rank.loc[name,'mi_score'],'phase_feature_count':len(names)})
        trials=pd.read_csv(out/'optuna'/f'trials_{tag}.csv');trials.insert(0,'job_tag',tag);trials.insert(1,'model',s['model']);trials.insert(2,'horizon_days',h);trials.insert(3,'input_window_days',w);trials['winner']=trials.number==s['optuna_trial'];tuning.append(trials)
    if len(metrics)!=72:raise ValueError('Expected all 72 jobs')
    candidates=pd.DataFrame(settings_rows)
    wins=candidates.sort_values(['validation_rmse_pp','input_window_days'],kind='stable').drop_duplicates(['model','horizon_days']).rename(columns={'input_window_days':'selected_input_window_days'})
    for name,rows in [('all_metrics',metrics),('baseline_metrics',baseline),('per_stock_metrics',individual),('low_overlap_metrics',overlap),('validation_metrics',validation),('feature_selection_summary',features)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    wins.to_csv(out/'best_configurations.csv',index=False)
    pd.concat(tuning,ignore_index=True).to_csv(out/'optuna_summary.csv',index=False)
    print('Evaluated 72 configurations; selected 24 windows by tuning validation RMSE.')


if __name__=='__main__':
    main()
