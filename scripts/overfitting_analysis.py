import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import config
from src.utils.integrity import read_json


def main():
    # Report training-validation gaps without comparing refit training loss to validation as if contemporaneous.
    out = config.OUTPUT_DIR
    rows = []
    test = pd.read_csv(out/'all_metrics.csv').set_index(['model','horizon_days','input_window_days'])
    baseline = pd.read_csv(out/'baseline_metrics.csv')
    for path in sorted((out/'jobs').glob('*/settings.json')):
        settings = read_json(path)
        tag = path.parent.name
        keys = {k: settings[k] for k in ('model','horizon_days','input_window_days','feature_mode','selected_features','selected_step')}
        d = pd.read_csv(out/'histories'/f'{tag}_development.csv')
        r = pd.read_csv(out/'histories'/f'{tag}_refit.csv')
        best, last = d.loc[d.step==settings['development_rerun_best_step']].iloc[0], d.iloc[-1]
        if len(r) != settings['selected_step'] or best.validation_rmse > d.validation_rmse.min()+1e-6:
            raise ValueError(f'Invalid history lengths or selected development checkpoint: {tag}')
        m,h,w = (keys[k] for k in ('model','horizon_days','input_window_days'))
        base = baseline[(baseline.model==m)&(baseline.horizon_days==h)&(baseline.input_window_days==w)&(baseline.baseline=='RandomWalk_ZeroReturn')].set_index('split')
        row = {**keys, 'job_tag':tag, 'best_development_step':int(best.step),
               'best_train_rmse':best.train_rmse, 'best_validation_rmse':best.validation_rmse,
               'train_validation_gap':best.validation_rmse-best.train_rmse,
               'last_train_rmse':last.train_rmse, 'last_validation_rmse':last.validation_rmse,
               'validation_increase_after_best_pct':100*(last.validation_rmse/best.validation_rmse-1) if best.validation_rmse else float('nan'),
               'refit_steps':len(r),'refit_final_train_rmse':r.train_rmse.iloc[-1],
               'selected_trial_rmse':settings['best_validation_rmse'],'test_rmse':test.loc[(m,h,w),'rmse'],
               'effective_development_batch_size':settings.get('effective_development_batch_size'),
               'effective_refit_batch_size':settings.get('effective_refit_batch_size'),
               'training_runtime_seconds_this_session':settings.get('training_runtime_seconds_this_session'),
               'status':settings.get('status','complete'),
               'training_rmse_definition':'full training prediction RMSE' if m=='XGBoost' else 'accumulated training mini-batch RMSE'}
        for phase,loss in [('validation',row['selected_trial_rmse']),('test',row['test_rmse'])]:
            z=base.loc[phase,'rmse'];row[f'{phase}_rmse_improvement_vs_zero_pct']=100*(1-loss/z) if z else float('nan')
        rows.append(row)
    result=pd.DataFrame(rows)
    if len(result)!=72:raise ValueError('Expected 72 histories')
    result.to_csv(out/'overfitting_summary.csv',index=False)
    result.drop(columns=['train_validation_gap','validation_increase_after_best_pct','test_rmse','validation_rmse_improvement_vs_zero_pct','test_rmse_improvement_vs_zero_pct']).to_csv(out/'training_summary.csv',index=False)
    print('Saved training and overfitting summaries for 72 configurations.')


if __name__=='__main__':
    main()
