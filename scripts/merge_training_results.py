import sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import config
from src.utils.integrity import extract, sha, read_json, verify, write_json


def main():
    stamp=config.KAGGLE_INPUT_DIR/'input_manifest.json';manifest=read_json(stamp);verify(config.ROOT,manifest['local_hashes'])
    versions=[]
    with tempfile.TemporaryDirectory() as temp:
        stage=Path(temp)/'merged';stage.mkdir()
        for model in config.MODELS:
            archive=config.KAGGLE_RESULTS_DIR/f'{model.lower()}_training_results.zip'
            root=Path(temp)/model;extract(archive,root)
            verify(root,read_json(root/'artifact_hashes.json'))
            sig=read_json(root/'training_manifest.json')
            if sig['model']!=model or sig['model_schema_version']!=config.MODEL_SCHEMA_VERSION or sig['input_manifest_sha256']!=sha(stamp):raise ValueError(f'{model}: incompatible training input')
            versions.append(sig)
            tags={f'{model}_{h}d_w{w}' for h in config.HORIZONS for w in config.WINDOWS}
            if {p.parent.name for p in (root/'jobs').glob('*/settings.json')}!=tags:raise ValueError(f'{model}: missing or unexpected jobs')
            for tag in sorted(tags):
                settings=read_json(root/'jobs'/tag/'settings.json')
                if settings['total_study_trials']!=config.N_TRIALS_PER_WINDOW or settings['model_schema_version']!=config.MODEL_SCHEMA_VERSION:raise ValueError(f'{tag}: wrong trial budget or schema')
                trials=pd.read_csv(root/'optuna'/f'trials_{tag}.csv');valid=trials[trials.state=='COMPLETE']
                if settings['model']!=model or tag!=f"{model}_{settings['horizon_days']}d_w{settings['input_window_days']}":raise ValueError(f'{tag}: mismatched settings')
                if len(valid)!=config.N_TRIALS_PER_WINDOW or set(valid.params_feature_mode)!=set(config.FEATURE_MODES):raise ValueError(f'{tag}: trial mismatch')
                if 'user_attrs_sampling_phase' not in valid or valid.user_attrs_sampling_phase.value_counts().to_dict()!={'adaptive_tpe':config.N_TRIALS_PER_WINDOW-config.N_STARTUP_TRIALS,'startup':config.N_STARTUP_TRIALS}:raise ValueError(f'{tag}: wrong sampler phases')
                if abs(valid.value.min()-settings['best_validation_rmse'])>1e-6:raise ValueError(f'{tag}: best trial mismatch')
                required=[root/'jobs'/tag/'validation.json',root/'models'/tag/('model.json' if model=='XGBoost' else 'model.pt'),root/'histories'/f'{tag}_development.csv',root/'histories'/f'{tag}_refit.csv',root/'optuna'/f'{tag}.db']
                if model!='XGBoost':required.append(root/'models'/tag/'scaler.npz')
                for p in required:
                    if not p.is_file():raise FileNotFoundError(p)
                winner=valid.loc[valid.number==settings['optuna_trial']]
                if len(winner)!=1 or int(winner.user_attrs_selected_step.iloc[0])!=settings['selected_step']:raise ValueError(f'{tag}: wrong selected step')
                dev=pd.read_csv(root/'histories'/f'{tag}_development.csv');ref=pd.read_csv(root/'histories'/f'{tag}_refit.csv')
                selected=dev.loc[dev.step==settings['development_rerun_best_step'],'validation_rmse']
                if len(ref)!=settings['selected_step'] or len(selected)!=1 or selected.iloc[0]>dev.validation_rmse.min()+1e-6:raise ValueError(f'{tag}: invalid histories')
            for sub in ['jobs','models','histories','optuna']:
                for p in (root/sub).rglob('*'):
                    if p.is_file():
                        target=stage/p.relative_to(root)
                        if target.exists():raise ValueError('Duplicate merged artifact')
                        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        # Only merge after every archive passes validation.
        for sub in ['jobs','models','histories','optuna']:
            target=config.OUTPUT_DIR/sub
            if target.exists():raise FileExistsError(f'{target}: existing merged results; use a clean output folder')
        for sub in ['jobs','models','histories','optuna']:shutil.move(str(stage/sub),config.OUTPUT_DIR/sub)
    write_json(config.OUTPUT_DIR/'merged_manifest.json',{'input_manifest_sha256':sha(stamp),'models':versions,'completed_jobs':72})
    print('Merged 72 jobs and 2,160 trials.')

if __name__=='__main__':main()
