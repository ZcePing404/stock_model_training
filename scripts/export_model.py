import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.utils.integrity import read_json, sha, verify, write_json
from scripts.import_saved_results import schema, LEGACY_SCHEMA


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--destination', type=Path, default=config.ROOT/'exports'/'stock')
    args=ap.parse_args()
    out=config.OUTPUT_DIR
    chosen=read_json(out/'representative_model.json')
    if chosen['architecture']!='XGBoost' or set(chosen['models'])!={str(h) for h in config.HORIZONS}:
        raise ValueError('Export requires the six selected XGBoost models')
    if schema(chosen) not in (config.MODEL_SCHEMA_VERSION,LEGACY_SCHEMA): raise ValueError('Unknown selection schema')
    evaluation=read_json(out/'evaluation_manifest.json')
    if schema(evaluation) not in (config.MODEL_SCHEMA_VERSION,LEGACY_SCHEMA): raise ValueError('Unknown artifact schema')
    if evaluation['completed_jobs']!=72: raise ValueError('Incomplete evaluation')
    import pandas as pd
    for name in ('best_configurations.csv','merged_manifest.json'):
        if evaluation['hashes'].get(name)!=sha(out/name):raise ValueError(f'Unverified selection source: {name}')
    selected=pd.read_csv(out/'best_configurations.csv')
    selected=selected[selected.model=='XGBoost']
    if len(selected)!=len(config.HORIZONS) or set(selected.job_tag)!={entry['job_tag'] for entry in chosen['models'].values()}:raise ValueError('Export selection differs from validation-selected XGBoost jobs')
    merged=read_json(out/'merged_manifest.json')
    if merged['input_manifest_sha256']!=evaluation['input_manifest_sha256']: raise ValueError('Training identity mismatch')
    training=next(m for m in merged['models'] if m['model']=='XGBoost')
    if training['input_manifest_sha256']!=evaluation['input_manifest_sha256']: raise ValueError('Model training identity mismatch')
    # The full feature order is recoverable from an all-feature saved configuration.
    full=[]
    for p in sorted((out/'jobs').glob('XGBoost_*/settings.json')):
        s=read_json(p)
        if s['feature_mode']==f'all_{config.FEATURE_COUNT}':
            name=p.relative_to(out).as_posix()
            if evaluation['hashes'].get(name)!=sha(p): raise ValueError(f'Unverified settings {name}')
            full.append(s['refit_selected_features'])
    if not full or len(full[0])!=config.FEATURE_COUNT or len(set(full[0]))!=config.FEATURE_COUNT or any(x!=full[0] for x in full):
        raise ValueError('Cannot establish ordered feature schema')
    names=full[0]
    if config.FEATURES_FILE.exists():
        import pandas as pd
        actual=pd.read_csv(config.FEATURES_FILE).sort_values('feature_index').feature.tolist()
        if actual!=names: raise ValueError('Local feature list differs from saved feature schema')
    from xgboost import Booster
    import importlib.metadata as metadata
    destination=args.destination.resolve()
    if destination.exists() and any(destination.iterdir()): raise FileExistsError(f'{destination}: back up the existing export first')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix='stock_export_') as temp:
        stage=Path(temp)/'stock';stage.mkdir()
        entries={}
        for h in config.HORIZONS:
            entry=chosen['models'][str(h)];tag=entry['job_tag']
            if tag not in {f'XGBoost_{h}d_w{w}' for w in config.WINDOWS}:raise ValueError(f'Invalid tag: {tag}')
            model_path=f'models/{tag}/model.json';settings_path=f'jobs/{tag}/settings.json'
            if entry['settings']!=settings_path or entry['model_directory']!=f'models/{tag}':raise ValueError('Unexpected model paths')
            for name in (model_path,settings_path):
                if evaluation['hashes'].get(name)!=sha(out/name):raise ValueError(f'Artifact integrity failure: {name}')
            s=read_json(out/settings_path);cols=s['refit_selected_features'];mode=s['feature_mode'];w=s['input_window_days']
            count=config.FEATURE_COUNT if mode==f'all_{config.FEATURE_COUNT}' else int(mode.split('_')[1])
            if (schema(s)!=schema(evaluation) or s['model']!='XGBoost' or s['horizon_days']!=h or tag!=f'XGBoost_{h}d_w{w}' or mode not in config.FEATURE_MODES or s['selected_features']!=count or len(cols)!=count or len(set(cols))!=count or not set(cols)<=set(names) or s['status']!='complete'):
                raise ValueError(f'Invalid model settings: {tag}')
            model=Booster();model.load_model(str(out/model_path))
            expected=5*count+len(config.TICKERS)
            if model.num_features()!=expected or model.num_boosted_rounds()!=s['selected_step']:raise ValueError(f'Unexpected model dimensions or boosting rounds: {tag}')
            folder=stage/f'return_{h}d';folder.mkdir()
            shutil.copy2(out/model_path,folder/'model.json');shutil.copy2(out/settings_path,folder/'settings.json')
            entries[str(h)]={'job_tag':tag,'model':f'return_{h}d/model.json','settings':f'return_{h}d/settings.json','input_window_days':w,'feature_mode':mode,'input_columns':expected,'selected_step':s['selected_step'],'refit_selected_features':cols}
        files={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}
        manifest=dict(model_schema_version=config.MODEL_SCHEMA_VERSION,source_schema=schema(evaluation),architecture='XGBoost',ticker_order=config.TICKERS,market_reference=config.MARKET_TICKER,
            feature_count=config.FEATURE_COUNT,feature_names=names,feature_schema_sha256=hashlib.sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest(),
            target='adjusted close cumulative simple return',return_unit='percentage_points',horizon_unit='trading_days',training_cutoff_exclusive=config.VALIDATION_END,
            input_representation=['last','middle','first','window_mean','window_std','ticker_one_hot'],training_environment=training['versions'],export_xgboost_version=metadata.version('xgboost'),
            source_training_manifest_sha256=evaluation['input_manifest_sha256'],portfolio_defaults=dict(horizon_days=126,rebalance='monthly',covariance_window_days=252,max_stock_weight=.2,transaction_cost_bps=10),models=entries,hashes=files)
        write_json(stage/'manifest.json',manifest);verify(stage,files)
        if destination.exists():destination.rmdir()
        stage.replace(destination)
    print('Exported six checked model/settings pairs to',destination)

if __name__=='__main__':main()
