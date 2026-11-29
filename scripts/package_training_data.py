import sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import config
import numpy as np
from src.data.panel import load_panel
from src.utils.integrity import sha, write_json, pack


def main():
    if (config.KAGGLE_INPUT_DIR/'input_manifest.json').exists() or (config.KAGGLE_INPUT_DIR/'stock_training_input.zip').exists():
        raise FileExistsError('Existing training package. Preserve the original manifest and checkpoint identity; use a clean copy for a new run.')
    panel=load_panel()
    with tempfile.TemporaryDirectory() as tmp:
        stage=Path(tmp)
        paths=['config.py','requirements-kaggle.txt','src/__init__.py','src/data/__init__.py','src/data/panel.py','src/features/__init__.py','src/features/mi.py','src/evaluation/__init__.py','src/evaluation/metrics.py','src/utils/__init__.py','src/utils/integrity.py']
        paths += [p.relative_to(config.ROOT).as_posix() for sub in ['models','training'] for p in (config.ROOT/'src'/sub).glob('*.py')]
        paths += ['data/raw/model_tickers.json','data/processed/feature_list.csv']+[f'data/processed/mi_{h}d_{phase}.csv' for h in config.HORIZONS for phase in ['train','refit']]
        for name in paths:
            p=stage/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(config.ROOT/name,p)
        n=int((panel.dates<config.VALIDATION_END).sum())
        np.savez_compressed(stage/'data/processed/panel_features.npz',features=panel.x[:n],prices=panel.prices[:n],dates=panel.dates[:n].to_numpy(dtype='datetime64[ns]'),tickers=np.asarray(panel.tickers),feature_names=np.asarray(panel.names),min_origin_idx=panel.min_origin_idx)
        files=[p for p in stage.rglob('*') if p.is_file()]
        local_paths=['config.py','data/processed/panel_features.npz','data/processed/aligned_ohlcv.csv','data/raw/stock_prices.csv']+ [p for p in paths if p!='config.py' and p!='data/processed/panel_features.npz']
        manifest=dict(model_schema_version=config.MODEL_SCHEMA_VERSION,feature_count=config.FEATURE_COUNT,trials=config.N_TRIALS_PER_WINDOW,startup=config.N_STARTUP_TRIALS,last_training_date=str(panel.dates[n-1].date()),package_hashes={p.relative_to(stage).as_posix():sha(p) for p in files},local_hashes={p:sha(config.ROOT/p) for p in local_paths})
        write_json(stage/'input_manifest.json',manifest)
        write_json(config.KAGGLE_INPUT_DIR/'input_manifest.json',manifest)
        archive=config.KAGGLE_INPUT_DIR/'stock_training_input.zip'
        pack(archive,stage,files+[stage/'input_manifest.json'])
        print('Created',archive,'last training date',manifest['last_training_date'])

if __name__=='__main__':main()
