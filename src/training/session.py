from pathlib import Path
import platform
import torch
import importlib.metadata as metadata
from tqdm.auto import tqdm
import pandas as pd
import config
from src.data.panel import load_panel
from src.utils.integrity import read_json,write_json,verify,sha,pack,extract
from src.training.engine import run_one


def versions():
    """Record environment versions (not a guarantee of bitwise reproducibility)."""
    return {n:metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','torch','xgboost','optuna','tqdm']} | {'python':platform.python_version()}


def prepare(model, output_dir, resume_zip=None):
    """Verify the training-only input and restore a compatible model checkpoint."""
    manifest=read_json(config.ROOT/'input_manifest.json');verify(config.ROOT,manifest['package_hashes'])
    if (manifest['model_schema_version'],manifest['feature_count'],manifest['trials'],manifest['startup'])!=(config.MODEL_SCHEMA_VERSION,config.FEATURE_COUNT,config.N_TRIALS_PER_WINDOW,config.N_STARTUP_TRIALS):raise ValueError('Wrong training package')
    panel=load_panel()
    if panel.dates[-1]>=pd.Timestamp(config.VALIDATION_END):raise ValueError('Test data found in Kaggle input')
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    signature=dict(model=model,input_manifest_sha256=sha(config.ROOT/'input_manifest.json'),model_schema_version=config.MODEL_SCHEMA_VERSION,versions=versions(),seed=config.SEED,device='cpu' if model=='XGBoost' else 'cuda',hardware=platform.machine() if model=='XGBoost' else torch.cuda.get_device_name(0))
    if resume_zip:
        if any(out.iterdir()):raise ValueError('Use an empty result workspace when restoring a ZIP')
        extract(resume_zip,out)
        hashes=read_json(out/'artifact_hashes.json')
        if {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()} != set(hashes)|{'artifact_hashes.json'}:raise ValueError('Checkpoint file list differs from manifest')
        verify(out,hashes)
    stamp=out/'training_manifest.json'
    if stamp.exists() and read_json(stamp)!=signature:raise ValueError('Incompatible checkpoint/environment; do not mix incompatible training runs')
    if not stamp.exists() and any(out.iterdir()):raise ValueError('Unverified output directory')
    write_json(stamp,signature)
    return panel,out


def export_results(out,archive):
    """Export only model artifacts and logs, never input data or source code."""
    settings=[read_json(p) for p in sorted((out/'jobs').glob('*/settings.json'))]
    pd.DataFrame(settings).to_csv(out/'training_summary.csv',index=False)
    files=[p for sub in ('jobs','models','histories','optuna') for p in (out/sub).rglob('*') if p.is_file() and p.suffix in {'.csv','.json','.db','.pt','.npz'}]
    files += [out/'training_summary.csv',out/'training_manifest.json']
    write_json(out/'artifact_hashes.json',{p.relative_to(out).as_posix():sha(p) for p in files})
    pack(archive,out,files+[out/'artifact_hashes.json'])


def train_configurations(panel, model, horizons, windows, out, archive):
    """Train only the notebook's model with persistent trial checkpoints."""
    if not set(horizons)<=set(config.HORIZONS) or not set(windows)<=set(config.WINDOWS):raise ValueError('Invalid horizon/window')
    jobs=[(h,w) for h in horizons for w in windows]
    checkpoint=lambda: export_results(out,archive)
    with tqdm(jobs,desc=model+' configurations',position=0) as bar:
        for h,w in bar:
            bar.set_postfix(horizon=h,window=w)
            run_one(panel,model,h,w,out,checkpoint)
    checkpoint()
