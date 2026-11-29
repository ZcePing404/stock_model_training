import argparse, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.utils.integrity import extract, pack, read_json, sha, verify, write_json

TABLES = ('all_metrics','best_configurations','validation_metrics','baseline_metrics',
          'per_stock_metrics','low_overlap_metrics','feature_selection_summary','optuna_summary',
          'training_summary','overfitting_summary')
SUBDIRS = ('jobs','models','histories','optuna','predictions',
           'volatility_robustness','cross_stock_ranking','charts')
REQUIRED = (
    'volatility_robustness/volatility_thresholds.csv',
    'volatility_robustness/spy_volatility_regimes.csv',
    'volatility_robustness/regime_metrics.csv',
    'volatility_robustness/robustness_summary.csv',
    'cross_stock_ranking/daily_rank_ic.csv',
    'cross_stock_ranking/rank_ic_summary.csv'
)


def allowed(name):
    p = Path(name)
    return (not p.is_absolute() and '..' not in p.parts and '\\' not in name
            and (name in {'merged_manifest.json','inference_environment.json',*(t+'.csv' for t in TABLES)}
                 or (len(p.parts)>1 and p.parts[0] in SUBDIRS
                     and p.suffix in {'.csv','.json','.db','.pt','.npz','.png'})))


def validate_output(root, stamp):
    import pandas as pd
    meta = read_json(root/'merged_manifest.json')
    if meta['input_manifest_sha256'] != sha(stamp) or meta['completed_jobs'] != 72:
        raise ValueError('Evaluation does not match the original training manifest')
    if {s['model'] for s in meta['models']} != set(config.MODELS) or any(s['model_schema_version'] != config.MODEL_SCHEMA_VERSION for s in meta['models']):
        raise ValueError('Wrong model set or schema')
    tags = {f'{m}_{h}d_w{w}' for m in config.MODELS for h in config.HORIZONS for w in config.WINDOWS}
    if {p.stem for p in (root/'predictions').glob('*.csv')} != tags or {p.parent.name for p in (root/'jobs').glob('*/settings.json')} != tags:
        raise ValueError('Expected exactly 72 predictions and completed settings')
    for tag in tags:
        for name in (f'jobs/{tag}/settings.json', f'jobs/{tag}/validation.json',
                     f'histories/{tag}_development.csv', f'histories/{tag}_refit.csv',
                     f'optuna/{tag}.db', f'optuna/trials_{tag}.csv',
                     f'models/{tag}/'+('model.json' if tag.startswith('XGBoost_') else 'model.pt')):
            if not (root/name).is_file(): raise FileNotFoundError(name)
        if not tag.startswith('XGBoost_') and not (root/f'models/{tag}/scaler.npz').is_file():
            raise FileNotFoundError(f'{tag}: scaler missing')
    for name in (*REQUIRED, *(t+'.csv' for t in TABLES), 'inference_environment.json'):
        if not (root/name).is_file(): raise FileNotFoundError(name)
    for name, n in [('all_metrics',72),('best_configurations',24),('overfitting_summary',72)]:
        if len(pd.read_csv(root/(name+'.csv'))) != n: raise ValueError(f'Incomplete {name}')
    if not list((root/'charts/forecasting').glob('*.png')):
        raise ValueError('Forecast charts are missing')


def export_evaluation(archive):
    out = config.OUTPUT_DIR
    stamp = config.KAGGLE_INPUT_DIR/'input_manifest.json'
    verify(config.ROOT, read_json(stamp)['local_hashes'])
    validate_output(out, stamp)
    files = [p for p in out.rglob('*') if p.is_file() and allowed(p.relative_to(out).as_posix())]
    # Only results, not stock data, source code, dependencies or preprocessing inputs.
    meta = {'model_schema_version':config.MODEL_SCHEMA_VERSION, 'input_manifest_sha256':sha(stamp),
            'completed_jobs':72, 'prediction_files':72,
            'hashes':{p.relative_to(out).as_posix():sha(p) for p in files}}
    write_json(out/'evaluation_manifest.json', meta)
    pack(archive, out, files+[out/'evaluation_manifest.json'])
    print('Created', archive)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', type=Path, default=config.KAGGLE_RESULTS_DIR/'stock_evaluation_results.zip')
    ap.add_argument('--replace-existing', action='store_true', help='Explicitly replace conflicting imported files (back up old outputs first)')
    args = ap.parse_args()
    stamp = config.KAGGLE_INPUT_DIR/'input_manifest.json'
    verify(config.ROOT, read_json(stamp)['local_hashes'])
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)/'evaluation'
        extract(args.archive, root)
        meta = read_json(root/'evaluation_manifest.json')
        if (meta['model_schema_version'],meta['input_manifest_sha256'],meta['completed_jobs'],meta['prediction_files']) != (config.MODEL_SCHEMA_VERSION,sha(stamp),72,72):
            raise ValueError('Wrong or incomplete evaluation archive')
        hashes = meta['hashes']
        if not all(allowed(n) for n in hashes): raise ValueError('Unexpected result path')
        actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
        if actual != set(hashes)|{'evaluation_manifest.json'}: raise ValueError('Archive file list differs from manifest')
        verify(root, hashes)
        validate_output(root, stamp)
        out = config.OUTPUT_DIR
        conflicts = [n for n,digest in hashes.items() if (out/n).exists() and (not (out/n).is_file() or sha(out/n)!=digest)]
        if conflicts and not args.replace_existing:
            raise FileExistsError(f'Existing differing outputs: {conflicts[:5]}. Back up first; use --replace-existing only if intended.')
        if conflicts and (out/'portfolio').exists():
            raise ValueError('Existing portfolio results may be stale. Back up and move outputs/portfolio before replacing evaluation outputs.')
        # All checks before copying; never remove raw data or local preprocessing reports.
        for name in sorted(hashes):
            target = out/name
            if target.is_file() and sha(target)==hashes[name]: continue
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp = target.with_name(target.name+'.import.tmp')
            shutil.copy2(root/name,tmp); tmp.replace(target)
        shutil.copy2(root/'evaluation_manifest.json',out/'evaluation_manifest.json')
        verify(out, hashes)
    print('Imported 72 evaluated configurations. Local portfolio optimization can now run.')

if __name__ == '__main__':
    main()
