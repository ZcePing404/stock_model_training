import sys, shutil, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.utils.integrity import read_json, verify, sha, write_json, pack

EVAL_SCRIPTS = ('merge_training_results','predict','evaluate',
                'volatility_robustness','cross_stock_ranking','overfitting_analysis',
                'generate_charts','plot_forecast','merge_evaluation_results')


def main():
    stamp = config.KAGGLE_INPUT_DIR / 'input_manifest.json'
    manifest = read_json(stamp)
    if (manifest['model_schema_version'], manifest['feature_count'], manifest['trials'], manifest['startup']) != (config.MODEL_SCHEMA_VERSION, config.FEATURE_COUNT, config.N_TRIALS_PER_WINDOW, config.N_STARTUP_TRIALS):
        raise ValueError('Wrong original training manifest')
    # No new training manifest: completed model archives refer to the original bytes.
    verify(config.ROOT, manifest['local_hashes'])
    paths = set(manifest['local_hashes']) | {'kaggle/input/input_manifest.json'}
    paths |= {f'scripts/{name}.py' for name in EVAL_SCRIPTS}
    paths.add('outputs/preprocessing/feature_missing_audit.csv')
    # Existing MI plots, not recalculated from test data.
    paths |= {p.relative_to(config.ROOT).as_posix() for p in (config.OUTPUT_DIR/'charts'/'mi_rankings').glob('*.png')}
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        for name in sorted(paths):
            source = config.ROOT / name
            if not source.is_file():
                raise FileNotFoundError(source)
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        # Verify copies, not only original source files.
        verify(stage, manifest['local_hashes'])
        copied_stamp = stage/'kaggle/input/input_manifest.json'
        if sha(copied_stamp) != sha(stamp):
            raise ValueError('Original training manifest changed')
        files = sorted(p for p in stage.rglob('*') if p.is_file())
        meta = {'model_schema_version': config.MODEL_SCHEMA_VERSION, 'feature_count': config.FEATURE_COUNT,
                'input_manifest_sha256': sha(stamp),
                'purpose': 'test_only', 'hashes': {p.relative_to(stage).as_posix(): sha(p) for p in files}}
        write_json(stage/'test_manifest.json', meta)
        archive = config.KAGGLE_INPUT_DIR/'stock_testing_input.zip'
        pack(archive, stage, files+[stage/'test_manifest.json'])
    print('Created', archive)
    print('Original training manifest unchanged:', sha(stamp))
    print('Upload only to a separate testing notebook, never to training.')

if __name__ == '__main__':
    main()
