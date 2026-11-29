import argparse
import shutil
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import config
from src.utils.integrity import extract, read_json, sha, verify, write_json
from scripts.merge_evaluation_results import allowed

# Compatibility boundary only: new training never accepts old checkpoint identities.
LEGACY_SCHEMA = 'V9_TPE_196'


def schema(meta):
    return meta.get('model_schema_version', meta.get('experiment_version'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evaluation', type=Path, required=True)
    ap.add_argument('--portfolio', type=Path, help='Optional original portfolio ZIP (portfolio/ at ZIP root)')
    ap.add_argument('--original-manifest', type=Path, help='Optional original input_manifest.json to verify training identity')
    args = ap.parse_args()
    out = config.OUTPUT_DIR
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)/'evaluation'
        extract(args.evaluation, root)
        meta = read_json(root/'evaluation_manifest.json')
        if schema(meta) != LEGACY_SCHEMA or meta['completed_jobs'] != 72 or meta['prediction_files'] != 72:
            raise ValueError('Expected a complete compatible 196-feature historical evaluation archive')
        hashes = meta['hashes']
        if not all(allowed(n) for n in hashes): raise ValueError('Unexpected archive path')
        actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
        if actual != set(hashes)|{'evaluation_manifest.json'}: raise ValueError('Archive file list mismatch')
        verify(root, hashes)
        merged = read_json(root/'merged_manifest.json')
        if merged['input_manifest_sha256'] != meta['input_manifest_sha256'] or merged['completed_jobs'] != 72:
            raise ValueError('Training identity mismatch')
        if {m['model'] for m in merged['models']} != set(config.MODELS) or any(schema(m)!=LEGACY_SCHEMA or m['input_manifest_sha256']!=meta['input_manifest_sha256'] for m in merged['models']):
            raise ValueError('Invalid model set or training identity')
        if args.original_manifest and sha(args.original_manifest) != meta['input_manifest_sha256']:
            raise ValueError('Original training manifest mismatch')
        tags = {f'{m}_{h}d_w{w}' for m in config.MODELS for h in config.HORIZONS for w in config.WINDOWS}
        if {p.parent.name for p in (root/'jobs').glob('*/settings.json')} != tags or {p.stem for p in (root/'predictions').glob('*.csv')} != tags:
            raise ValueError('Expected all 72 configurations')
        for tag in tags:
            s = read_json(root/'jobs'/tag/'settings.json')
            if schema(s)!=LEGACY_SCHEMA or s['total_study_trials']!=30 or s['status']!='complete': raise ValueError(f'Incomplete {tag}')
            trials = pd.read_csv(root/'optuna'/f'trials_{tag}.csv')
            if (trials.state=='COMPLETE').sum()!=30: raise ValueError(f'Incomplete trial table: {tag}')
        files = {n:root/n for n in actual}
        portfolio_hash = None
        if args.portfolio:
            folder = Path(temp)/'portfolio_import'
            extract(args.portfolio, folder)
            p = folder/'portfolio'
            if not (p/'portfolio_metrics.csv').is_file() or not (p/'matched_period_comparison.csv').is_file():
                raise ValueError('Portfolio ZIP must contain portfolio/ and its summary tables')
            if any(not f.is_relative_to(p) for f in folder.rglob('*') if f.is_file()): raise ValueError('Unexpected portfolio ZIP path')
            for h in ('1d_daily_cov60','1d_monthly_cov252','126d_daily_cov252','126d_monthly_cov252'):
                run = p/'matched'/h
                settings = read_json(run/'run_settings.json')
                # Check the supplied portfolio structure; this archive has no historical hash manifest.
                metrics = pd.read_csv(run/'portfolio_metrics.csv') if (run/'portfolio_metrics.csv').exists() else pd.read_csv(p/'portfolio_metrics.csv')
                if not set(config.MODELS)<=set(metrics.strategy): raise ValueError(f'Missing strategies in {h}')
                if not (run/'daily_strategy_returns.csv').is_file(): raise ValueError(f'Missing returns: {h}')
            files.update({f.relative_to(folder).as_posix():f for f in p.rglob('*') if f.is_file()})
            portfolio_hash = sha(args.portfolio)
        conflicts = [n for n,f in files.items() if (out/n).exists() and sha(out/n)!=sha(f)]
        if conflicts: raise FileExistsError(f'Conflicting outputs: {conflicts[:5]}; use a clean output directory')
        for n,f in sorted(files.items()):
            target=out/n;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                tmp=target.with_name(target.name+'.import.tmp');shutil.copy2(f,tmp);tmp.replace(target)
        verify(out, hashes)
        write_json(out/'migration_record.json', dict(source_schema=LEGACY_SCHEMA, target_schema=config.MODEL_SCHEMA_VERSION,
            evaluation_archive_sha256=sha(args.evaluation), original_training_manifest_sha256=meta['input_manifest_sha256'],
            original_manifest_verified=bool(args.original_manifest), portfolio_archive_sha256=portfolio_hash,
            portfolio_provenance='User-supplied archive; no original hash manifest. Structure checked, not independently recomputed.' if args.portfolio else None,
            note='Imported original bytes; not a newly trained run.'))
    print('Imported 72 evaluated configurations; original artifact hashes preserved.')
    if not args.original_manifest: print('Original training manifest not supplied: archive hashes verified, but local data identity not established.')
    if args.portfolio: print('Portfolio archive imported; historical calculations not rerun.')

if __name__=='__main__': main()
