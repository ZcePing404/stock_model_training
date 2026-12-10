from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
import config


def rank(panel,horizon,rows,max_rows=None,seed=config.SEED):
    rows=np.asarray(rows,dtype=np.int64)
    if max_rows is None:max_rows=config.MI_MAX_ROWS
    if max_rows and len(rows)>max_rows:
        rows=np.sort(np.random.default_rng(seed).choice(rows,max_rows,replace=False))
    seq=panel.sequences(rows,config.MI_RANK_WINDOW,np.arange(len(panel.names)))
    y=panel.y(rows,horizon)
    # Compute one MI per summary and keep the largest score for each channel.
    z=np.concatenate([seq[:,-1,:],seq.mean(axis=1),seq.std(axis=1)],axis=1)
    mi=mutual_info_regression(z,y,random_state=seed,n_neighbors=config.MI_NEIGHBORS)
    n=len(panel.names)
    score=np.maximum.reduce([mi[:n],mi[n:2*n],mi[2*n:3*n]])
    order=np.argsort(-score,kind='stable')
    return pd.DataFrame({'feature':np.asarray(panel.names)[order],
                         'feature_index':order.astype(int),'mi_score':score[order],
                         'mi_sample_count':len(rows)})


def selection(panel,h,phase,mode):
    """Select one of the four agreed modes using the fitted-period 196-feature ranking."""
    if mode==f'all_{config.FEATURE_COUNT}':
        if len(panel.names)!=config.FEATURE_COUNT: raise ValueError('Unexpected feature count')
        return np.arange(config.FEATURE_COUNT,dtype=int)
    if mode not in ('mi_16','mi_24','mi_32'):
        raise ValueError(f'Invalid feature mode: {mode}; allowed: {config.FEATURE_MODES}')
    path=config.PROCESSED_DIR/f'mi_{h}d_{phase}.csv'
    if not path.exists(): raise FileNotFoundError(f'Missing ranking: {path}. Run scripts/feature_selection.py.')
    table=pd.read_csv(path);ranks=table['feature_index'].to_numpy(dtype=int)
    if len(ranks)!=len(panel.names) or set(ranks)!=set(range(config.FEATURE_COUNT)) or list(table.feature)!=[panel.names[i] for i in ranks]:
        raise ValueError(f'Invalid MI ranking: {path}; unexpected feature indices')
    return ranks[:int(mode.split('_')[1])]
