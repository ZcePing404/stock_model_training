import sys, argparse, platform, importlib.metadata as metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from tqdm import tqdm
import config
from src.data.panel import load_panel
from src.utils.integrity import read_json,verify,sha,write_json


def predict_job(panel, tag, settings, device="cpu"):
    """Restore the final fitted model, exact feature order and saved scaler."""
    h,w=settings['horizon_days'],settings['input_window_days'];model=settings['model']
    cols=np.array([panel.names.index(n) for n in settings['refit_selected_features']],dtype=int)
    rows=panel.indices(h,w)['test'];folder=config.OUTPUT_DIR/'models'/tag
    if model=='XGBoost':
        from xgboost import XGBRegressor
        m=XGBRegressor(n_jobs=config.N_JOBS,device='cpu');m.load_model(str(folder/'model.json'));m.set_params(device='cpu',n_jobs=config.N_JOBS)
        pred=m.predict(panel.xgb_matrix(rows,w,cols))
    else:
        import torch
        from src.models.architectures import create
        from src.models.input_data import FeatureScaler,HistoryDataset,loader
        torch.set_num_threads(config.N_JOBS)
        with np.load(folder/'scaler.npz',allow_pickle=False) as z:
            if not np.array_equal(z['columns'],cols):raise ValueError('Scaler feature order mismatch')
            sc=FeatureScaler();sc.mean=z['mean'];sc.std=z['std'];ym,ys=float(z['y_mean']),float(z['y_std'])
        m=create(model,len(cols),panel.n_stocks,w,settings['parameters']);m.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True));m.to(device);m.eval()
        ds=HistoryDataset(panel,rows,h,w,cols,sc,model=='StockMixer',(ym,ys));parts=[]
        with torch.inference_mode():
            for batch in loader(ds,1 if model=='StockMixer' else 32,False,device):
                parts.append(m(*(t.to(device, non_blocking=True) for t in batch[:-1])).cpu().numpy().reshape(-1)*ys+ym)
        pred=np.concatenate(parts)
    if len(pred)!=len(rows) or not np.isfinite(pred).all():raise ValueError(f'Invalid predictions {tag}')
    meta=panel.meta(rows,h);meta.insert(0,'model',model);meta.insert(1,'horizon_days',h);meta.insert(2,'input_window_days',w)
    meta['predicted_return_pct']=pred
    for name in ['actual','predicted']:
        r=meta[name+'_return_pct'];meta[name+'_direction']=np.where(r>0,'UP',np.where(r<0,'DOWN','FLAT'))
    meta['predicted_target_adj_close']=meta.origin_adj_close*(1+pred/100)
    return meta


def main():
    import torch
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    args=ap.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    device='cuda' if args.device!='cpu' and torch.cuda.is_available() else 'cpu'
    stamp=config.KAGGLE_INPUT_DIR/'input_manifest.json';verify(config.ROOT,read_json(stamp)['local_hashes'])
    if read_json(config.OUTPUT_DIR/'merged_manifest.json')['input_manifest_sha256']!=sha(stamp):raise ValueError('Incompatible model and panel')
    panel=load_panel();out=config.OUTPUT_DIR/'predictions';out.mkdir(exist_ok=True)
    jobs=sorted((config.OUTPUT_DIR/'jobs').glob('*/settings.json'))
    if len(jobs)!=72:raise ValueError('Merge all models first')
    for p in tqdm(jobs,desc=f'Test inference (neural: {device})'):
        tag=p.parent.name;predict_job(panel,tag,read_json(p),device).to_csv(out/(tag+'.csv'),index=False)

    write_json(config.OUTPUT_DIR/'inference_environment.json',dict(
        model_schema_version=config.MODEL_SCHEMA_VERSION, neural_device=device, xgboost_device='cpu',
        hardware=torch.cuda.get_device_name(0) if device=='cuda' else platform.machine(),
        versions={n:metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','torch','xgboost','optuna','tqdm','matplotlib']},
        python=platform.python_version(),input_manifest_sha256=sha(stamp)))

if __name__=='__main__':main()
