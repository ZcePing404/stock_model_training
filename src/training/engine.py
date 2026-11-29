from __future__ import annotations
import gc,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
import torch
from torch import nn
from xgboost import XGBRegressor
from xgboost.callback import TrainingCallback
from tqdm.auto import tqdm
from src.utils.integrity import write_json
import config
from src.features.mi import selection
from src.evaluation.metrics import score
from src.models.architectures import create
from src.models.input_data import FeatureScaler,HistoryDataset,loader


def seed_all(seed=config.SEED):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def suggest(trial,model):
    p={'feature_mode':trial.suggest_categorical('feature_mode',config.FEATURE_MODES)}
    if model=='XGBoost':
        p.update(max_depth=trial.suggest_int('max_depth',2,6),
            learning_rate=trial.suggest_float('learning_rate',.015,.15,log=True),
            min_child_weight=trial.suggest_int('min_child_weight',2,12),
            subsample=trial.suggest_float('subsample',.7,1.),
            colsample_bytree=trial.suggest_float('colsample_bytree',.7,1.),
            reg_lambda=trial.suggest_float('reg_lambda',.5,15.,log=True),
            reg_alpha=trial.suggest_float('reg_alpha',1e-4,3.,log=True),
            gamma=trial.suggest_float('gamma',0.,2.))
    else:
        p['lr']=trial.suggest_float('lr',2e-4,3e-3,log=True)
        p['batch_size']=trial.suggest_categorical('batch_size',[32,64,128])
        p['dropout']=trial.suggest_categorical('dropout',[0.,.1,.2])
        if model=='LSTM':
            p['hidden']=trial.suggest_categorical('hidden',[32,64,96]);p['layers']=trial.suggest_int('layers',1,2)
        elif model=='PatchTST':
            p['d_model']=trial.suggest_categorical('d_model',[32,64])
            p['layers']=trial.suggest_int('layers',1,2)
            p['patch_len']=trial.suggest_categorical('patch_len',[4,5,10])
            p['stride']=trial.suggest_categorical('stride',[2,4,5])
        elif model=='StockMixer':
            p['hidden']=trial.suggest_categorical('hidden',[16,32,64]);p['blocks']=trial.suggest_int('blocks',1,2)
    return p


def xgb_model(p,steps,early_stop=None,callback=None):
    keys=('max_depth','learning_rate','min_child_weight','subsample','colsample_bytree','reg_lambda','reg_alpha','gamma')
    opts={key:p[key] for key in keys}
    opts.update(objective='reg:squarederror',tree_method='hist',device='cpu',
        random_state=config.SEED,n_jobs=config.N_JOBS,eval_metric='rmse',n_estimators=int(steps))
    if early_stop:opts['early_stopping_rounds']=int(early_stop)
    if callback is not None:opts['callbacks']=[callback]
    return XGBRegressor(**opts)


def fit_xgb(panel,h,w,cols,p,tr,va=None,steps=None,folder=None):
    train_x=panel.xgb_matrix(tr,w,cols);train_y=panel.y(tr,h)
    dev=va is not None
    bar=tqdm(total=config.MAX_XGB_ROUNDS if dev else steps,desc='Boosting rounds',leave=False,position=2)
    class Progress(TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            bar.update(1)
            if dev:bar.set_postfix(rmse=f"{evals_log['validation_1']['rmse'][-1]:.4f}",refresh=False)
            return False
    model=xgb_model(p,config.MAX_XGB_ROUNDS if dev else steps,
        config.EARLY_STOPPING_ROUNDS if dev else None,Progress())
    if dev:
        val_x=panel.xgb_matrix(va,w,cols);val_y=panel.y(va,h)
        model.fit(train_x,train_y,eval_set=[(train_x,train_y),(val_x,val_y)],verbose=False)
        logs=model.evals_result()
        history=pd.DataFrame({'step':np.arange(1,len(logs['validation_1']['rmse'])+1),
            'train_rmse':logs['validation_0']['rmse'],'validation_rmse':logs['validation_1']['rmse']})
        pred=model.predict(val_x)
        score_value=float(np.sqrt(np.mean((val_y-pred)**2)))
        best_step=int(model.best_iteration)+1
    else:
        model.fit(train_x,train_y,eval_set=[(train_x,train_y)],verbose=False)
        logs=model.evals_result()
        history=pd.DataFrame({'step':np.arange(1,len(logs['validation_0']['rmse'])+1),
            'train_rmse':logs['validation_0']['rmse'],'validation_rmse':np.nan})
        score_value=np.nan;best_step=int(steps);pred=None
        if folder:
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
            model.save_model(str(folder/'model.json'))
    bar.close()
    return {'model':model,'history':history,'best_step':best_step,'val_rmse':score_value,'val_pred':pred}


def _predict_torch(m,ds,device,batch_size,yscale):
    load=loader(ds,batch_size,False,device)
    m.eval();parts=[]
    with torch.no_grad():
        for item in load:
            inputs=[t.to(device,non_blocking=True) for t in item[:-1]]
            pred=m(*inputs).detach().float().cpu().numpy().reshape(-1)
            parts.append(pred*yscale[1]+yscale[0])
    return np.concatenate(parts).astype(np.float32)


def neural_device():
    """Require CUDA for real training; local inference is handled separately."""
    if not torch.cuda.is_available():
        raise RuntimeError('Neural training requires a working Kaggle CUDA GPU.')
    return torch.device('cuda')


def fit_neural(panel,modelname,h,w,cols,p,tr,va=None,steps=None,folder=None,trial=None):
    device=neural_device()
    seed_all(config.SEED)
    ytr=panel.y(tr,h)
    ym=float(ytr.mean());ys=float(max(ytr.std(),1e-4))
    sc=FeatureScaler().fit(panel,tr,cols)
    ds_tr=HistoryDataset(panel,tr,h,w,cols,sc,modelname=='StockMixer',(ym,ys))
    batch=int(p['batch_size'])
    if modelname=='StockMixer':batch=max(1,min(8,batch//20))
    # Large 196-channel sequence windows can use significant memory.
    if len(cols)>100 and w>=60:batch=min(batch,32 if modelname!='StockMixer' else 2)
    trainloader=loader(ds_tr,batch,True,device)
    ds_val=HistoryDataset(panel,va,h,w,cols,sc,modelname=='StockMixer',(ym,ys)) if va is not None else None
    model=create(modelname,len(cols),panel.n_stocks,w,p).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(p['lr']),weight_decay=1e-4)
    n_epochs=int(config.MAX_EPOCHS if va is not None else steps)
    best=float('inf');best_epoch=1;miss=0;history=[];best_state=None
    bar=tqdm(range(1,n_epochs+1),desc="Epochs",leave=False,position=2)
    for epoch in bar:
        model.train();loss_sum=0.;seen=0
        for item in trainloader:
            inputs=[t.to(device,non_blocking=True) for t in item[:-1]]
            labels=item[-1].to(device,non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred=model(*inputs)
            loss=nn.functional.mse_loss(pred,labels)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            loss_sum+=float(loss.item())*labels.numel();seen+=labels.numel()
        train_rmse=ys*np.sqrt(loss_sum/max(1,seen))
        if ds_val is not None:
            pred_val=_predict_torch(model,ds_val,device,batch,(ym,ys))
            val_y=panel.y(va,h)
            val_rmse=float(np.sqrt(np.mean((val_y-pred_val)**2)))
        else:val_rmse=float('nan')
        bar.set_postfix(train=f'{train_rmse:.4f}',val=f'{val_rmse:.4f}',refresh=False)
        history.append({'step':epoch,'train_rmse':float(train_rmse),'validation_rmse':float(val_rmse)})
        if ds_val is not None:
            if val_rmse<best-1e-7:
                best=float(val_rmse);best_epoch=epoch;miss=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:miss+=1
            if trial is not None:
                trial.report(val_rmse,epoch)
            if miss>=config.PATIENCE:break
    bar.close()
    if ds_val is not None:
        if best_state is None:raise ValueError('No finite validation checkpoint')
        model.load_state_dict(best_state)
        pred_val=_predict_torch(model,ds_val,device,batch,(ym,ys))
    else:
        best_epoch=n_epochs;pred_val=None
        if folder:
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
            torch.save(model.cpu().state_dict(),folder/'model.pt')
            np.savez_compressed(folder/'scaler.npz',mean=sc.mean,std=sc.std,
                y_mean=np.float32(ym),y_std=np.float32(ys),columns=np.asarray(cols,dtype=int))
            model=model.to(device)
    return {'model':model,'history':pd.DataFrame(history),'best_step':int(best_epoch),
            'val_rmse':float(best),'val_pred':pred_val,'scaler':sc,'yscale':(ym,ys),'batch':batch}


def optuna_study(out,tag):
    loc=out/'optuna';loc.mkdir(parents=True,exist_ok=True)
    db=loc/f'{tag}.db'
    study=optuna.create_study(study_name=tag,direction='minimize',
        storage=f'sqlite:///{db.resolve().as_posix()}',load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=config.SEED,n_startup_trials=config.N_STARTUP_TRIALS),
        pruner=optuna.pruners.NopPruner())
    if not study.trials:
        # Cover all four agreed modes before the sampler explores freely.
        for mode in config.FEATURE_MODES:study.enqueue_trial({'feature_mode':mode})
    return study


def run_one(panel, modelname, h, w, out, checkpoint=lambda:None):
    """Optimize one independent window, rerun the best development fit and refit."""
    tag=f'{modelname}_{h}d_w{w}'; job=out/'jobs'/tag
    model_file=out/'models'/tag/('model.json' if modelname=='XGBoost' else 'model.pt')
    if (job/'settings.json').exists() and model_file.exists():
        print('Already complete:',tag);return
    started=time.perf_counter()
    parts=panel.indices(h,w);tr,va,ref=(parts[k] for k in ('train','validation','refit'))
    if len(parts['test']):raise RuntimeError('Training package must not contain test rows')
    study=optuna_study(out,tag)
    if len([t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE])>config.N_TRIALS_PER_WINDOW:raise ValueError('Study exceeds configured budget')
    for t in study.get_trials(deepcopy=False):
        if t.state==optuna.trial.TrialState.RUNNING:study.tell(t.number,state=optuna.trial.TrialState.FAIL)
    complete=lambda: [t for t in study.get_trials(deepcopy=False) if t.state==optuna.trial.TrialState.COMPLETE]
    # Recover a queued feature mode if its original trial was interrupted.
    covered={t.params.get('feature_mode') for t in complete()}
    waiting={t.system_attrs.get('fixed_params',{}).get('feature_mode') for t in study.get_trials(deepcopy=False) if t.state==optuna.trial.TrialState.WAITING}
    for mode in config.FEATURE_MODES:
        if mode not in covered|waiting:study.enqueue_trial({'feature_mode':mode})
    def objective(trial):
        trial.set_user_attr('sampling_phase','startup' if len(complete())<config.N_STARTUP_TRIALS else 'adaptive_tpe')
        p=suggest(trial,modelname);cols=selection(panel,h,'train',p['feature_mode'])
        fit=fit_xgb(panel,h,w,cols,p,tr,va) if modelname=='XGBoost' else fit_neural(panel,modelname,h,w,cols,p,tr,va,trial=trial)
        val=float(fit['val_rmse']);trial.set_user_attr('selected_step',int(fit['best_step']))
        trial.set_user_attr('n_selected_features',len(cols))
        trial.set_user_attr('effective_batch_size',fit.get('batch'))
        del fit
        if modelname!='XGBoost':torch.cuda.empty_cache()
        gc.collect()
        if not np.isfinite(val):raise ValueError('Nonfinite validation loss')
        return val
    with tqdm(total=config.N_TRIALS_PER_WINDOW,initial=len(complete()),desc=tag+' trials',position=1,leave=False) as bar:
        while len(complete())<config.N_TRIALS_PER_WINDOW:
            study.optimize(objective,n_trials=1,gc_after_trial=True)
            study.trials_dataframe().to_csv(out/'optuna'/f'trials_{tag}.csv',index=False)
            bar.update(len(complete())-bar.n)
            bar.set_postfix(best=f'{study.best_value:.4f}',phase='startup' if bar.n<config.N_STARTUP_TRIALS else 'TPE',mode=study.trials[-1].params.get('feature_mode',''))
            checkpoint()
    if set(t.params['feature_mode'] for t in complete())!=set(config.FEATURE_MODES):raise RuntimeError('Missing feature mode')
    best=study.best_trial;p=dict(best.params);mode=p['feature_mode'];steps=int(best.user_attrs['selected_step'])
    cd=selection(panel,h,'train',mode);cf=selection(panel,h,'refit',mode)
    dev=fit_xgb(panel,h,w,cd,p,tr,va) if modelname=='XGBoost' else fit_neural(panel,modelname,h,w,cd,p,tr,va)
    mval=score(panel.y(va,h),dev['val_pred'])
    hist=out/'histories';hist.mkdir(exist_ok=True)
    dev['history'].to_csv(hist/f'{tag}_development.csv',index=False)
    dev_step=int(dev['best_step']);dev_batch=dev.get('batch');del dev;gc.collect()
    if modelname!='XGBoost':torch.cuda.empty_cache()
    folder=out/'models'/tag
    final=fit_xgb(panel,h,w,cf,p,ref,steps=steps,folder=folder) if modelname=='XGBoost' else fit_neural(panel,modelname,h,w,cf,p,ref,steps=steps,folder=folder)
    final['history'].to_csv(hist/f'{tag}_refit.csv',index=False);refit_batch=final.get('batch');del final;gc.collect()
    if modelname!='XGBoost':torch.cuda.empty_cache()
    info=dict(model=modelname,horizon_days=h,input_window_days=w,feature_mode=mode,selected_features=len(cf),selected_step=steps)
    write_json(job/'validation.json',{**info,'split':'validation',**mval})
    write_json(job/'settings.json',{**info,'development_selected_features':[panel.names[i] for i in cd],'refit_selected_features':[panel.names[i] for i in cf],'parameters':p,'optuna_trial':best.number,'best_validation_rmse':float(best.value),'development_rerun_best_step':dev_step,'development_rerun_rmse':mval['rmse'],'total_study_trials':len(complete()),'effective_development_batch_size':dev_batch,'effective_refit_batch_size':refit_batch,'training_runtime_seconds_this_session':time.perf_counter()-started,'status':'complete','model_schema_version':config.MODEL_SCHEMA_VERSION})
    checkpoint();print('Completed',tag,'selected trial',best.number,'RMSE',best.value)
