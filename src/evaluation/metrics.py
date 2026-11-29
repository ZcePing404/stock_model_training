"""All scores are derived from continuous percentage-return regression predictions."""
from __future__ import annotations
import numpy as np


def score(y, p):
    y=np.asarray(y,dtype=np.float64).reshape(-1)
    p=np.asarray(p,dtype=np.float64).reshape(-1)
    valid=np.isfinite(y)&np.isfinite(p)
    y=y[valid];p=p[valid]
    if not len(y):raise ValueError('No valid actual/predicted pairs')
    nonzero=y!=0
    up=y>0; down=y<0
    pp=p>0; pd=p<0
    up_recall=float(100*(up&pp).sum()/up.sum()) if up.any() else float('nan')
    down_recall=float(100*(down&pd).sum()/down.sum()) if down.any() else float('nan')
    balanced=np.nanmean([up_recall,down_recall]) if up.any() and down.any() else float('nan')
    return dict(n_samples=int(len(y)),rmse=float(np.sqrt(np.mean((y-p)**2))),
        mae=float(np.mean(np.abs(y-p))),
        da_pct=float(100*np.mean(np.sign(y[nonzero])==np.sign(p[nonzero]))) if nonzero.any() else float('nan'),
        up_recall_pct=up_recall, down_recall_pct=down_recall,
        balanced_da_pct=float(balanced),
        actual_up_pct=float(100*np.mean(up)),actual_down_pct=float(100*np.mean(down)),
        predicted_up_pct=float(100*np.mean(pp)),predicted_down_pct=float(100*np.mean(pd)),
        actual_return_std_pp=float(y.std()),predicted_return_std_pp=float(p.std()))


def historical_mean(panel, training_rows, eval_rows, horizon):
    y=panel.y(training_rows,horizon)
    s=np.asarray(training_rows)%panel.n_stocks
    means=np.asarray([y[s==sid].mean() for sid in range(panel.n_stocks)])
    return means[np.asarray(eval_rows)%panel.n_stocks]


def baseline_scores(panel, train_rows, rows, horizon, split):
    y=panel.y(rows,horizon)
    zero=np.zeros(len(y),dtype=np.float64)
    mean=historical_mean(panel,train_rows,rows,horizon)
    result=[]
    for name,p in [('RandomWalk_ZeroReturn',zero),('HistoricalMean',mean)]:
        m=score(y,p)
        if name=='RandomWalk_ZeroReturn':
            # Exactly zero is neither UP nor DOWN: no directional decision.
            for key in ('da_pct','up_recall_pct','down_recall_pct','balanced_da_pct'):
                m[key]=float('nan')
        result.append({'split':split,'baseline':name,'type':'regression',**m})
    for name,pred_up in [('AlwaysUP',True),('AlwaysDOWN',False)]:
        actual_up=np.asarray(y)>0; actual_down=np.asarray(y)<0
        da=100*np.mean((actual_up if pred_up else actual_down)[np.asarray(y)!=0])
        result.append({'split':split,'baseline':name,'type':'direction_only',
            'n_samples':len(y),'rmse':float('nan'),'mae':float('nan'),
            'da_pct':float(da),'up_recall_pct':(100. if pred_up else 0.) if actual_up.any() else float('nan'),
            'down_recall_pct':(0. if pred_up else 100.) if actual_down.any() else float('nan'),
            'balanced_da_pct':50. if actual_down.any() and actual_up.any() else float('nan'),
            'actual_up_pct':float(100*actual_up.mean()),'actual_down_pct':float(100*actual_down.mean()),
            'predicted_up_pct':100. if pred_up else 0.,'predicted_down_pct':0. if pred_up else 100.,
            'actual_return_std_pp':float(np.asarray(y).std()),'predicted_return_std_pp':float('nan')})
    return result


def nonoverlapping_mask(rows,n_stocks,horizon):
    d=np.asarray(rows,dtype=np.int64)//n_stocks
    if not len(d):return np.zeros(0,dtype=bool)
    return (d-d.min())%int(horizon)==0
