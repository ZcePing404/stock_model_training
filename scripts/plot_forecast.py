import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config
from scripts.generate_charts import save


def plot_group(tickers, horizon, window, models, kinds, best):
    # Draw actual and predicted target values for each requested stock separately.
    out = config.OUTPUT_DIR
    frames = {}
    for model in models:
        w = int(best[(best.model==model)&(best.horizon_days==horizon)].selected_input_window_days.iloc[0]) if window=='selected' else int(window)
        frames[model] = pd.read_csv(out/'predictions'/f'{model}_{horizon}d_w{w}.csv',parse_dates=['target_date'])
    for ticker in tickers:
        for kind in kinds:
            fig,ax=plt.subplots(figsize=(11,5))
            actual,pred=('actual_return_pct','predicted_return_pct') if kind=='return' else ('actual_target_adj_close','predicted_target_adj_close')
            for i,(model,f) in enumerate(frames.items()):
                g=f[f.ticker==ticker].sort_values('target_date')
                if i==0:ax.plot(g.target_date,g[actual],label='Actual',color='black',lw=1.4)
                ax.plot(g.target_date,g[pred],label=f'{model} (w={g.input_window_days.iloc[0]})',lw=1.2,color=config.MODEL_COLORS[model])
            ax.set(title=f'{ticker} | {horizon}d separate target {kind} forecasts',xlabel='Forecast target date',ylabel='Cumulative return (%)' if kind=='return' else 'Adjusted target price (USD)')
            ax.legend(ncol=3)
            label='all' if len(models)>1 else models[0]
            save(fig,out/'charts'/'on_demand'/f'{ticker}_{horizon}d_{window}_{label}_{kind}.png')


def main():
    # Choose one combination, or explicitly request the complete chart batch.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ticker',nargs='+',default=['AAPL'])
    parser.add_argument('--horizon',type=int,choices=config.HORIZONS,default=126)
    parser.add_argument('--window',choices=['20','60','120','selected'],default='selected')
    parser.add_argument('--model',choices=config.MODELS+['all'],default='all')
    parser.add_argument('--type',choices=['return','price','both'],default='both')
    parser.add_argument('--all',action='store_true',help='Explicitly generate all 3,600 fixed-window individual/combined charts')
    args=parser.parse_args()
    best=pd.read_csv(config.OUTPUT_DIR/'best_configurations.csv')
    if args.all:
        from tqdm import tqdm
        for horizon,window in tqdm([(h,w) for h in config.HORIZONS for w in config.WINDOWS],desc='Forecast chart batches'):
            for models in [[m] for m in config.MODELS]+[config.MODELS]:
                plot_group(config.TICKERS,horizon,str(window),models,['return','price'],best)
        return
    tickers=config.TICKERS if args.ticker==['all'] else args.ticker
    if not set(tickers)<=set(config.TICKERS):parser.error('Unknown stock ticker')
    models=config.MODELS if args.model=='all' else [args.model]
    kinds=['return','price'] if args.type=='both' else [args.type]
    plot_group(tickers,args.horizon,args.window,models,kinds,best)


if __name__=='__main__':
    main()
