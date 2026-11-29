#!/usr/bin/env python3
import sys, json
from pathlib import Path
import pandas as pd
import numpy as np
import config
from src.features.technical import engineering
from src.features.additional import build_features, ADDITIONAL_FEATURES
from src.utils.integrity import write_json, read_json, verify, sha

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    tickers = config.ticker_list()
    verify(config.ROOT,read_json(config.RAW_DIR / 'stock_manifest.json')['hashes'])
    audit_dir = config.OUTPUT_DIR / 'preprocessing';audit_dir.mkdir(parents=True,exist_ok=True)

    if not config.STOCK_PRICES_FILE.exists():
        raise FileNotFoundError('Run python scripts/collect_data.py first (plots are produced BEFORE training).')
    
    raw = pd.read_csv(config.STOCK_PRICES_FILE,parse_dates = ['date'])

    required = {'ticker','date','open','high','low','close','raw_close','volume'}

    if missing := required - set(raw.columns): raise ValueError(f'Missing price columns: {missing}')
    if raw.duplicated(['ticker','date']).any(): raise ValueError('Duplicate date/ticker observations')

    missing=set(tickers+[config.MARKET_TICKER]) - set(raw.ticker.unique())

    if missing:raise ValueError(f'Missing stocks: {sorted(missing)}')
    raw = raw.loc[raw.ticker.isin(tickers + [config.MARKET_TICKER])].copy()
    expected_dates = pd.DatetimeIndex(raw.loc[raw.ticker.eq(config.MARKET_TICKER),'date'].unique()).sort_values()
    audit = []
    for ticker in tickers+[config.MARKET_TICKER]:
        sub=raw.loc[raw.ticker.eq(ticker)].set_index('date').reindex(expected_dates)
        for col in ['open','high','low','close','raw_close','volume']:
            val = pd.to_numeric(sub[col],errors = 'coerce')
            audit.append(dict(ticker = ticker,field = col,expected_dates = len(expected_dates),missing_before = int(val.isna().sum()),invalid_before = int((val.notna()&(~np.isfinite(val)|(val <= 0))).sum())))
    for col in required - {'ticker','date'}:
        raw[col] = pd.to_numeric(raw[col],errors = 'coerce')

    if raw.date.isna().any():raise ValueError('Missing observation date')

    raw = raw.loc[raw.date.isin(expected_dates)]
    raw = raw.replace([np.inf, -np.inf], np.nan).dropna(subset = list(required - {'ticker','date'}))
    raw = raw.loc[(raw[['open', 'high', 'low', 'close', 'raw_close', 'volume']] > 0).all(axis = 1)]
    date_counts = raw.groupby('date')['ticker'].nunique()
    common = date_counts[date_counts.eq(len(tickers) + 1)].index.sort_values()

    if len(common) < 1500:raise ValueError(f'Insufficient fully-aligned trading days ({len(common)}).')

    dropped = expected_dates.difference(common)
    pd.DataFrame({'removed_trading_date':dropped}).to_csv(audit_dir / 'removed_trading_dates.csv',index=False)

    if len(dropped): print(f'WARNING: {len(dropped)} SPY calendar dates removed; inspect removed_trading_dates.csv before training.')
    raw = raw.loc[raw.date.isin(common)].sort_values(['ticker','date']).reset_index(drop=True)
    raw.to_csv(config.PROCESSED_DIR/'aligned_ohlcv.csv',index=False)
    stock_audit = pd.DataFrame(audit);stock_audit['missing_after']=0;stock_audit['removed_common_dates'] = len(expected_dates) - len(common);stock_audit.to_csv(audit_dir/'stock_ohlcv_missing_audit.csv',index=False)
    print('Computing original Base features on 20 stocks...',flush=True)

    base_features,names = engineering(raw.drop(columns=['raw_close']),tickers,config.MARKET_TICKER)
    if len(names) != 188 : raise ValueError(f'Base feature compatibility broken; expected 188, received {len(names)}')
    print('Computing 8 additional features...',flush=True)

    newer = build_features(raw)
    if newer.duplicated(['ticker','date']).any():raise ValueError('Duplicate feature rows')
    all_features = names+ADDITIONAL_FEATURES
    full = base_features.merge(newer[['ticker','date']+ADDITIONAL_FEATURES],on = ['ticker','date'],how = 'left',validate = 'one_to_one',sort=False)

    if len(all_features) != 196 or len(set(all_features)) != 196:raise ValueError('Duplicate feature names')
    full[all_features] = full[all_features].replace([np.inf,-np.inf],np.nan)

    # Strictly causal imputation: forward fill within ticker; fixed zero only for undefined warm-ups.

    before=full[all_features].isna().sum()
    full[all_features]=full.groupby('ticker',sort=False)[all_features].ffill()
    after_ffill=full[all_features].isna().sum()

    # Only leading initialization gaps before the common 252-day feature history may be zero-filled.

    residual = full[all_features].isna()
    position = full.groupby('ticker',sort=False).cumcount()
    if residual.loc[position>=252].any().any():
        bad = residual.loc[position>=252].sum();raise ValueError(f'Unresolved feature gaps beyond warm-up: {bad[bad>0].to_dict()}')
    full[all_features] = full[all_features].fillna(0.0)
    feat_audit = pd.DataFrame({'feature':all_features,'missing_before':before.values,'missing_after_ffill':after_ffill.values,'missing_after':full[all_features].isna().sum().values})
    feat_audit.to_csv(audit_dir/'feature_missing_audit.csv',index=False)
    dates = pd.DatetimeIndex(common)
    frames=[];price = []
    for ticker in tickers:
        df=full.loc[full.ticker.eq(ticker)].set_index('date').reindex(dates)
        frames.append(df[all_features].to_numpy(dtype=np.float32))
        price.append(df['close'].to_numpy(dtype=np.float32))
    x=np.stack(frames,axis=1)
    p=np.stack(price,axis=1)
    if not np.isfinite(x).all() or not np.isfinite(p).all():raise ValueError('Unaligned / nonfinite panel')

    # 252-day indicators plus room for up to 120 daily input observations.
    min_origin_idx=252+max(config.WINDOWS)-1
    if len(dates)-min_origin_idx-max(config.HORIZONS)<100:raise ValueError('Insufficient history after warmup and horizon')

    if x.shape[-1]!=config.FEATURE_COUNT or not np.isfinite(x).all():raise ValueError('Feature panel invalid')
    np.savez_compressed(config.PANEL_FILE,features=x,prices=p,
        dates=dates.to_numpy(dtype='datetime64[ns]'),tickers=np.asarray(tickers),
        feature_names=np.asarray(all_features),min_origin_idx=min_origin_idx)
    pd.DataFrame({'feature':all_features,'feature_index':np.arange(len(all_features)),
                  'origin':['base']*188+['additional']*8}).to_csv(config.FEATURES_FILE,index=False)
    
    metadata = {'n_tickers':len(tickers),'tickers':tickers,'market_only':config.MARKET_TICKER,
              'n_features':config.FEATURE_COUNT,'old_features':188,'additional_features':ADDITIONAL_FEATURES,
              'n_trading_dates':len(dates),'first_date':str(dates.min().date()),
              'last_date':str(dates.max().date()),'first_model_origin':str(dates[min_origin_idx].date()),
              'train_end_exclusive':config.TRAIN_END,'validation_end_exclusive':config.VALIDATION_END,
              'horizons':config.HORIZONS,'windows':config.WINDOWS,
              'input_note':'20-day MI ranking summaries; XGBoost uses causal lag snapshots and window mean/std.'}
    
    (config.PROCESSED_DIR/'dataset_summary.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2),flush=True)
    write_json(audit_dir/'preprocessing_summary.json',{**metadata,'missing_after':int(np.isnan(x).sum()),'raw_sha256':sha(config.STOCK_PRICES_FILE)})
    pd.DataFrame([{'n_dates':len(dates),'n_stocks':len(tickers),'candidate_features':len(all_features),'raw_missing':int(stock_audit.missing_before.sum()),'original_missing_before':int(before.sum()),'original_missing_after_ffill':int(after_ffill.sum()),'panel_missing_after':int(np.isnan(x).sum()),'removed_common_dates':len(expected_dates)-len(common)}]).to_csv(audit_dir/'preprocessing_summary.csv',index=False)


if __name__=='__main__': main()
