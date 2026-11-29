"""Stock forecasting and portfolio configuration."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT/'data'/'raw'
PROCESSED_DIR = ROOT/'data'/'processed'
OUTPUT_DIR = ROOT/'outputs'
TICKERS = ['AAPL', 'MSFT', 'AMZN', 'GOOGL', 'META', 'NVDA', 'JPM', 'JNJ', 'XOM', 'WMT', 'AAL', 'KSS', 'OXY', 'VFC', 'NWL', 'FMC', 'SLB', 'HAL', 'KHC', 'CCL']
MARKET_TICKER = 'SPY'
DATA_START='2016-01-01'
DATA_END_EXCLUSIVE='2026-01-01'
TRAIN_END='2022-01-01'
VALIDATION_END='2024-01-01'
TEST_END_EXCLUSIVE='2026-01-01'
HORIZONS=[1,5,21,63,126,252]
WINDOWS=[20,60,120]
MODELS=['XGBoost','LSTM','PatchTST','StockMixer']
MODEL_COLORS={'XGBoost':'#356B9A','LSTM':'#C48137','PatchTST':'#478B72','StockMixer':'#856BA4'}
FEATURE_COUNT=196
FEATURE_MODES=['mi_16','mi_24','mi_32',f'all_{FEATURE_COUNT}']
MODEL_SCHEMA_VERSION='1.0'
SEED=42
MI_MAX_ROWS=3500
MI_NEIGHBORS=3
MI_RANK_WINDOW=20
N_TRIALS_PER_WINDOW=30
N_STARTUP_TRIALS=10
MAX_XGB_ROUNDS=600
EARLY_STOPPING_ROUNDS=30
MAX_EPOCHS=150
PATIENCE=15
N_JOBS=4
STOCK_PRICES_FILE=RAW_DIR/'stock_prices.csv'
PANEL_FILE=PROCESSED_DIR/'panel_features.npz'
FEATURES_FILE=PROCESSED_DIR/'feature_list.csv'
KAGGLE_INPUT_DIR=ROOT/'kaggle'/'input'
KAGGLE_RESULTS_DIR=ROOT/'kaggle'/'results'
INITIAL_CAPITAL=10000.
MAX_STOCK_WEIGHT=.20
COST_BPS=(0,5,10,20)
BASE_BPS=10
PORTFOLIO_CONFIGURATIONS=[(1,'daily',60),(1,'monthly',252),(126,'daily',252),(126,'monthly',252)]
for folder in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, KAGGLE_INPUT_DIR, KAGGLE_RESULTS_DIR): folder.mkdir(parents=True,exist_ok=True)

def ticker_list():
    import json
    m=RAW_DIR/'model_tickers.json'
    if not m.exists():raise FileNotFoundError('Run scripts/collect_data.py before preprocessing.')
    metadata=json.loads(m.read_text(encoding='utf-8'))
    symbols=metadata['prediction_tickers_20']
    if symbols != TICKERS:raise ValueError('Stock universe differs from agreed fixed stock universe.')
    return symbols
