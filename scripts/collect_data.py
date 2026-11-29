import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from tqdm import tqdm
import config
from src.data.download import download, clean, COLS
from src.utils.integrity import sha, write_json


def main():
    if config.STOCK_PRICES_FILE.exists():
        raise FileExistsError('Raw snapshot already exists. Keep it fixed; use a clean project folder for a new download.')
    frames=[]
    for ticker in tqdm(config.TICKERS+[config.MARKET_TICKER],desc='Download stocks'):
        raw=download(ticker)
        clean(raw,ticker)  # validate history but preserve raw values for the audit
        frames.append(raw)
    pd.concat(frames,ignore_index=True)[COLS].to_csv(config.STOCK_PRICES_FILE,index=False)
    write_json(config.RAW_DIR/'model_tickers.json',{'prediction_tickers_20':config.TICKERS,'market_only':config.MARKET_TICKER,'note':'Fixed retrospective stock universe, not reselected.'})
    write_json(config.RAW_DIR/'stock_manifest.json',{'hashes':{p.relative_to(config.ROOT).as_posix():sha(p) for p in [config.STOCK_PRICES_FILE,config.RAW_DIR/'model_tickers.json']},'source':'Yahoo Finance; adjusted OHLC and raw close; fresh snapshot','downloaded_utc':pd.Timestamp.now(tz='UTC').isoformat()})

if __name__=='__main__':main()
