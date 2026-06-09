import json, warnings, urllib.request
from datetime import datetime, timezone
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

from model import Kronos, KronosTokenizer, KronosPredictor

SYMBOL = 'NOK'
LOOKBACK = 120
PRED_LEN = 5

def fetch_json(url):
    req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

def yahoo_chart(symbol, range_, interval, prepost=False):
    url = f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={range_}&interval={interval}&includePrePost={str(prepost).lower()}&events=div%2Csplits'
    data = fetch_json(url)
    err = data.get('chart', {}).get('error')
    if err: raise RuntimeError(err)
    return data['chart']['result'][0]

def sma(s, n): return float(s.tail(n).mean()) if len(s) >= n else None

def ema(s, n): return float(s.ewm(span=n, adjust=False).mean().iloc[-1]) if len(s) >= n else None

def rsi(close, n=14):
    d = close.diff().dropna(); up = d.clip(lower=0).tail(n).mean(); down = (-d.clip(upper=0)).tail(n).mean()
    if down == 0: return 100.0
    return float(100 - 100/(1 + up/down))

def atr(df, n=14):
    h,l,c = df['high'], df['low'], df['close']
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())

def records(df, n=5):
    out=[]
    for idx,row in df.tail(n).iterrows():
        out.append({'date': str(idx.date()), **{k: (None if pd.isna(row[k]) else float(row[k])) for k in df.columns}})
    return out

res = yahoo_chart(SYMBOL, '9mo', '1d', False)
meta = res['meta']
ts = res['timestamp']; q = res['indicators']['quote'][0]
rows = []
for i,t in enumerate(ts):
    row = {k: q.get(k, [None]*len(ts))[i] for k in ['open','high','low','close','volume']}
    if all(row[k] is not None for k in ['open','high','low','close']):
        rows.append((pd.Timestamp(datetime.fromtimestamp(t, timezone.utc)).tz_localize(None).normalize(), row))
if not rows: raise SystemExit('No Yahoo chart OHLCV rows returned')
df = pd.DataFrame([r[1] for r in rows], index=[r[0] for r in rows]).astype(float)
df['amount'] = df['volume'] * df[['open','high','low','close']].mean(axis=1)

x_df = df.tail(LOOKBACK).copy()
x_ts = pd.Series(pd.to_datetime(x_df.index))
last_date = pd.Timestamp(x_df.index[-1])
y_idx = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=PRED_LEN)
y_ts = pd.Series(y_idx)

status = {'ran': False, 'model': 'NeoQuasar/Kronos-mini', 'tokenizer': 'NeoQuasar/Kronos-Tokenizer-2k', 'device': 'cpu', 'blocker': None}
try:
    tokenizer = KronosTokenizer.from_pretrained(status['tokenizer'])
    model = Kronos.from_pretrained(status['model'])
    predictor = KronosPredictor(model, tokenizer, device='cpu', max_context=512)
    pred = predictor.predict(x_df[['open','high','low','close','volume','amount']], x_ts, y_ts, pred_len=PRED_LEN, T=1.0, top_p=0.9, sample_count=1, verbose=False)
    status['ran'] = True
except Exception as e:
    status['blocker'] = repr(e)
    pred = pd.DataFrame()

last = df.iloc[-1]
levels = {
    'last_date': str(pd.Timestamp(df.index[-1]).date()),
    'last_close': float(last['close']), 'last_open': float(last['open']), 'last_high': float(last['high']), 'last_low': float(last['low']), 'last_volume': float(last['volume']),
    'regular_market_price_meta': meta.get('regularMarketPrice'), 'previous_close_meta': meta.get('chartPreviousClose'),
    'sma20': sma(df['close'],20), 'sma50': sma(df['close'],50), 'sma200': sma(df['close'],200), 'ema21': ema(df['close'],21), 'rsi14': rsi(df['close'],14), 'atr14': atr(df,14),
    'support_20d_low': float(df['low'].tail(20).min()), 'resistance_20d_high': float(df['high'].tail(20).max()),
    'support_10d_low': float(df['low'].tail(10).min()), 'resistance_10d_high': float(df['high'].tail(10).max()),
}
forecast_records=[]
if not pred.empty:
    for idx,row in pred.iterrows():
        forecast_records.append({'date': str(pd.Timestamp(idx).date()), 'open': float(row['open']), 'high': float(row['high']), 'low': float(row['low']), 'close': float(row['close'])})
summary={}
if forecast_records:
    fcl=[r['close'] for r in forecast_records]
    summary={'forecast_first_close': fcl[0], 'forecast_last_close': fcl[-1], 'forecast_return_pct_vs_last_close': (fcl[-1]/levels['last_close']-1)*100, 'forecast_min_low': min(r['low'] for r in forecast_records), 'forecast_max_high': max(r['high'] for r in forecast_records)}
print(json.dumps({'generated_at': datetime.now(timezone.utc).isoformat(), 'symbol': SYMBOL, 'instrument': meta.get('instrumentType'), 'currency': meta.get('currency'), 'exchange': meta.get('exchangeName'), 'data_source': 'Yahoo Finance chart API daily OHLCV', 'lookback_bars': len(x_df), 'forecast_horizon_business_days': PRED_LEN, 'kronos_status': status, 'levels': levels, 'forecast': forecast_records, 'forecast_summary': summary, 'last_5_daily': records(df[['open','high','low','close','volume']], 5)}, indent=2))
