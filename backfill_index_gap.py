#!/usr/bin/env python3
"""
One-off / repeatable backfill for the ^IRX, ^TNX, ^VIX9D history files.

Background: the 2026-06-15..06-17 outage left these three Yahoo *index* symbols
missing those trading days (the daily job's period='5d' pull returned sparse rows,
and Yahoo itself lagged on these CBOE/Treasury indices). ETF symbols were fine.

This script pulls a WIDE window (so missing days don't fall out of a 5-day window)
and merges into data/csv/history/<SYM>_historical_data.csv using the SAME
union-by-date logic as fetch_yahoo_daily.py. It only ADDS dates that are absent —
it never overwrites existing rows. Safe to run repeatedly; no-ops once filled.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, datetime as dt
from pathlib import Path
import pandas as pd, yfinance as yf

HIST = Path(__file__).resolve().parent / "data" / "csv" / "history"
SYMS = {"^IRX": "^IRX_historical_data.csv",
        "^TNX": "^TNX_historical_data.csv",
        "^VIX9D": "^VIX9D_historical_data.csv"}
TARGET = [dt.date(2026,6,15), dt.date(2026,6,16), dt.date(2026,6,17)]
COLS = ['Date','AdjClose','Close','High','Low','Open','Volume']

def load(path):
    # file: 3 header lines then data: Date,Adj Close,Close,High,Low,Open,Volume
    with path.open() as f:
        head = [next(f) for _ in range(3)]
    df = pd.read_csv(path, skiprows=3, header=None, names=COLS)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    return head, df.dropna(subset=['Date']).reset_index(drop=True)

def save(path, head, df):
    out = df.copy().sort_values('Date')
    out['Date'] = out['Date'].dt.strftime('%Y-%m-%d')
    out = out[COLS]
    with path.open('w') as f:
        for ln in head:
            f.write(ln if ln.endswith('\n') else ln+'\n')
        out.to_csv(f, index=False, header=False)

total_added = 0
for sym, fn in SYMS.items():
    path = HIST / fn
    head, hist = load(path)
    have = set(hist['Date'].dt.date)
    still_missing = [d for d in TARGET if d not in have]
    if not still_missing:
        print(f"{sym}: already complete (no target dates missing).")
        continue
    df = yf.download(sym, period='1mo', auto_adjust=False, progress=False)
    if df is None or df.empty:
        print(f"{sym}: Yahoo returned NO data — cannot backfill now. Missing {still_missing}.")
        continue
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index().rename(columns={'Adj Close':'AdjClose','index':'Date'})
    df['Date'] = pd.to_datetime(df['Date'])
    avail = set(df['Date'].dt.date)
    fillable = [d for d in still_missing if d in avail]
    if not fillable:
        print(f"{sym}: Yahoo STILL missing {still_missing} (source not yet backfilled). No change.")
        continue
    fresh = df[df['Date'].dt.date.isin(fillable)][COLS]
    merged = pd.concat([hist, fresh], ignore_index=True)
    merged = merged.drop_duplicates(subset=['Date']).sort_values('Date').reset_index(drop=True)
    save(path, head, merged)
    print(f"{sym}: ✅ added {sorted(str(d) for d in fillable)} → now {len(merged)} rows, latest {merged['Date'].max().date()}")
    total_added += len(fillable)

print(f"\nDone. Rows added this run: {total_added}")
sys.exit(0)
