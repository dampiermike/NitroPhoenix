#!/usr/bin/env python3
"""
Daily VectorVest end-of-day fetch — two sources combined, both plain REST
(no browser):

SOURCE 1 — Quote history (TQQQ, QQQ, VVC)
  The same feed app.vectorvest.com/detail/<SYMBOL> uses:
    api.vectorvest.com/MarketData/v3/symbol?query=<SYMBOL>   → StockId
    api.vectorvest.com/MarketData/v3/quotehistory/<StockId>  → daily bars
  Every bar carries its own TradingDate, so rows are dated by VectorVest rather
  than by the run date (the old StockViewer page served undated rows, which
  caused stale bars to be stamped with the wrong day).  Any bars missing since
  the last stored row are back-filled; today's bar is only taken after the
  close (see CLOSE_CUTOFF_ET) so a partial intraday bar is never stored.
  Merges into:
    qqq-from-vv.csv               (Open, High, Low, Close, Volume, RT)
    tqqq-from-vv.csv              (Open, High, Low, Close, Volume, RT)
    vectorvest-views-w3place-precision.csv  → VVC-Price check/fill

SOURCE 2 — Market timing
  api.vectorvest.com/MarketData/v3/markettiming/US:
    MTI, Trend, % Buys, % Sells, BS Ratio, CG-Price, CG-RT, CG-BSR, VVC-Price, VVC-RT
  Merges all new rows into:
    vectorvest-views-w3place-precision.csv

Usage:
    python3 fetch_vv_daily.py
    python3 fetch_vv_daily.py --symbols "VVC, TQQQ, QQQ"
    python3 fetch_vv_daily.py --skip-quotes        # timing API only
    python3 fetch_vv_daily.py --skip-timing        # quote history only
"""
import os, sys, argparse, base64
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

import requests
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
# NitroPhoenix layout: scripts live in Backtester/, data lives at the project
# root.  Search upward from this file for a `data/csv/history` directory so the
# script works from any worktree or from the production checkout.
def _find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / 'data' / 'csv' / 'history').is_dir():
            return p
    return start.parent  # fallback

SCRIPT_DIR    = Path(__file__).resolve().parent
PROJECT_ROOT  = _find_project_root(SCRIPT_DIR)
DAILY_DIR     = PROJECT_ROOT / 'data' / 'csv' / 'daily'
HIST_DIR      = PROJECT_ROOT / 'data' / 'csv' / 'history'
COOKIE_FILE   = Path('/Users/mikedampier/.openclaw/workspace/views_cookie.json')
VV_TOKEN_URL  = 'https://www.vectorvest.com/identity2/issue/simple'
VV_API        = 'https://api.vectorvest.com/MarketData/v3'
VV_TIMING_URL = f'{VV_API}/markettiming/US'
VV_HEADERS    = {"Accept": "application/json", "User-Agent": "Mozilla/5.0",
                 "Origin": "https://app.vectorvest.com"}
ET            = ZoneInfo('America/New_York')
# A bar dated today is only accepted at/after this Eastern time — before it the
# quote-history feed serves the live, still-moving intraday bar.
CLOSE_CUTOFF_ET = time(16, 30)
HISTORY_LOOKBACK_DAYS = 30   # how far back to request bars (covers gaps/backfill)
DAILY_DIR.mkdir(parents=True, exist_ok=True)

DATE_FMT = '%-m/%-d/%y'   # M/D/YY — matches existing history file format

VV_VIEWS_FILE = HIST_DIR / 'vectorvest-views-w3place-precision.csv'
VV_VIEWS_COLS = ['Date','VVC-Price','VVC-RT','% Buys','% Sells',
                 'BS Ratio','CG-Price','CG-RT','CG-BSR','MTI','Trend']


# ── Date helpers ─────────────────────────────────────────────────────────────

def last_trading_day(ref: date = None) -> date:
    """Return the most recent weekday on or before ref (defaults to today).
    Saturday → Friday, Sunday → Friday, weekday → same day.
    NOTE: does not account for market holidays — prefer using
    trading_day_from_timing() when a timing DataFrame is available."""
    d = ref or date.today()
    if d.weekday() == 5:    # Saturday
        return d - timedelta(days=1)
    elif d.weekday() == 6:  # Sunday
        return d - timedelta(days=2)
    return d


def trading_day_from_timing(timing_df: pd.DataFrame) -> date:
    """Use the timing table's most recent date as the authoritative trading day.
    This correctly handles market holidays (e.g. Good Friday) that a simple
    weekday check would miss."""
    return timing_df['Date'].max().date()


# ── History helpers ───────────────────────────────────────────────────────────

def load_history(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding='utf-8-sig')
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def save_history(df: pd.DataFrame, path: Path):
    out = df.copy()
    out['Date'] = out['Date'].dt.strftime(DATE_FMT)
    if 'Volume' in out.columns:   # keep whole numbers; a blank cell would make it float
        out['Volume'] = pd.to_numeric(out['Volume'], errors='coerce').round().astype('Int64')
    bom = path.name in ('qqq-from-vv.csv', 'tqqq-from-vv.csv')
    out.to_csv(path, index=False, encoding='utf-8-sig' if bom else 'utf-8')


# ── SOURCE 1: VectorVest quote history (app.vectorvest.com/detail feed) ─────

def lookup_stock_id(token: str, symbol: str) -> str:
    """Resolve a ticker to VectorVest's StockId (e.g. TQQQ → US_SY_15954)."""
    resp = requests.get(
        f"{VV_API}/symbol",
        headers={**VV_HEADERS, "Authorization": f"Bearer {token}"},
        params={"query": symbol, "regions": "US", "maxResults": 1},
        timeout=15,
    )
    resp.raise_for_status()
    for s in resp.json().get("Symbols") or []:
        if s.get("Symbol", "").upper() == symbol.upper():
            return s["StockId"]
    raise RuntimeError(f"VectorVest symbol lookup found no exact match for {symbol}")


def fetch_quote_history(token: str, symbol: str, days: int = HISTORY_LOOKBACK_DAYS) -> pd.DataFrame:
    """Daily bars for one symbol from api.vectorvest.com quotehistory.

    Returns Date, Open, High, Low, Close, Volume, RT sorted by date. Includes
    today's (possibly intraday) bar if VectorVest serves one — callers filter
    it with bar_cutoff()."""
    stock_id = lookup_stock_id(token, symbol)
    now_et   = datetime.now(ET)
    fields   = ["TradingDate", "OpenPrice", "HighPrice", "LowPrice",
                "LastPrice", "TotalVolume", "RelativeTiming"]
    params   = [("fields", f) for f in fields] + [
        ("barFrequency", "Daily"),
        ("fromDate", (now_et - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00")),
        ("toDate",   now_et.strftime("%Y-%m-%dT23:59:00")),
    ]
    resp = requests.get(
        f"{VV_API}/quotehistory/{stock_id}",
        headers={**VV_HEADERS, "Authorization": f"Bearer {token}"},
        params=params, timeout=20,
    )
    resp.raise_for_status()
    bars = resp.json().get("HistoryData") or []
    if not bars:
        raise RuntimeError(f"VectorVest quotehistory returned no bars for {symbol} ({stock_id})")
    df = pd.DataFrame([{
        "Date":   pd.Timestamp(pd.to_datetime(b["TradingDate"]).date()),
        "Open":   b.get("OpenPrice"),
        "High":   b.get("HighPrice"),
        "Low":    b.get("LowPrice"),
        "Close":  b.get("LastPrice"),
        "Volume": b.get("TotalVolume"),
        "RT":     b.get("RelativeTiming"),
    } for b in bars]).sort_values("Date").reset_index(drop=True)
    print(f"  {symbol} ({stock_id}): {len(df)} bars "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


def bar_cutoff(now_et: datetime = None) -> date:
    """Latest bar date that is final. Today's bar counts only after the close."""
    now_et = now_et or datetime.now(ET)
    if now_et.time() >= CLOSE_CUTOFF_ET:
        return now_et.date()
    return now_et.date() - timedelta(days=1)


# ── SOURCE 2: VectorVest REST API timing ──────────────────────────────────────

def get_vv_token(email: str, password: str) -> str:
    """Authenticate with VectorVest and return a Bearer token. No browser needed."""
    creds = base64.b64encode(f"{email}:{password}".encode()).decode()
    resp = requests.get(
        VV_TOKEN_URL,
        headers={
            "Authorization": f"Basic {creds}",
            "Accept":        "application/json",
            "User-Agent":    "Mozilla/5.0",
            "Origin":        "https://app.vectorvest.com",
        },
        params={"realm": "https://www.vectorvest.com", "tokenType": "jwt"},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


def fetch_timing_table(email: str, password: str, num_days: int = 10) -> pd.DataFrame:
    """Fetch market timing data via VectorVest REST API. No browser needed.

    Returns a DataFrame with columns matching vectorvest-views-w3place-precision.csv:
      Date, VVC-Price, VVC-RT, % Buys, % Sells, BS Ratio,
      CG-Price, CG-RT, CG-BSR, MTI, Trend
    """
    token = get_vv_token(email, password)
    resp = requests.get(
        VV_TIMING_URL,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        params={
            "includeAtAGlance": "true",
            "includeColorGuard": "true",
            "useExtendedHours": "false",
            "numDaysColorGuard": num_days,
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()

    at_a_glance = data.get("AtAGlance", {})
    items       = data.get("ColorGuard", {}).get("Items", [])

    if not items:
        raise RuntimeError("VectorVest REST API returned no ColorGuard items")

    # Build a lookup for today's % Buys / % Sells (only available in AtAGlance)
    today_iso = date.today().isoformat()
    buys_pct  = round(at_a_glance.get("BuysPercentage",  0) * 100, 1)
    sells_pct = round(at_a_glance.get("SellsPercentage", 0) * 100, 1)

    rows = []
    for item in items:
        trading_date = pd.to_datetime(item["TradingDate"]).date()
        is_today     = (trading_date.isoformat() == today_iso)
        rows.append({
            "Date":      pd.Timestamp(trading_date),
            "VVC-Price": round(item["Price"], 3),
            "VVC-RT":    item["RelativeTiming"],
            "% Buys":    buys_pct  if is_today else "",
            "% Sells":   sells_pct if is_today else "",
            "BS Ratio":  item["BuySellRatio"],
            "CG-Price":  item["PriceColor"],
            "CG-RT":     item["RelativeTimingColor"],
            "CG-BSR":    item["BuySellRatioColor"],
            "MTI":       item["MarketTimingIndicator"],
            "Trend":     item["Trend"],
        })

    df = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    print(f"  Fetched {len(df)} rows  "
          f"({df['Date'].min().date()} → {df['Date'].max().date()})")
    return df


# ── Merge functions ───────────────────────────────────────────────────────────

def merge_bars(bars: pd.DataFrame, hist_path: Path, cutoff: date):
    """Append every final bar newer than the last stored row (back-fills gaps).

    Existing rows are never overwritten; if VectorVest's close for a stored
    date differs from ours, that is reported so it can be reviewed by hand."""
    df   = load_history(hist_path)
    last = df['Date'].max() if not df.empty else pd.Timestamp.min
    bars = bars[bars['Date'] <= pd.Timestamp(cutoff)]

    # Report disagreements on overlapping dates (do not change them)
    stored = df.set_index('Date')
    for _, b in bars[bars['Date'].isin(stored.index)].iterrows():
        for col, tol in (('Close', 0.011), ('RT', 0.005)):
            try:
                ours = float(stored.at[b['Date'], col])
            except (TypeError, ValueError):
                continue
            if abs(ours - float(b[col])) > tol:
                print(f"  ⚠️  {hist_path.name}: {b['Date'].date()} stored {col}={ours} "
                      f"but VectorVest has {b[col]} — left unchanged, review by hand")

    new = bars[bars['Date'] > last].copy()
    if new.empty:
        print(f"  {hist_path.name}: up to date (last row {last.date()}, "
              f"latest final bar {bars['Date'].max().date() if not bars.empty else 'none'})")
        return
    new['Volume'] = new['Volume'].astype('Int64')
    df = pd.concat([df, new[df.columns.intersection(new.columns)]], ignore_index=True) \
           .sort_values('Date').reset_index(drop=True)
    save_history(df, hist_path)
    for _, b in new.iterrows():
        print(f"  ✅ {hist_path.name}: added {b['Date'].date()}  Close={b['Close']}  RT={b['RT']}")


def merge_vv_views_from_timing(timing_df: pd.DataFrame):
    """Merge all new rows from the timing table into the VV views history file."""
    df = load_history(VV_VIEWS_FILE)
    existing = set(df['Date'])
    new_rows = timing_df[~timing_df['Date'].isin(existing)].copy()

    if new_rows.empty:
        print(f"  {VV_VIEWS_FILE.name}: no new rows from timing table")
        return

    # Ensure columns match history file
    for col in VV_VIEWS_COLS:
        if col not in new_rows.columns and col != 'Date':
            new_rows[col] = ''

    new_rows = new_rows[VV_VIEWS_COLS].copy()
    df = pd.concat([df, new_rows], ignore_index=True).sort_values('Date').reset_index(drop=True)
    save_history(df, VV_VIEWS_FILE)
    dates_added = sorted(new_rows['Date'].dt.date.tolist())
    print(f"  ✅ {VV_VIEWS_FILE.name}: added {len(new_rows)} row(s) from timing table: {dates_added}")


def update_vvc_from_bars(bars: pd.DataFrame, cutoff: date):
    """Cross-check VVC-Price in the views file against VVC quote-history bars.

    The timing API already supplies VVC-Price at 3 decimals, so this only
    (a) fills a VVC row the timing API has not produced yet, and
    (b) corrects VVC-Price where it disagrees with the VVC bar's close.
    VVC-RT from the timing API is kept (it has more precision than the bar's)."""
    df   = load_history(VV_VIEWS_FILE)
    bars = bars[bars['Date'] <= pd.Timestamp(cutoff)]
    last = df['Date'].max()
    changed = False
    df['VVC-Price'] = df['VVC-Price'].astype(object)

    for _, b in bars[bars['Date'] >= last - pd.Timedelta(days=7)].iterrows():
        ts, price = b['Date'], round(float(b['Close']), 3)
        if ts in set(df['Date']):
            idx = df.index[df['Date'] == ts][0]
            old = df.at[idx, 'VVC-Price']
            try:
                same = abs(float(old) - price) < 0.0005
            except (TypeError, ValueError):
                same = False
            if not same:
                df.at[idx, 'VVC-Price'] = price
                changed = True
                print(f"  ✅ {VV_VIEWS_FILE.name}: {ts.date()} VVC-Price {old} → {price} (quote history)")
        elif ts > last:
            row = {c: '' for c in VV_VIEWS_COLS}
            row.update({'Date': ts, 'VVC-Price': price, 'VVC-RT': b['RT']})
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            changed = True
            print(f"  ✅ {VV_VIEWS_FILE.name}: inserted {ts.date()} VVC-Price={price} "
                  f"VVC-RT={b['RT']} (quote history; timing API had no row yet)")

    if changed:
        save_history(df.sort_values('Date').reset_index(drop=True), VV_VIEWS_FILE)
    else:
        print(f"  {VV_VIEWS_FILE.name}: VVC-Price matches quote history")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="VVC, TQQQ, QQQ")
    ap.add_argument("--skip-timing", action="store_true",
                    help="Skip the market-timing API fetch")
    ap.add_argument("--skip-quotes", "--skip-stockviewer", dest="skip_quotes",
                    action="store_true",
                    help="Skip the quote-history fetch (TQQQ/QQQ/VVC bars)")
    args = ap.parse_args()

    email    = os.getenv("VECTORVEST_EMAIL")
    password = os.getenv("VECTORVEST_PASSWORD")
    if not email or not password:
        sys.exit("Set VECTORVEST_EMAIL and VECTORVEST_PASSWORD env vars.")

    today = date.today()

    # trading_day resolved after timing fetch (authoritative); fallback = last weekday
    trading_day = last_trading_day(today)
    date_str    = today.strftime("%Y-%m-%d")
    print(f"[{datetime.now().isoformat()}] fetch_vv_daily  {date_str}\n", flush=True)

    # ── SOURCE 2: VectorVest REST API timing ─────────────────────────────────
    timing_df = None
    if not args.skip_timing:
        print("── VectorVest REST API timing ────────────────────────────────")
        try:
            timing_df = fetch_timing_table(email, password, num_days=10)

            # Save daily snapshot
            snap_path = DAILY_DIR / f"timing_{date_str}.csv"
            snap = timing_df.copy()
            snap['Date'] = snap['Date'].dt.strftime(DATE_FMT)
            snap.to_csv(snap_path, index=False)
            print(f"  Snapshot → {snap_path.name}")

            # Same close cutoff as the quote bars: during market hours the API
            # already serves a live, still-changing row for today, and merged
            # rows are never overwritten, so a partial row must not be stored.
            timing_cutoff = bar_cutoff()
            final_timing  = timing_df[timing_df['Date'] <= pd.Timestamp(timing_cutoff)]
            if len(final_timing) < len(timing_df):
                print(f"  Skipping timing row(s) after {timing_cutoff} "
                      f"(today's row only after {CLOSE_CUTOFF_ET.strftime('%H:%M')} ET)")
            merge_vv_views_from_timing(final_timing)

            # Trading day = most recent date from API (authoritative — handles holidays)
            trading_day = trading_day_from_timing(timing_df)
            print(f"  Trading day resolved from API: {trading_day}")

        except Exception as e:
            print(f"  ⚠️  REST API timing fetch failed: {e}")
            print(f"  ⚠️  Falling back to last weekday: {trading_day}")
        print()

    # ── SOURCE 1: quote history (app.vectorvest.com/detail feed) ──────────────
    if not args.skip_quotes:
        print("── VectorVest quote history ──────────────────────────────────")
        cutoff = bar_cutoff()
        print(f"  Accepting bars dated ≤ {cutoff} "
              f"(today's bar only after {CLOSE_CUTOFF_ET.strftime('%H:%M')} ET)")
        token   = get_vv_token(email, password)
        targets = {'QQQ':  HIST_DIR / 'qqq-from-vv.csv',
                   'TQQQ': HIST_DIR / 'tqqq-from-vv.csv'}
        failed  = []
        snaps   = []
        for sym in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
            try:
                bars = fetch_quote_history(token, sym)
            except Exception as e:
                print(f"  ⚠️  {sym}: quote history fetch failed: {e}")
                failed.append(sym)
                continue
            snaps.append(bars.assign(Symbol=sym))
            if sym in targets:
                merge_bars(bars, targets[sym], cutoff)
            elif sym == 'VVC':
                update_vvc_from_bars(bars, cutoff)

        if snaps:
            snap_path = DAILY_DIR / f"vvquotes_{date_str}.csv"
            snap = pd.concat(snaps, ignore_index=True)
            snap['Date'] = snap['Date'].dt.strftime(DATE_FMT)
            snap.to_csv(snap_path, index=False)
            print(f"  Snapshot → {snap_path.name}")
        if failed:
            raise RuntimeError(f"quote history failed for: {', '.join(failed)}")

if __name__ == "__main__":
    main()
