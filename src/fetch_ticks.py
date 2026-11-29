"""
Fetch Historical Trade Data from Alpaca
=======================================

This script downloads REAL trade-by-trade data from Alpaca's Market
Data API. You need an Alpaca account (free tier works) and API keys.

WHAT IT DOES:
=============
- Calls Alpaca's trades endpoint for each symbol
- Handles pagination automatically (Alpaca returns 10k trades per page)
- Saves one CSV per symbol with columns:
    timestamp, price, size, exchange, conditions

CREDENTIALS (from environment variables, NEVER hardcoded):
==========================================================
- APCA_API_KEY_ID: your Alpaca API key
- APCA_API_SECRET_KEY: your Alpaca secret key

Sent as headers: APCA-API-KEY-ID and APCA-API-SECRET-KEY

IMPORTANT LIMITATION (documented everywhere):
============================================
The FREE Alpaca plan only serves the IEX feed (one exchange).
IEX is ~1-2% of US market volume. This is a SAMPLE of the market,
NOT the whole market. The feed also has NO aggressor flags (we don't
know who initiated the trade). We estimate buy/sell using the tick rule.

USAGE:
======
    # Set credentials in environment
    export APCA_API_KEY_ID=your_key
    export APCA_API_SECRET_KEY=your_secret
    
    # Fetch 20 days ending today for GME and SPY
    python fetch_ticks.py GME SPY --days 20
    
    # Fetch 60 days ending specific date
    python fetch_ticks.py GME --days 60 --end 2026-11-25

RATE LIMITS:
============
Free plan: ~200 requests/minute. We sleep 0.35s between pages
and back off exponentially on HTTP 429 (rate limited).
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

# Alpaca API base URL
BASE = "https://data.alpaca.markets/v2"

# Max trades per page (Alpaca limit)
PAGE_LIMIT = 10000

# Sleep between pages to avoid rate limiting
SLEEP_BETWEEN_PAGES = 0.35


def _headers():
    """
    Build HTTP headers with API credentials from environment variables.

    Returns:
        dict: Headers for requests library

    Exits with error if credentials not set.
    """
    key = os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("APCA_API_SECRET_KEY")

    if not key or not secret:
        sys.exit("Missing credentials: set APCA_API_KEY_ID and "
                 "APCA_API_SECRET_KEY in the environment.")

    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _get(url, headers, params):
    """
    Make HTTP GET request with retry logic for rate limiting.

    Retries up to 6 times with exponential backoff on HTTP 429.

    Args:
        url: API endpoint URL
        headers: Authentication headers
        params: Query parameters

    Returns:
        dict: JSON response
    """
    for attempt in range(6):
        r = requests.get(url, headers=headers, params=params, timeout=60)

        # Rate limited: wait and retry with exponential backoff
        if r.status_code == 429:
            wait = min(2 ** attempt * 2, 60)  # 2s, 4s, 8s, 16s, 32s, 60s
            print(f"  rate limited, waiting {wait}s")
            time.sleep(wait)
            continue

        # Raise exception for other HTTP errors
        r.raise_for_status()
        return r.json()

    raise RuntimeError("repeated HTTP 429 responses from Alpaca")


def fetch_symbol(symbol, start, end, feed, headers):
    """
    Fetch ALL trades for a single symbol within date range.

    Handles pagination automatically using next_page_token.

    Args:
        symbol: Stock ticker (e.g., "GME")
        start: Start timestamp in ISO format (e.g., "2026-11-01T00:00:00Z")
        end: End timestamp in ISO format
        feed: Data feed ("iex" for free plan, "sip" for paid)
        headers: HTTP headers with authentication

    Returns:
        list: List of trade dictionaries
    """
    url = f"{BASE}/stocks/{symbol}/trades"
    params = {"start": start, "end": end, "feed": feed,
              "limit": PAGE_LIMIT, "sort": "asc"}

    rows = []
    page = 0

    while True:
        # Get page of data
        data = _get(url, headers, params)
        trades = data.get("trades") or []

        # Extract relevant fields
        for tr in trades:
            rows.append({
                "timestamp": tr["t"],      # Trade timestamp
                "price": tr["p"],          # Trade price
                "size": tr["s"],           # Trade size (shares)
                "exchange": tr.get("x", ""),  # Exchange code
                "conditions": " ".join(tr.get("c") or []),  # Condition codes
            })

        page += 1
        print(f"  {symbol}: page {page}, {len(rows):,} trades so far")

        # Check for next page
        token = data.get("next_page_token")
        if not token:
            break

        params["page_token"] = token
        time.sleep(SLEEP_BETWEEN_PAGES)

    return rows


def main():
    """
    Main function - parses arguments and fetches data for all symbols.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("symbols", nargs="+",
                    help="ticker symbols, for example GME SPY")
    ap.add_argument("--days", type=int, default=20,
                    help="calendar days of history ending at --end (default 20)")
    ap.add_argument("--end", default=None,
                    help="end date YYYY-MM-DD (default: today, UTC)")
    ap.add_argument("--feed", default="iex",
                    help="Alpaca feed: iex (free plan) or sip")
    ap.add_argument("--outdir", default=str(Path(__file__).parent
                                            / "data_ticks"),
                    help="directory for the CSV files")
    args = ap.parse_args()

    # Parse end date
    if args.end:
        # Add one day to make it inclusive
        end_dt = datetime.strptime(args.end, "%Y-%m-%d") \
            .replace(tzinfo=timezone.utc) + timedelta(days=1)
    else:
        end_dt = datetime.now(timezone.utc)

    # Calculate start date
    start_dt = end_dt - timedelta(days=args.days)

    # Format timestamps for API (ISO format with Z suffix)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    start, end = start_dt.strftime(fmt), end_dt.strftime(fmt)
    print(f"Window: {start} to {end}, feed={args.feed}")

    # Get authentication headers
    headers = _headers()

    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Fetch data for each symbol
    for symbol in args.symbols:
        symbol = symbol.upper()
        print(f"Fetching {symbol}")
        rows = fetch_symbol(symbol, start, end, args.feed, headers)

        # Save to CSV
        path = outdir / f"{symbol.lower()}_trades.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["timestamp", "price",
                                              "size", "exchange",
                                              "conditions"])
            w.writeheader()
            w.writerows(rows)
        print(f"  saved {len(rows):,} trades to {path}")


if __name__ == "__main__":
    main()