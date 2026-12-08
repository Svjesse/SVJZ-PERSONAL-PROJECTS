"""
Step 3A: Automated Free Data Fetcher
Sources:
1. FRED (St. Louis Fed) — Direct CSV endpoints (No API Key, $0):
   - Bonds & Real Yields: DFII10, DFII5, DGS2, DGS10, DGS30, DTB3, T10Y2Y, T10YIE, BAMLH0A0HYM2, EFFR, DTWEXBGS, VIXCLS
   - Foreign 10Y Sovereign Anchors: DE (EU), UK, JP, CH, AU, CA, NZ
   - Historical Spot BTCUSD: CBBTCUSD
2. CoinGlass (coinglass.com/currencies/BTC) — Free Public Live Spot BTC Snapshot ($0):
   - Live Spot BTC Price, 24h Spot Volume & % Change, Spot Turnover, Spot BTC ETF Net Inflow,
     Open Interest & Unwinding, 24h Liquidations, Funding Rate, Crypto Fear & Greed Index
3. Yahoo Finance Public Chart Endpoint — Live Daily OHLC for XAUUSD & 7 USD Forex Majors ($0):
   - XAUUSD (GC=F), EURUSD, GBPUSD, USDJPY, USDCHF, AUDUSD, USDCAD, NZDUSD
"""

from __future__ import annotations

import html as html_lib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

# Core Daily FRED Bond, Real Yield, Liquidity & Spot BTC Series
FRED_DAILY_SERIES: Dict[str, Dict[str, str]] = {
    "DFII10": {
        "name": "US 10Y TIPS Real Yield",
        "category": "Real Yields",
        "unit": "%",
        "role": "Primary inverse valuation driver for XAUUSD & Spot BTCUSD",
    },
    "DFII5": {
        "name": "US 5Y TIPS Real Yield",
        "category": "Real Yields",
        "unit": "%",
        "role": "Medium-term real rate tightening & 5s10s real slope",
    },
    "DGS2": {
        "name": "US 2Y Nominal Treasury Yield",
        "category": "Nominal Yields",
        "unit": "%",
        "role": "Federal Reserve policy expectations; #1 short-term USD Forex driver",
    },
    "DGS10": {
        "name": "US 10Y Nominal Treasury Yield",
        "category": "Nominal Yields",
        "unit": "%",
        "role": "Global sovereign benchmark yield across G10 FX & Gold",
    },
    "DGS30": {
        "name": "US 30Y Long Bond Yield",
        "category": "Nominal Yields",
        "unit": "%",
        "role": "Long-end fiscal & term-premium anchor",
    },
    "DTB3": {
        "name": "US 3M T-Bill Yield",
        "category": "Money Market",
        "unit": "%",
        "role": "Front-end cash carry benchmark (10Y-3M recession curve)",
    },
    "T10Y2Y": {
        "name": "US 10Y-2Y Yield Curve Spread",
        "category": "Yield Curve",
        "unit": "%",
        "role": "Curve steepening vs inversion regime for cyclical vs safe-haven FX",
    },
    "T10YIE": {
        "name": "US 10Y Breakeven Inflation",
        "category": "Inflation Expectations",
        "unit": "%",
        "role": "Market-implied inflation expectations (DGS10 minus DFII10)",
    },
    "BAMLH0A0HYM2": {
        "name": "US High-Yield Credit Spread (OAS)",
        "category": "Credit & Risk",
        "unit": "%",
        "role": "Corporate bond stress; risk-on/off filter for BTCUSD, AUDUSD, NZDUSD",
    },
    "EFFR": {
        "name": "Effective Federal Funds Rate",
        "category": "Central Bank",
        "unit": "%",
        "role": "Overnight Fed policy rate anchor (2Y minus EFFR policy expectations)",
    },
    "DTWEXBGS": {
        "name": "Nominal Broad US Dollar Index",
        "category": "USD Liquidity",
        "unit": "Index",
        "role": "Trade-weighted USD macro confirmation",
    },
    "VIXCLS": {
        "name": "CBOE Volatility Index (VIX)",
        "category": "Credit & Risk",
        "unit": "Pts",
        "role": "Cross-asset volatility & safe-haven flow trigger",
    },
    "CBBTCUSD": {
        "name": "FRED Spot BTCUSD",
        "category": "Crypto Benchmark",
        "unit": "USD",
        "role": "Multi-year daily Spot Bitcoin USD history on FRED",
    },
}

# Sovereign 10Y Benchmarks on FRED for Yield Differentials
FRED_SOVEREIGN_10Y: Dict[str, str] = {
    "DE_10Y": "IRLTLT01DEM156N",  # Germany Bund 10Y (EUR anchor)
    "UK_10Y": "IRLTLT01GBM156N",  # UK Gilt 10Y (GBP anchor)
    "JP_10Y": "IRLTLT01JPM156N",  # Japan JGB 10Y (JPY anchor)
    "CH_10Y": "IRLTLT01CHM156N",  # Swiss Conf 10Y (CHF anchor)
    "AU_10Y": "IRLTLT01AUM156N",  # Australia Gov 10Y (AUD anchor)
    "CA_10Y": "IRLTLT01CAM156N",  # Canada Gov 10Y (CAD anchor)
    "NZ_10Y": "IRLTLT01NZM156N",  # New Zealand Gov 10Y (NZD anchor)
}

# Live Market Price Feeds (XAUUSD + 7 USD Forex Majors)
YAHOO_MARKETS: Dict[str, Dict[str, Any]] = {
    "XAUUSD": {
        "ticker": "GC=F",
        "name": "Gold Spot / USD",
        "group": "Commodities",
        "invert": False,
        "decimals": 2,
        "primary_bond": "DFII10",
    },
    "EURUSD": {
        "ticker": "EURUSD=X",
        "name": "Euro / US Dollar",
        "group": "Forex Majors",
        "invert": False,
        "decimals": 4,
        "primary_bond": "DGS2",
        "sov_10y": "DE_10Y",
    },
    "GBPUSD": {
        "ticker": "GBPUSD=X",
        "name": "British Pound / US Dollar",
        "group": "Forex Majors",
        "invert": False,
        "decimals": 4,
        "primary_bond": "DGS2",
        "sov_10y": "UK_10Y",
    },
    "USDJPY": {
        "ticker": "JPY=X",
        "name": "US Dollar / Japanese Yen",
        "group": "Forex Majors",
        "invert": False,
        "decimals": 3,
        "primary_bond": "DGS10",
        "sov_10y": "JP_10Y",
    },
    "USDCHF": {
        "ticker": "CHF=X",
        "name": "US Dollar / Swiss Franc",
        "group": "Forex Majors",
        "invert": False,
        "decimals": 4,
        "primary_bond": "DFII10",
        "sov_10y": "CH_10Y",
    },
    "AUDUSD": {
        "ticker": "AUDUSD=X",
        "name": "Australian Dollar / US Dollar",
        "group": "Forex Majors",
        "invert": False,
        "decimals": 4,
        "primary_bond": "BAMLH0A0HYM2",
        "sov_10y": "AU_10Y",
    },
    "USDCAD": {
        "ticker": "CAD=X",
        "name": "US Dollar / Canadian Dollar",
        "group": "Forex Majors",
        "invert": False,
        "decimals": 4,
        "primary_bond": "DGS2",
        "sov_10y": "CA_10Y",
    },
    "NZDUSD": {
        "ticker": "NZDUSD=X",
        "name": "New Zealand Dollar / US Dollar",
        "group": "Forex Majors",
        "invert": False,
        "decimals": 4,
        "primary_bond": "BAMLH0A0HYM2",
        "sov_10y": "NZ_10Y",
    },
}


def _http_get(url: str, timeout: int = 12, browser_ua: bool = False) -> str:
    headers = {"User-Agent": USER_AGENT} if browser_ua else {"User-Agent": "python-requests/2.32"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def fetch_fred_series(series_id: str, start_date: str = "2018-01-01") -> pd.Series:
    """Download a single FRED series via direct no-key CSV endpoint."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    last_err = None
    for attempt in range(3):
        try:
            raw_csv = _http_get(url, timeout=10)
            df = pd.read_csv(io.StringIO(raw_csv))
            date_col = df.columns[0]
            val_col = df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
            s = df[val_col].loc[start_date:]
            s.name = series_id
            return s
        except Exception as exc:
            last_err = exc
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Failed FRED {series_id}: {last_err}")


def fetch_all_fred_data(start_date: str = "2018-01-01") -> pd.DataFrame:
    """Fetch all daily US yields/bonds + sovereign 10Y anchors + CBBTCUSD from FRED concurrently."""
    series_map: Dict[str, pd.Series] = {}
    tasks: Dict[str, str] = {sid: sid for sid in FRED_DAILY_SERIES}
    tasks.update(FRED_SOVEREIGN_10Y)

    with ThreadPoolExecutor(max_workers=6) as pool:
        fut_to_alias = {
            pool.submit(fetch_fred_series, sid, start_date): alias
            for alias, sid in tasks.items()
        }
        for fut in as_completed(fut_to_alias):
            alias = fut_to_alias[fut]
            try:
                s = fut.result()
                s.name = alias
                series_map[alias] = s
            except Exception as exc:
                print(f"[WARN] {alias}: {exc}")

    df = pd.DataFrame(series_map).sort_index()
    return df


def fetch_yahoo_ohlc(ticker: str, range_str: str = "8y") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch daily OHLC + latest intraday regularMarketPrice from Yahoo Finance."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range={range_str}"
    raw = _http_get(url, timeout=15, browser_ua=True)
    payload = json.loads(raw)
    result = payload["chart"]["result"][0]
    meta = result.get("meta", {})
    timestamps = result.get("timestamp", [])
    quote = result["indicators"]["quote"][0]

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize()
    df = pd.DataFrame(
        {
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        },
        index=dates,
    )
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"]).sort_index()
    return df, meta


def _parse_scaled_number(val_str: str) -> float:
    """Convert strings like '+$214.0M', '$6.03B', '46,376.3' into float."""
    if not val_str:
        return 0.0
    s = val_str.strip().replace(",", "").replace("$", "")
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("+-")
    mult = 1.0
    if s.endswith("B"):
        mult = 1e9
        s = s[:-1]
    elif s.endswith("M"):
        mult = 1e6
        s = s[:-1]
    elif s.endswith("K"):
        mult = 1e3
        s = s[:-1]
    try:
        return sign * float(s) * mult
    except ValueError:
        return 0.0


def fetch_coinglass_spot_btc() -> Dict[str, Any]:
    """
    Scrape CoinGlass public /currencies/BTC SSR page for live Spot BTC metrics ($0, no API key).
    Extracts: Live Spot BTC Price, 24h % Change, 24h High/Low, 24h Spot Volume & % Change,
    Spot Turnover %, Spot ETF Net Inflow, Open Interest & 24h Change, Funding Rate,
    24h Liquidations & Long %, Fear & Greed Index, and CoinGlass automated flow note.
    """
    url = "https://www.coinglass.com/currencies/BTC"
    snapshot: Dict[str, Any] = {
        "source": "CoinGlass Live (coinglass.com/currencies/BTC)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
    }
    try:
        raw_html = _http_get(url, timeout=15, browser_ua=True)
        clean = re.sub(r"<script.*?</script>", " ", raw_html, flags=re.S)
        clean = re.sub(r"<style.*?</style>", " ", clean, flags=re.S)
        clean = re.sub(r"<[^>]+>", " ", clean)
        clean = html_lib.unescape(clean).replace("−", "-")
        clean = re.sub(r"\s+", " ", clean).strip()

        def grab(pattern: str):
            m = re.search(pattern, clean, re.I)
            return m.groups() if m else None

        p_match = grab(r"Bitcoin\s*·\s*BTC\s*#\s*1\s*\$([\d,\.]+)\s*([+-]?[\d\.]+)%")
        if p_match:
            snapshot["price_usd"] = _parse_scaled_number(p_match[0])
            snapshot["change_24h_pct"] = float(p_match[1])

        lh_match = grab(r"24h Low\s*24h High\s*\$([\d,\.]+)\s*\$([\d,\.]+)")
        if lh_match:
            snapshot["low_24h"] = _parse_scaled_number(lh_match[0])
            snapshot["high_24h"] = _parse_scaled_number(lh_match[1])

        mcap_match = grab(r"Market Cap\s*\?\s*(\$[\d,\.]+[BMK])")
        if mcap_match:
            snapshot["market_cap_str"] = mcap_match[0]
            snapshot["market_cap_usd"] = _parse_scaled_number(mcap_match[0])

        spot_match = grab(r"24h Spot Volume\s*\?\s*(\$[\d,\.]+[BMK])\s*([+-]?[\d\.]+)%")
        if spot_match:
            snapshot["spot_volume_24h_str"] = spot_match[0]
            snapshot["spot_volume_24h_usd"] = _parse_scaled_number(spot_match[0])
            snapshot["spot_volume_change_pct"] = float(spot_match[1])

        fut_match = grab(r"24h Futures Volume\s*\?\s*(\$[\d,\.]+[BMK])\s*([+-]?[\d\.]+)%")
        if fut_match:
            snapshot["futures_volume_24h_str"] = fut_match[0]
            snapshot["futures_volume_24h_usd"] = _parse_scaled_number(fut_match[0])
            snapshot["futures_volume_change_pct"] = float(fut_match[1])

        oi_match = grab(r"Open Interest\s*\?\s*(\$[\d,\.]+[BMK])\s*([+-]?[\d\.]+)%")
        if oi_match:
            snapshot["open_interest_str"] = oi_match[0]
            snapshot["open_interest_usd"] = _parse_scaled_number(oi_match[0])
            snapshot["open_interest_change_pct"] = float(oi_match[1])

        fr_match = grab(r"Funding Rate\s*([+-]?[\d\.]+)%\s*([+-]?[\d\.]+)%\s*annualized")
        if fr_match:
            snapshot["funding_rate_pct"] = float(fr_match[0])
            snapshot["funding_annualized_pct"] = float(fr_match[1])

        liq_match = grab(r"24h Liquidations\s*(\$[\d,\.]+[BMK])\s*Longs\s*([\d\.]+)%")
        if liq_match:
            snapshot["liquidations_24h_str"] = liq_match[0]
            snapshot["liquidations_24h_usd"] = _parse_scaled_number(liq_match[0])
            snapshot["long_liquidation_share_pct"] = float(liq_match[1])

        etf_match = grab(r"ETF Net Inflow\s*([+-]?\$[\d,\.]+[BMK])\s*([\d-]+)")
        if etf_match:
            snapshot["etf_net_inflow_str"] = etf_match[0]
            snapshot["etf_net_inflow_usd"] = _parse_scaled_number(etf_match[0])
            snapshot["etf_net_inflow_date"] = etf_match[1]

        fg_match = grab(r"Fear & Greed\s*(\d+)\s*([A-Za-z ]+?)\s*More stats")
        if fg_match:
            snapshot["fear_greed_value"] = int(fg_match[0])
            snapshot["fear_greed_label"] = fg_match[1].strip()

        turn_match = grab(r"Spot View\s*Turnover\s*([\d\.]+)%")
        if turn_match:
            snapshot["spot_turnover_pct"] = float(turn_match[0])

        note_match = grab(r"Not investment advice\.\s*(BTC is .*?)\s*24h Liquidations")
        if note_match:
            snapshot["flow_brief"] = note_match[0].strip()

        # Compute Spot-to-Derivatives Ratio (High spot share = healthier organic demand)
        sv = snapshot.get("spot_volume_24h_usd", 0.0)
        fv = snapshot.get("futures_volume_24h_usd", 0.0)
        if sv > 0 and fv > 0:
            snapshot["spot_vs_futures_ratio_pct"] = round((sv / (sv + fv)) * 100.0, 2)

    except Exception as exc:
        snapshot["status"] = f"degraded: {exc}"

    return snapshot


def collect_all_market_data() -> Dict[str, Any]:
    """Run full data ingestion from FRED, CoinGlass, and Yahoo Finance."""
    t0 = time.time()
    print("[1/3] Fetching FRED Bonds, Real Yields, Credit Spreads & Spot BTC History...")
    fred_df = fetch_all_fred_data(start_date="2018-01-01")
    fred_df.to_csv(DATA_DIR / "fred_macro_yields.csv")

    print("[2/3] Fetching CoinGlass Live Spot BTCUSD Flows & Institutional Metrics...")
    coinglass_btc = fetch_coinglass_spot_btc()
    with open(DATA_DIR / "coinglass_btc_live.json", "w", encoding="utf-8") as f:
        json.dump(coinglass_btc, f, indent=2)

    print("[3/3] Fetching Live OHLC Price Feeds for XAUUSD & 7 USD Forex Majors...")
    prices_dict: Dict[str, pd.Series] = {}
    ohlc_store: Dict[str, pd.DataFrame] = {}
    live_quotes: Dict[str, Dict[str, Any]] = {}

    for symbol, cfg in YAHOO_MARKETS.items():
        df_ohlc, meta = fetch_yahoo_ohlc(cfg["ticker"], range_str="8y")
        ohlc_store[symbol] = df_ohlc
        prices_dict[symbol] = df_ohlc["close"]
        prev_close = float(df_ohlc["close"].iloc[-2]) if len(df_ohlc) >= 2 else float(df_ohlc["close"].iloc[-1])
        live_price = float(meta.get("regularMarketPrice") or df_ohlc["close"].iloc[-1])
        live_quotes[symbol] = {
            "symbol": symbol,
            "name": cfg["name"],
            "group": cfg["group"],
            "decimals": cfg["decimals"],
            "price": round(live_price, cfg["decimals"]),
            "prev_close": round(prev_close, cfg["decimals"]),
            "change_1d_pct": round(((live_price / prev_close) - 1.0) * 100.0, 3),
            "last_date": str(df_ohlc.index[-1].date()),
        }

    # Add Spot BTCUSD series from FRED CBBTCUSD + append/update today's live CoinGlass Spot price
    btc_series = fred_df["CBBTCUSD"].dropna().copy()
    if coinglass_btc.get("price_usd"):
        today_ts = pd.Timestamp(datetime.now(timezone.utc).date())
        btc_series.loc[today_ts] = float(coinglass_btc["price_usd"])
        btc_series = btc_series.sort_index()

    prices_dict["BTCUSD"] = btc_series
    btc_prev = float(btc_series.iloc[-2]) if len(btc_series) >= 2 else float(btc_series.iloc[-1])
    btc_live = float(coinglass_btc.get("price_usd") or btc_series.iloc[-1])
    btc_chg = coinglass_btc.get("change_24h_pct")
    if btc_chg is None:
        btc_chg = round(((btc_live / btc_prev) - 1.0) * 100.0, 2)

    live_quotes["BTCUSD"] = {
        "symbol": "BTCUSD",
        "name": "Spot Bitcoin / US Dollar",
        "group": "Spot Crypto",
        "decimals": 1,
        "price": round(btc_live, 1),
        "prev_close": round(btc_prev, 1),
        "change_1d_pct": round(float(btc_chg), 2),
        "last_date": str(btc_series.index[-1].date()),
    }

    prices_df = pd.DataFrame(prices_dict).sort_index()
    prices_df.to_csv(DATA_DIR / "market_prices_daily.csv")

    elapsed = round(time.time() - t0, 2)
    print(f"[DONE] Ingestion completed in {elapsed}s | FRED cols: {fred_df.shape[1]} | Assets: {prices_df.shape[1]}")
    return {
        "fred_df": fred_df,
        "prices_df": prices_df,
        "ohlc_store": ohlc_store,
        "coinglass_btc": coinglass_btc,
        "live_quotes": live_quotes,
    }


if __name__ == "__main__":
    collect_all_market_data()
