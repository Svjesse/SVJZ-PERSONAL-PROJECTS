"""
YieldMind AI — V2 Upgraded Multi-Source Data Fetcher
New V2 Institutional Fundamental Inputs ($0, 100% Free):
  - XAUUSD Specific:
      * Silver (`SI=F`) -> Gold/Silver Ratio (precious-metals bull vs fear safe-haven)
      * SPDR Gold Shares (`GLD` Close + Volume) -> Wall Street Physical Gold Institutional Money Flow
      * Copper (`HG=F`) -> Gold/Copper Stagflation vs Growth Ratio
  - Spot BTCUSD Specific:
      * BlackRock Spot BTC ETF (`IBIT` Close + Volume — 738+ trading days!) -> Institutional Spot ETF Flow
      * Nasdaq-100 (`QQQ` Close + Volume) -> Wall Street Tech & Liquidity Risk Appetite + BTC-vs-QQQ Divergence
  - Forex Majors Specific:
      * WTI Crude Oil (`CL=F`) -> USDCAD Canadian Petro-Terms-of-Trade Driver
      * Copper (`HG=F`) -> AUDUSD & NZDUSD Commodity Terms-of-Trade Driver
      * Daily Credit Appetite Ratio (`HYG / IEF`) -> Intraday/Daily Corporate Credit vs Treasury Risk Filter
"""

from __future__ import annotations

import html as html_lib
import io
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import requests

_THIS_DIR = Path(__file__).resolve().parent
DATA_DIR = _THIS_DIR if (_THIS_DIR / "index.html").exists() or (_THIS_DIR / "fred_macro_yields.csv").exists() else (_THIS_DIR.parent / "data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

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
        "name": "Spot BTCUSD Daily History",
        "category": "Crypto Benchmark",
        "unit": "USD",
        "role": "Multi-year daily Spot Bitcoin USD history",
    },
}

FRED_SOVEREIGN_10Y: Dict[str, str] = {
    "DE_10Y": "IRLTLT01DEM156N",
    "UK_10Y": "IRLTLT01GBM156N",
    "JP_10Y": "IRLTLT01JPM156N",
    "CH_10Y": "IRLTLT01CHM156N",
    "AU_10Y": "IRLTLT01AUM156N",
    "CA_10Y": "IRLTLT01CAM156N",
    "NZ_10Y": "IRLTLT01NZM156N",
}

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

# Cross-Asset Fundamental Drivers (Commodities, Physical ETFs, Equity/Credit Risk, V3 Country & Crypto Proxies)
AUX_CROSS_ASSETS: Dict[str, str] = {
    "SILVER": "SI=F",    # Gold/Silver Ratio
    "COPPER": "HG=F",    # AUDUSD, NZDUSD & Gold/Copper Ratio
    "WTI_OIL": "CL=F",   # USDCAD Petro-Terms-of-Trade
    "GLD_ETF": "GLD",    # Physical Gold ETF Institutional Flow
    "QQQ_TECH": "QQQ",   # Nasdaq-100 Institutional Risk Appetite (BTC driver)
    "IBIT_ETF": "IBIT",  # BlackRock Spot BTC ETF Institutional Flow
    "COIN": "COIN",      # V3 Coinbase Institutional US Crypto Proxy (BTC driver)
    "HYG_ETF": "HYG",    # Daily High-Yield Corporate Bond ETF
    "IEF_ETF": "IEF",    # Daily 7-10Y US Treasury Bond ETF
    "EWG": "EWG",        # V3 Germany Equity ETF (EURUSD Cross-Border Flow)
    "EWU": "EWU",        # V3 UK Equity ETF (GBPUSD Cross-Border Flow)
    "EWJ": "EWJ",        # V3 Japan Equity ETF (USDJPY Cross-Border Flow)
    "EWL": "EWL",        # V3 Switzerland Equity ETF (USDCHF Cross-Border Flow)
    "EWA": "EWA",        # V3 Australia Equity ETF (AUDUSD Cross-Border Flow)
    "FXI": "FXI",        # V3 China Large-Cap ETF (AUDUSD/NZDUSD Asia Demand Proxy)
    "EWC": "EWC",        # V3 Canada Equity ETF (USDCAD Cross-Border Flow)
    "ENZL": "ENZL",      # V3 New Zealand Equity ETF (NZDUSD Cross-Border Flow)
}


def _http_get(url: str, timeout: int = 12) -> str:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def _fetch_us_treasury_official_curves(years: list[int]) -> pd.DataFrame:
    nom_frames = []
    real_frames = []
    for yr in years:
        try:
            u_nom = f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{yr}/all?type=daily_treasury_yield_curve&page&_format=csv"
            df_n = pd.read_csv(io.StringIO(_http_get(u_nom, timeout=12)))
            df_n["Date"] = pd.to_datetime(df_n["Date"], errors="coerce")
            nom_frames.append(df_n.dropna(subset=["Date"]).set_index("Date"))
        except Exception as exc:
            print(f"[INFO] Treasury nominal {yr}: {exc}")

        try:
            u_real = f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{yr}/all?type=daily_treasury_real_yield_curve&page&_format=csv"
            df_r = pd.read_csv(io.StringIO(_http_get(u_real, timeout=12)))
            df_r["Date"] = pd.to_datetime(df_r["Date"], errors="coerce")
            real_frames.append(df_r.dropna(subset=["Date"]).set_index("Date"))
        except Exception as exc:
            print(f"[INFO] Treasury real {yr}: {exc}")

    out = pd.DataFrame()
    if nom_frames:
        nom = pd.concat(nom_frames).sort_index()
        nom = nom[~nom.index.duplicated(keep="last")]
        for src, dst in {"3 Mo": "DTB3", "2 Yr": "DGS2", "10 Yr": "DGS10", "30 Yr": "DGS30"}.items():
            if src in nom.columns:
                out[dst] = pd.to_numeric(nom[src], errors="coerce")

    if real_frames:
        real = pd.concat(real_frames).sort_index()
        real = real[~real.index.duplicated(keep="last")]
        for src, dst in [("5 YR", "DFII5"), ("10 YR", "DFII10")]:
            if src in real.columns:
                out[dst] = pd.to_numeric(real[src], errors="coerce")

    if "DGS10" in out.columns and "DGS2" in out.columns:
        out["T10Y2Y"] = (out["DGS10"] - out["DGS2"]).round(3)
    if "DGS10" in out.columns and "DFII10" in out.columns:
        out["T10YIE"] = (out["DGS10"] - out["DFII10"]).round(3)

    return out.sort_index()


def _fetch_nyfed_effr() -> pd.Series:
    url = "https://markets.newyorkfed.org/api/rates/unsecured/effr/last/60.json"
    data = json.loads(_http_get(url, timeout=10))
    rows = {
        pd.to_datetime(item["effectiveDate"]): float(item["percentRate"])
        for item in data.get("refRates", [])
        if "effectiveDate" in item and "percentRate" in item
    }
    return pd.Series(rows, name="EFFR").sort_index()


def _fetch_fred_gateway_single(symbol: str) -> pd.Series | None:
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if api_key:
        try:
            url = f"https://api.stlouisfed.org/fred/series/observations?series_id={symbol}&api_key={api_key}&file_type=json&observation_start=2018-01-01"
            obs = json.loads(_http_get(url, timeout=10)).get("observations", [])
            s = pd.Series(
                {pd.to_datetime(o["date"]): pd.to_numeric(o["value"], errors="coerce") for o in obs},
                name=symbol,
            ).dropna()
            return s.sort_index()
        except Exception:
            pass

    try:
        url = f"https://www.ivo-welch.info/cgi-bin/fredwrap?symbol={symbol}"
        raw = _http_get(url, timeout=8)
        df = pd.read_csv(io.StringIO(raw))
        dcol, vcol = df.columns[0], df.columns[1]
        dates = pd.to_datetime(df[dcol].astype(str), format="%Y%m%d", errors="coerce")
        vals = pd.to_numeric(df[vcol], errors="coerce")
        s = pd.Series(vals.values, index=dates, name=symbol).dropna()
        return s[s.index >= "2018-01-01"].sort_index()
    except Exception:
        return None


def fetch_yahoo_ohlc(ticker: str, range_str: str = "8y") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range={range_str}"
    raw = _http_get(url, timeout=15)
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


def fetch_all_fred_data(start_date: str = "2018-01-01") -> pd.DataFrame:
    csv_path = DATA_DIR / "fred_macro_yields.csv"
    if csv_path.exists():
        base_df = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    else:
        base_df = pd.DataFrame()

    now_year = datetime.now(timezone.utc).year
    years_to_pull = [now_year - 1, now_year] if not base_df.empty else list(range(2019, now_year + 1))

    treas_df = _fetch_us_treasury_official_curves(years_to_pull)
    if not treas_df.empty:
        base_df = base_df.combine_first(treas_df)
        for col in treas_df.columns:
            base_df.loc[treas_df.index, col] = treas_df[col]

    try:
        effr_s = _fetch_nyfed_effr()
        if not effr_s.empty:
            base_df = base_df.reindex(base_df.index.union(effr_s.index)).sort_index()
            base_df.loc[effr_s.index, "EFFR"] = effr_s
    except Exception as exc:
        print(f"[WARN] NY Fed EFFR fallback: {exc}")

    hy_s = _fetch_fred_gateway_single("BAMLH0A0HYM2")
    if hy_s is not None and not hy_s.empty:
        base_df = base_df.reindex(base_df.index.union(hy_s.index)).sort_index()
        base_df.loc[hy_s.index, "BAMLH0A0HYM2"] = hy_s

    try:
        vix_df, _ = fetch_yahoo_ohlc("%5EVIX", range_str="8y")
        base_df = base_df.reindex(base_df.index.union(vix_df.index)).sort_index()
        base_df.loc[vix_df.index, "VIXCLS"] = vix_df["close"].round(2)
    except Exception as exc:
        print(f"[WARN] VIX update: {exc}")

    try:
        btc_df, _ = fetch_yahoo_ohlc("BTC-USD", range_str="8y")
        base_df = base_df.reindex(base_df.index.union(btc_df.index)).sort_index()
        base_df.loc[btc_df.index, "CBBTCUSD"] = btc_df["close"].round(2)
    except Exception as exc:
        print(f"[WARN] BTC history update: {exc}")

    try:
        dxy_df, _ = fetch_yahoo_ohlc("DX-Y.NYB", range_str="8y")
        base_df = base_df.reindex(base_df.index.union(dxy_df.index)).sort_index()
        base_df.loc[dxy_df.index, "DXY_LIVE"] = dxy_df["close"].round(3)
        if "DTWEXBGS" in base_df.columns and not base_df["DTWEXBGS"].dropna().empty:
            last_dt = base_df["DTWEXBGS"].dropna().index[-1]
            last_val = float(base_df["DTWEXBGS"].dropna().iloc[-1])
            dxy_tail = dxy_df["close"].loc[last_dt:]
            if len(dxy_tail) >= 2:
                scaled = last_val * (dxy_tail / float(dxy_tail.iloc[0]))
                base_df.loc[scaled.index, "DTWEXBGS"] = scaled.round(4)
    except Exception as exc:
        print(f"[WARN] USD index update: {exc}")

    # V2 Cross-Asset Fundamental Drivers (Silver, Copper, Oil, GLD Price/Vol, QQQ Price/Vol, IBIT Price/Vol, HYG/IEF)
    for alias, ticker in AUX_CROSS_ASSETS.items():
        try:
            adf, _ = fetch_yahoo_ohlc(ticker, range_str="8y")
            base_df = base_df.reindex(base_df.index.union(adf.index)).sort_index()
            base_df.loc[adf.index, f"{alias}_CLOSE"] = adf["close"]
            if "volume" in adf.columns:
                base_df.loc[adf.index, f"{alias}_VOL"] = adf["volume"]
        except Exception as exc:
            print(f"[WARN] Aux {alias} ({ticker}): {exc}")

    return base_df.loc[start_date:].sort_index()


def _parse_scaled_number(val_str: str) -> float:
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
    url = "https://www.coinglass.com/currencies/BTC"
    snapshot: Dict[str, Any] = {
        "source": "CoinGlass Live (coinglass.com/currencies/BTC)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
    }
    try:
        raw_html = _http_get(url, timeout=15)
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

        sv = snapshot.get("spot_volume_24h_usd", 0.0)
        fv = snapshot.get("futures_volume_24h_usd", 0.0)
        if sv > 0 and fv > 0:
            snapshot["spot_vs_futures_ratio_pct"] = round((sv / (sv + fv)) * 100.0, 2)

    except Exception as exc:
        snapshot["status"] = f"degraded: {exc}"

    return snapshot


def collect_all_market_data() -> Dict[str, Any]:
    t0 = time.time()
    print("[1/3] Fetching V2 US Treasury Yields, TIPS Real Yields & Cross-Asset Fundamentals...")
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
    print(f"[DONE] V2 Ingestion completed in {elapsed}s | Macro cols: {fred_df.shape[1]} | Assets: {prices_df.shape[1]}")
    return {
        "fred_df": fred_df,
        "prices_df": prices_df,
        "ohlc_store": ohlc_store,
        "coinglass_btc": coinglass_btc,
        "live_quotes": live_quotes,
    }


if __name__ == "__main__":
    collect_all_market_data()
