"""
Step 4A: FastAPI Live Web Server + AI Macro Analyst Query Engine
Serves:
  - Static Dark Institutional AI Terminal (`web/index.html` + static JSON fallback for Vercel/GitHub Pages)
  - `GET /api/predictions` — Instant latest FRED + CoinGlass + ML Daily Bias payload
  - `POST /api/refresh` — Re-runs live FRED + CoinGlass + Yahoo ingestion & ML retraining on demand
  - `POST /api/ask-ai` — Quantitative AI Macro Analyst Q&A grounded in live Bond, Yield & CoinGlass data
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = ROOT_DIR / "engine"
DATA_DIR = ROOT_DIR / "data"
WEB_DIR = ROOT_DIR / "web"

sys.path.insert(0, str(ENGINE_DIR))
from ml_pipeline import run_full_pipeline  # noqa: E402

app = FastAPI(title="YieldMind AI — Institutional Bond & Macro ML Terminal")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_refresh_lock = threading.Lock()


class AskAIRequest(BaseModel):
    question: str
    selected_symbol: str = "XAUUSD"


def _load_payload() -> Dict[str, Any]:
    pred_path = DATA_DIR / "latest_predictions.json"
    if not pred_path.exists():
        payload = run_full_pipeline()
    else:
        with open(pred_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    # Keep a synchronized copy inside web/data/ so static hosting (GitHub Pages/Vercel) works with zero server too
    web_data_dir = WEB_DIR / "data"
    web_data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pred_path, web_data_dir / "latest_predictions.json")
    return payload


def _answer_macro_question(question: str, selected_symbol: str, data: Dict[str, Any]) -> str:
    q = question.lower().strip()
    assets = data.get("assets", {})
    bonds = data.get("bond_monitor", {}).get("series", {})
    sov = data.get("bond_monitor", {}).get("sovereign_spreads", {})
    cg = data.get("coinglass_spot_btc", {})
    regime = data.get("macro_regime", {})

    # Detect if user mentioned a specific asset in their question
    target_sym = selected_symbol.upper()
    aliases = {
        "gold": "XAUUSD",
        "xau": "XAUUSD",
        "xauusd": "XAUUSD",
        "btc": "BTCUSD",
        "bitcoin": "BTCUSD",
        "btcusd": "BTCUSD",
        "coinglass": "BTCUSD",
        "eur": "EURUSD",
        "eurusd": "EURUSD",
        "euro": "EURUSD",
        "gbp": "GBPUSD",
        "gbpusd": "GBPUSD",
        "cable": "GBPUSD",
        "jpy": "USDJPY",
        "usdjpy": "USDJPY",
        "yen": "USDJPY",
        "chf": "USDCHF",
        "usdchf": "USDCHF",
        "franc": "USDCHF",
        "aud": "AUDUSD",
        "audusd": "AUDUSD",
        "aussie": "AUDUSD",
        "cad": "USDCAD",
        "usdcad": "USDCAD",
        "loonie": "USDCAD",
        "nzd": "NZDUSD",
        "nzdusd": "NZDUSD",
        "kiwi": "NZDUSD",
    }
    for word, sym in aliases.items():
        if word in q:
            target_sym = sym
            break

    dfii10 = bonds.get("DFII10", {})
    dgs2 = bonds.get("DGS2", {})
    dgs10 = bonds.get("DGS10", {})
    t10y2y = bonds.get("T10Y2Y", {})
    hy = bonds.get("BAMLH0A0HYM2", {})
    t10yie = bonds.get("T10YIE", {})

    # Best setups / strongest conviction scan
    if any(k in q for k in ["best", "strongest", "top", "trade", "highest", "opportunity", "scan", "summary", "all"]):
        ranked = sorted(
            assets.values(),
            key=lambda a: a.get("directional_confidence_pct", 50.0),
            reverse=True,
        )
        top3 = ranked[:3]
        lines = [
            f"**Global Bond Regime:** {regime.get('headline')} — US 10Y Real Yield (`DFII10`) at **{dfii10.get('value')}%** ({dfii10.get('chg_5d_bps'):+.1f} bps 5D), US 2Y Policy Yield (`DGS2`) at **{dgs2.get('value')}%**, 2s10s Curve at **{regime.get('us_2s10s_curve_bps'):+.0f} bps**.",
            "",
            "**Highest-Conviction ML Daily Biases Right Now:**",
        ]
        for idx, item in enumerate(top3, 1):
            sym = item["symbol"]
            bt = item["backtest"]
            d0 = item["drivers"][0] if item["drivers"] else {"factor": "Yields", "reading": ""}
            lines.append(
                f"{idx}. **{sym}** — **{item['daily_bias']}** ({item['directional_confidence_pct']}% ML prob | High-Conv OOS Win Rate: {bt['high_conviction_winrate_pct']}%). Key catalyst: *{d0['factor']} ({d0['reading']})*."
            )
        xau = assets.get("XAUUSD", {})
        btc = assets.get("BTCUSD", {})
        lines.append("")
        lines.append(
            f"**Flagship Benchmarks:** **XAUUSD** is **{xau.get('daily_bias')}** ({xau.get('directional_confidence_pct')}%) & **Spot BTCUSD** is **{btc.get('daily_bias')}** ({btc.get('directional_confidence_pct')}%, CoinGlass ETF Net Flow {cg.get('etf_net_inflow_str', 'N/A')})."
        )
        return "\n".join(lines)

    # Yield curve / Real yields specific question
    if any(k in q for k in ["curve", "real yield", "tips", "bond", "yields", "fed", "inflation", "breakeven"]):
        return (
            f"**Live FRED Treasury & Real-Yield Breakdown:**\n"
            f"• **US 10Y TIPS Real Yield (`DFII10`):** **{dfii10.get('value')}%** ({dfii10.get('chg_1d_bps'):+.1f} bps 1D / {dfii10.get('chg_5d_bps'):+.1f} bps 5D) — Z-Score: `{dfii10.get('zscore_20d')}`. Real yields above ~2.5% create a structural carry headwind for non-yielding XAUUSD unless inflation expectations accelerate.\n"
            f"• **US 2Y Fed Policy Yield (`DGS2`):** **{dgs2.get('value')}%** ({dgs2.get('chg_1d_bps'):+.1f} bps 1D / {dgs2.get('chg_5d_bps'):+.1f} bps 5D) — anchors front-end USD rate differentials across all 7 Forex Majors.\n"
            f"• **US 10Y Nominal (`DGS10`) & 2s10s Curve (`T10Y2Y`):** 10Y is **{dgs10.get('value')}%**, putting the 2s10s curve at **{regime.get('us_2s10s_curve_bps'):+.0f} bps** while 10Y Breakeven Inflation (`T10YIE`) sits at **{t10yie.get('value')}%**.\n"
            f"• **Credit Appetite (`BAMLH0A0HYM2`):** High-Yield OAS is **{hy.get('value')}%** ({hy.get('chg_5d_bps'):+.1f} bps 5D), filtering risk appetite for Spot BTCUSD, AUDUSD, and NZDUSD."
        )

    # Specific asset deep-dive response
    asset = assets.get(target_sym, assets.get("XAUUSD", {}))
    quote = asset.get("quote", {})
    bt = asset.get("backtest", {})
    sub = asset.get("submodels", {})
    drivers_txt = "\n".join(
        f"• **{d['factor']}:** `{d['reading']}` (Impact score: `{d['impact']:+.1f}`)"
        for d in asset.get("drivers", [])[:4]
    )

    extra = ""
    if target_sym == "BTCUSD":
        extra = (
            f"\n\n**CoinGlass Live Spot BTCUSD Intelligence:**\n"
            f"• **24h Spot Volume:** `{cg.get('spot_volume_24h_str')}` ({cg.get('spot_volume_change_pct'):+.1f}% 24h) | **Spot Share:** `{cg.get('spot_vs_futures_ratio_pct')}%`\n"
            f"• **Spot BTC ETF Net Flow:** `{cg.get('etf_net_inflow_str')}` ({cg.get('etf_net_inflow_date')})\n"
            f"• **Open Interest & Liquidations:** OI `{cg.get('open_interest_str')}` ({cg.get('open_interest_change_pct'):+.1f}%) | 24h Liq `{cg.get('liquidations_24h_str')}` ({cg.get('long_liquidation_share_pct'):.0f}% Longs)\n"
            f"• **Funding & Fear/Greed:** `{cg.get('funding_rate_pct')}%` | Fear & Greed `{cg.get('fear_greed_value')} ({cg.get('fear_greed_label')})`"
        )
    elif target_sym in sov:
        sv = sov[target_sym]
        extra = (
            f"\n\n**Sovereign 10Y Yield Differential ({target_sym}):**\n"
            f"• US 10Y (`{sv['us_10y']}%`) vs {sv['benchmark']} (`{sv['foreign_10y']}%`) = **`{sv['spread_bps']:+.0f} bps` USD carry spread**."
        )

    return (
        f"**{target_sym} ({quote.get('name')}) — Live Price: `{quote.get('price')}` ({quote.get('change_1d_pct'):+.2f}%)**\n"
        f"• **ML Next-1D Daily Bias:** **{asset.get('daily_bias')}** (`{asset.get('directional_confidence_pct')}%` directional probability | `{asset.get('conviction')}`)\n"
        f"• **Ensemble Sub-Model Votes (Bullish %):** Logistic Macro `{sub.get('logistic_macro_pct')}%` · Gradient Boosting `{sub.get('gradient_boosting_pct')}%` · Random Forest `{sub.get('random_forest_pct')}%`\n"
        f"• **Walk-Forward Out-of-Sample Track Record:** `{bt.get('oos_accuracy_pct')}%` overall accuracy | **`{bt.get('high_conviction_winrate_pct')}%` high-conviction win rate** (Sharpe `{bt.get('annualized_sharpe'):+.2f}`)\n\n"
        f"**Primary Fundamental & Bond Drivers Today:**\n{drivers_txt}{extra}"
    )


@app.get("/api/predictions")
def get_predictions():
    try:
        return JSONResponse(_load_payload())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/refresh")
def refresh_predictions():
    if not _refresh_lock.acquire(blocking=False):
        return JSONResponse({"status": "busy", "message": "Refresh already in progress"})
    try:
        payload = run_full_pipeline()
        web_data_dir = WEB_DIR / "data"
        web_data_dir.mkdir(parents=True, exist_ok=True)
        with open(web_data_dir / "latest_predictions.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return JSONResponse(payload)
    finally:
        _refresh_lock.release()


@app.post("/api/ask-ai")
def ask_ai(req: AskAIRequest):
    data = _load_payload()
    answer = _answer_macro_question(req.question, req.selected_symbol, data)
    return JSONResponse({"answer": answer, "symbol": req.selected_symbol})


@app.get("/api/download-project")
def download_project():
    zip_path = ROOT_DIR.parent / "YieldMind_AI_GitHub_Upload.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="ZIP archive not found")
    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename="YieldMind_AI_GitHub_Upload.zip",
    )


@app.get("/")
def serve_index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
