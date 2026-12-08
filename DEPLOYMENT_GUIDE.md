# YieldMind AI — $0 Automated Deployment & 24/7 Operations Guide

Your complete quantitative website and Machine Learning pipeline is located inside `/home/user/macro_ai`.

It is engineered so that **every single component runs for $0.00/month** with **zero paid API keys**:
- **Bonds, TIPS Real Yields, Breakevens & Credit Spreads:** Pulled directly from **FRED (St. Louis Fed)** no-key CSV endpoints (`DFII10`, `DFII5`, `DGS2`, `DGS10`, `DGS30`, `DTB3`, `T10Y2Y`, `T10YIE`, `BAMLH0A0HYM2`, `EFFR`, `DTWEXBGS`, `VIXCLS` + 7 Foreign 10Y Sovereign Bond Benchmarks + `CBBTCUSD`).
- **Spot BTCUSD Live Flows:** Pulled directly from **CoinGlass (`coinglass.com/currencies/BTC`)** public SSR snapshot (24h Spot Volume, Spot Turnover, Spot BTC ETF Net Inflows, Open Interest, 24h Liquidations, Funding Rate, and Fear & Greed).
- **Live XAUUSD & 7 USD Forex Majors Candles:** Pulled from **Yahoo Finance** public chart feed (`GC=F`, `EURUSD`, `GBPUSD`, `USDJPY`, `USDCHF`, `AUDUSD`, `USDCAD`, `NZDUSD`).
- **3-Model Walk-Forward Machine Learning Engine:** `LogisticRegression` + `HistGradientBoostingClassifier` + `RandomForestClassifier` + Quantitative Bond Pressure Index.

---

## Folder Structure

```text
macro_ai/
├── .github/workflows/
│   └── auto_update_ml.yml      # Runs every 2 hours (0 */2 * * *) for free on GitHub Actions
├── engine/
│   ├── data_fetcher.py         # Live FRED + CoinGlass + Yahoo Finance ingestion
│   └── ml_pipeline.py          # Bond feature engineering, Walk-Forward ML & JSON generator
├── web/
│   ├── index.html              # Dark Institutional AI Terminal + Client-Side AI Analyst
│   └── data/
│       └── latest_predictions.json  # Auto-updated ML predictions & bond curves
├── server.py                   # Optional FastAPI live backend for on-demand retraining
├── requirements.txt            # Python package dependencies
└── vercel.json                 # Zero-config Vercel / Cloudflare static deployment config
```

---

## How to Launch Online 100% Free (Takes ~5 Minutes)

### Step 1: Create a Free Public GitHub Repository
1. Go to [github.com/new](https://github.com/new) and create a **Public** repository (public repositories get **unlimited free GitHub Actions minutes**).
2. Upload the contents of the `macro_ai/` folder into your repository.

### Step 2: Turn On the Free 2-Hour Automated ML Bot
1. In your GitHub repository, click **Settings → Actions → General**.
2. Scroll down to **Workflow permissions** and select **"Read and write permissions"**, then click **Save**.
3. Open the **Actions** tab, select **"YieldMind AI — Automated 2-Hour FRED + CoinGlass + ML Update"**, and click **"Run workflow"** once to test it immediately.
4. From that moment on, GitHub's cloud servers will wake up **every 2 hours (`0 */2 * * *`)**, fetch the latest FRED bond/real-yield curves + CoinGlass Spot BTC flows, retrain all 9 ML models, and commit fresh predictions into `web/data/latest_predictions.json`.

### Step 3: Publish Your Website Free (Choose Option A or Option B)

#### Option A — Vercel or Cloudflare Pages (Recommended — Instant Global CDN, $0)
1. Sign in to [vercel.com](https://vercel.com) (free Hobby plan) with your GitHub account.
2. Click **Add New → Project** and import your GitHub repository.
3. Because `vercel.json` is already included (`"outputDirectory": "web"`), just click **Deploy**.
4. **Automatic Live Updates:** Every 2 hours when GitHub Actions pushes updated ML predictions to your repo, Vercel automatically updates your live website within ~10 seconds!

#### Option B — GitHub Pages (100% Inside GitHub, $0)
1. In your GitHub repository, go to **Settings → Pages**.
2. Under **Build and deployment**, set **Source** to `Deploy from a branch`, select branch `main`, and folder `/web` (or root if you move `web` files to root), or use Vercel with one click.

#### Option C — Full Python Backend Hosting (Optional, $0 Free Tier on Render / Hugging Face Spaces)
If you also want the **"Refresh Live Data & Retrain ML"** button to trigger live Python retraining on click (in addition to the 2-hour cron schedule):
- Deploy on **Render.com (Free Web Service)** or **Hugging Face Spaces (Free Docker/Python CPU Space)** with start command:
  ```bash
  uvicorn server:app --host 0.0.0.0 --port $PORT
  ```
