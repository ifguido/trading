<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Binance-F0B90B?style=for-the-badge&logo=binance&logoColor=black" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
</p>

# CryptoTrader

**Automated cryptocurrency trading bot for Binance spot markets.** Event-driven architecture with AI-powered signal generation, multi-indicator technical analysis, market sentiment analysis, and real-time risk management.

Built entirely in async Python. Runs 24/7 on a $4 VPS.

**[See it live](http://165.232.168.225:8080/live)**

---

## Architecture

```
Market Data (WebSocket)
       |
OHLCVAggregator --> DataStore
       |                              MarketSentimentFeed
       |                              (funding rates + whale detection)
FeaturePipeline --> AI Model                    |
       |                                        |
Strategy (6-voter system) <--------------------+
       |
       | SignalEvent
       |
RiskManager --> validation + position sizing
       |
OrderExecutor --> Binance API
       |
FillHandler --> PortfolioTracker --> TrailingStopManager
       |
Web UI / Public Dashboard / Telegram / Database
```

All components communicate through an async **EventBus** (pub/sub). Zero tight coupling.

---

## Signal Generation: 6-Voter System

Every trading signal requires confluence from multiple independent indicators:

| # | Voter | Weight | What it measures |
|---|-------|--------|------------------|
| 1 | **MA Crossover** | 1.0 | Trend direction (fast vs slow moving average) |
| 2 | **RSI** | 1.0 | Overbought/oversold conditions |
| 3 | **MACD** | 1.0 | Momentum and trend strength |
| 4 | **Bollinger Bands** | 1.0 | Volatility and mean reversion |
| 5 | **AI Model** | 1.5 | GradientBoosting with 20+ engineered features |
| 6 | **Market Sentiment** | 1.0 | Funding rates (contrarian) + whale activity |

A signal is only emitted when confidence >= 0.4 (40% confluence). No single indicator can trigger a trade.

---

## Features

| Feature | Details |
|---|---|
| **Strategies** | Swing (6-voter confluence) and Scalping (order book imbalance) |
| **AI Model** | scikit-learn GradientBoosting trained on 365 days of OHLCV data |
| **Market Sentiment** | Funding rates from Binance Futures (contrarian signal) + whale trade detection ($50k+) |
| **Trailing Stop** | Dynamic exit — follows price up, sells on 3% retrace from peak. No fixed take-profit ceiling |
| **Risk Management** | Circuit breaker, position sizing, max drawdown, daily loss limit, mandatory stop-loss |
| **Web Dashboard** | Real-time portfolio, trades, signals. Protected by login with brute-force lockout |
| **Public Dashboard** | Read-only live view at `/live` — no login required. Link it anywhere |
| **Auto-Start** | Bot starts automatically on server boot with `AUTO_START=true` |
| **Paper Trading** | Full simulation mode without risking real funds |
| **Notifications** | Optional Telegram alerts on trades and system events |
| **Database** | SQLite (local) or PostgreSQL (production). Stores all trades, signals, and orders |
| **Deployment** | Docker + docker-compose. Single command to run |

---

## Risk Controls

```yaml
risk_per_trade_pct: 2%        # Size so a stop-loss hit loses ~2% of equity
stop_loss_pct: 2%             # Stop-loss placed ON Binance at entry
trailing_pct: 3%              # Trailing stop from the best price
max_position_pct: 30%         # Margin per position (notional = margin x leverage)
max_total_exposure_pct: 300%  # Total notional / equity
max_concurrent_positions: 3
max_daily_loss_pct: 6%        # Includes unrealized PnL; re-arms next UTC day
max_drawdown_pct: 18%         # From peak; stays tripped until manual reset
mandatory_stop_loss: true
```

Safety nets:

- **Exchange-side stop-loss** on every position. In futures, if Binance rejects the stop,
  the position is closed immediately.
- **Guaranteed closes**: a failed close is retried (15s, 30s, 60s, 120s...) until the
  position is gone, and shows up as a banner in the dashboard.
- **Reconciler** (every 60s): compares the bot's positions with Binance, adopts or drops
  positions that differ, re-places missing stops, syncs equity and feeds the circuit breaker.
- **Health panel**: failed orders, pending closes, circuit breaker state and recent alerts
  on `/live` and the private dashboard. Optional Telegram alerts.

---

## Futures (USDⓈ-M perpetuals)

```yaml
trading:
  market: futures        # spot | futures
  leverage: 3
  margin_mode: isolated
  allow_short: true      # bearish signals open shorts
  paper_equity: 110      # simulated capital in paper mode
```

- Pairs keep the `BTC/USDC` format; the bot trades the `BTC/USDC:USDC` perpetual and skips
  pairs with no USDC perpetual (DOT, ATOM, APT, OP, INJ).
- Leverage, isolated margin and one-way position mode are set on startup.
- Before going live: enable **Futures** on the API key (never withdrawals) and transfer USDC
  from Spot to the USDⓈ-M Futures wallet.
- Check the account with `python scripts/futures_check.py` (read-only) and
  `python scripts/futures_check.py --trade` (opens and closes a minimum position).
- `scripts/balance.py` shows both wallets; `scripts/liquidate.py [--futures] --confirm`
  closes everything (stop the bot first).

---

## Backtest and model training

```bash
python scripts/download_history.py --days 90          # 1m futures candles (public API, no key)
python scripts/backtest.py --from 2026-11-27           # strategy from settings.yaml, live risk rules
python scripts/train_model.py --test-from 2026-11-27   # train before the date, measure after it
```

The backtest uses the same vote function as the live bot (`src/strategy/swing/votes.py`),
plus stop-loss, trailing stop, leverage, position limits, circuit breakers, fees and slippage.
It does not simulate funding payments or the sentiment vote.

Findings (Dec 2026, 15 USDC perpetuals, 90 days of 1m data):

| Config | 90 days | Last 30 days (unseen) |
|---|---|---|
| Old: min_conf 0.2, flip on every opposite signal | loses 18% in ~4 days (-95% without circuit breaker) | -95% |
| Current: min_conf 0.6, exits only by stop/trailing | +4.4%, max DD 12.9%, 31 trades | +5.7%, max DD 6.7%, 16 trades |

The AI model showed no out-of-sample edge (53% hit rate, -0.9 bps per signal vs 14 bps
round-trip cost), so `ai.enabled` is false.

**One-year check (2025-12-28 .. 2026-12-27, `download_history.py --days 365`):** the current
config loses over the full year: -13.4%, with the -18% circuit breaker tripped in Q1. Without
the breaker it ends at -14.2% with a 40.8% max drawdown (143 trades, PF 0.87). By quarter:
-13.4%, -14.5%, +17.3%, +10.3%. The 90-day result was a favorable period. Every min_confidence
level from 0.43 to 0.7, with or without flip, loses over the year (PF 0.46-0.97).
Conclusion: 1m technical votes have no edge here; a different kind of strategy is needed.

---

## Quick Start

### Prerequisites

- Python 3.10+
- Binance account with API keys (spot trading enabled)

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USER/cryptoTrader.git
cd cryptoTrader
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
BINANCE_API_KEY=your_api_key
BINANCE_API_SECRET=your_api_secret

# Web UI login
WEB_USERNAME=your_username
WEB_PASSWORD_HASH=your_sha256_hash

# Auto-start bot on server boot
AUTO_START=true
```

Generate your password hash:

```bash
python -c "import hashlib; print(hashlib.sha256(b'YOUR_PASSWORD').hexdigest())"
```

### 3. Configure trading pairs

Edit `config/settings.yaml` to set your pairs, timeframes, risk limits, and strategy parameters.

### 4. Train the AI model (optional)

```bash
python scripts/train_model.py
```

Downloads 365 days of OHLCV data from Binance and trains the GradientBoosting classifier. Models are saved to `models/`.

### 5. Run

```bash
python scripts/run_web.py
```

Open `http://localhost:8080`, log in, and hit **Start Bot**.

---

## Docker Deployment

```bash
docker-compose up -d --build
```

The bot runs on port `8080` with persistent volumes for data, config, and models.

```yaml
volumes:
  - ./data:/app/data        # SQLite database
  - ./config:/app/config    # Settings (editable)
  - ./models:/app/models    # AI models
  - ./.env:/app/.env        # Credentials
```

### Deploy to a VPS

```bash
# From your local machine
scp -r . root@YOUR_SERVER_IP:/opt/cryptotrader

# On the server
cd /opt/cryptotrader
docker-compose up -d --build

# Check logs
docker-compose logs -f
```

With `AUTO_START=true` in `.env`, the bot starts trading automatically when the container starts. No manual intervention needed — survives reboots.

---

## Project Structure

```
src/
  core/           Engine, EventBus, events, config loader
  strategy/       Swing (6-voter) and Scalping strategies
  ai/             Feature engineering, ML model, signal generation
  execution/      Order executor, paper executor, fill handler
  risk/           Risk manager, circuit breaker, position sizer, trailing stop, portfolio tracker
  data/           WebSocket feed, OHLCV aggregator, data store, market sentiment feed
  storage/        SQLAlchemy models, repository, DB init
  monitoring/     Health check, Telegram notifier
  web/            FastAPI app, auth, templates, static files, WebSocket, public dashboard
config/           YAML settings and strategy configs
scripts/          Entry points (run_web, run_bot, train_model)
models/           Trained ML models (joblib)
tests/            Unit and integration tests
```

---

## Web Authentication

The admin dashboard is protected with session-based authentication:

- Credentials configured via `WEB_USERNAME` and `WEB_PASSWORD_HASH` environment variables
- Password stored as SHA256 hash (never in plain text)
- **1 attempt per IP** — a single failed login locks the IP for 24 hours
- Session cookie with 7-day expiry

The public dashboard at `/live` requires no authentication.

---

## Configuration

All configuration lives in `config/settings.yaml`:

```yaml
exchange:
  name: binance
  mode: paper             # live | paper | sandbox
  rate_limit: true

trading:
  market: futures         # spot | futures
  leverage: 3

pairs:
  - symbol: BTC/USDC
    timeframes: [1m, 5m]
    strategy: swing

risk:
  risk_per_trade_pct: 0.02
  stop_loss_pct: 0.02
  max_position_pct: 0.30
  max_daily_loss_pct: 0.06
  mandatory_stop_loss: true

ai:
  enabled: true
  model_class: src.ai.local_model.LocalModel
  config:
    ai_weight: 1.5
    confidence_threshold: 0.4
```

---

## Tech Stack

- **Runtime**: Python 3.10+ (100% async)
- **Web**: FastAPI + Uvicorn + Jinja2
- **Exchange**: CCXT (Binance spot)
- **ML**: scikit-learn + pandas + numpy
- **Database**: SQLAlchemy 2.0 (SQLite / PostgreSQL)
- **Deployment**: Docker + docker-compose

---

## Testing

```bash
pip install -e ".[dev]"
pytest
```

---

## License

MIT
