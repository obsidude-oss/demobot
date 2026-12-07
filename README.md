# demobot 🤖📈

Production-grade skeleton for **signal scanning, alerting, and paper execution** on crypto pairs.
Zero paid services, zero API keys needed to run the demo — everything works on public exchange
endpoints (Binance public REST, CoinGecko, Frankfurter) with graceful fallbacks.

## What's inside

| Module | Purpose |
|---|---|
| `demobot/market_data.py` | Public klines / tickers / FX (no keys) |
| `demobot/indicators.py` | Pure-python RSI (Wilder), SMA, EMA series, ATR — unit-tested |
| `demobot/notifier.py` | Telegram alerts with dry-run console fallback |
| `demobot/scanner.py` | Live loop: computes RSI per symbol, alerts on oversold/overbought |
| `demobot/paper.py` | PaperBroker: fills, fees, partial closes, flips, realized/unrealized P&L |
| `demobot/backtest.py` | Bar-by-bar backtester: paginated Binance klines, strategy interface, PaperBroker replay, performance report |
| `demobot/webhook.py` | TradingView-style webhook receiver that executes trades (paper mode) |
| `tests/run_all.py` | Indicator + broker accounting tests |

## Quickstart

```bash
pip install -r requirements.txt

# 1) unit tests (no network)
python -m tests.run_all

# 2) one scan of live RSI signals (public API, no keys)
python -m demobot.scanner --once --symbols BTCUSDT,ETHUSDT,SOLUSDT

# 3) continuous scanner — add a Telegram bot token/chat id to get real alerts
export TELEGRAM_BOT_TOKEN=...   # from @BotFather
export TELEGRAM_CHAT_ID=...
python -m demobot.scanner --sleep 900

# 4) webhook executor (paper trading)
export WEBHOOK_SECRET=my-secret
python -m demobot.webhook &
curl -X POST localhost:8199/webhook/my-secret \
     -H 'Content-Type: application/json' \
     -d '{"symbol":"BTCUSDT","side":"buy","qty":0.01}'

# 5) backtest the EMA-cross/RSI-guard strategy on a year of daily candles
python -m demobot.backtest --symbol BTCUSDT --interval 1d --days 365 --capital 10000
# tweak the demo strategy: --fast 12 --slow 26 --rsi-max 75 --fee-pct 0.001 --json
```

## Backtesting

`demobot/backtest.py` replays any strategy callable of the form
`fn(state) -> {"side": "buy"|"sell"|None, "qty": float|None}` bar-by-bar,
where `state` carries `{i, ts, symbol, close, cash, position_qty, equity}`.
History is pulled from Binance public `/api/v3/klines` with automatic
pagination (1000 candles per request, arbitrary depth), an indicator warm-up
window is simulated before the measured period, and every fill executes at
the bar's close through `PaperBroker` (fees included, long-only: sells are
clamped to holdings). The report prints total return, buy & hold return,
max drawdown (peak-to-trough on the equity curve), trade count, closed
round-trips, win rate, and fee drag. Bundled demo strategy: EMA-fast/slow
cross with a Wilder-RSI overbought entry guard.

## Strategy glue

`scan_once()` returns dicts like
`{"symbol": "BTCUSDT", "rsi": 28.1, "close": 64000.0, "signal": "OVERSOLD"}` —
plug your own threshold logic into `run_loop()` or call `scan_once()` from a cron.

## Wiring to a real exchange (roadmap)

- Swap `PaperBroker` for a `CcxtBroker` implementing the same `.order()/equity()` interface
  (binance/bybit/okx testnets supported by ccxt out of the box).
- Add prop-firm guards (daily-loss cap, max drawdown flatten) as middleware before
  the order call — pattern already shown by the cash-guard in `webhook.py`.

## Status

- [x] Indicators unit-tested
- [x] Broker accounting tested (roundtrip, partial close, flip, fees)
- [x] Live market data fetch verified
- [x] Scanner `--once` verified against live candles
- [x] Webhook executor verified end-to-end (HTTP POST → fill → equity)
- [x] Backtester harness on historical klines (paginated fetch, PaperBroker replay, report) — unit tests + real 365d BTCUSDT 1d run verified
- [ ] ccxt live/testnet adapter (next milestone)
