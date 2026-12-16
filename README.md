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

## Race-a-BTC-trading-bot bounty kit (make.fun)

`demobot/bot_race.py` implements a configurable race harness for make.fun's
recurring "Race a BTC trading bot live for 24 hours" bounties (paper cbBTC,
1-minute bars, 1,000 USDC sim capital, graded on net PnL with a 25%
max-drawdown / >=1-trade guardrail). Semantics mirror the kit's
`agent-fun/bars-replay/v1` protocol: decisions on a bar's close, fills at the
NEXT bar's open, 4 bps fee + 2 bps slippage per fill, force-flatten at the
last close, long-only single position. Fully deterministic: no wall clock,
no environment reads, no randomness — the same bars always produce the same
orders (byte-identical action logs, required by the kit's double-run check).

Default strategy: conservative momentum + mean-revert hybrid — momentum arm
rides an EMA(15)>EMA(60) uptrend while price is above the slow EMA-240
regime filter and RSI(14) is not overheated; mean-revert arm buys deeply
stretched dips (z <= -2 vs SMA-90 with RSI <= 30) that are not in freefall.
Exits on trend break, +1% take-profit, -0.8% stop, or staleness; hard
drawdown control flattens at 20% off peak equity and imposes a 40-bar
re-entry cooldown. Sizing leaves a 5% cash buffer for friction.

```bash
# grade any 24h window of REAL 1m bars (default: the last 24 hours)
python3 scripts/race_replay.py --hours 24 --save docs/race_replay_last24h.txt

# kit entrypoint: the sandbox runs `python3 -P -s main.py`
# (main.py delegates to demobot.bot_race.serve, which speaks the protocol)
```

Kit IO recap (from the race kit's `protocol.schema.json`): harness sends
`hello` (seed, symbol scales, capital, caps, fees, warmup) then one `batch`
per minute (bars with o/h/l/c/v + o_depth/c_depth, your fills, account) and
finally `done`; the bot answers every batch with exactly one `reply` echoing
`seq` and carrying at most 16 orders — buys by integer `notional_quote_units`,
sells by integer `qty` (both with `max_slippage_bps`). Submission protocol
(owner does the registering): public repo at one commit, OSI license,
`.makefun/owner.json` claim, transcripts bundle via the kit CLI
(`node cli/makefun.mjs bundle`), local grade with `grade-local`, at most 20
submissions with the last one before the deadline as the final entry.

## Testnet execution

`demobot/ccxt_broker.py` provides `CcxtBroker`, a PaperBroker-compatible
adapter that routes real orders to an exchange **testnet** through
[ccxt](https://docs.ccxt.com/) (installed via `pip install ccxt`;
`requirements.txt` already pins it):

```bash
from demobot.ccxt_broker import CcxtBroker
b = CcxtBroker()                                      # binance spot testnet
fill = b.order("BTCUSDT", "buy", 0.001, price=47000)  # Fill-like dict, or None if guarded
b.positions()                                         # {"BTC/USDT": {free, used, qty, ...}}
b.equity({"BTC": 47000})                              # quote balance + priced holdings
```

Environment variables (keys from env only — never hardcoded, never logged;
copy `.env.example` to `.env`, which is gitignored):

| Variable | Purpose |
|---|---|
| `CCXT_API_KEY` | testnet API key (e.g. from testnet.binance.vision) |
| `CCXT_API_SECRET` | testnet API secret |

Guards mirror `webhook.py`: rejected orders return `None` before touching the
venue for non-buy/sell sides, `qty <= 0`, unparsable pairs, or size whose cost
(incl. fee) exceeds the free quote balance from `fetch_balance()`. Orders go
through ccxt's standard `exchange.set_sandbox_mode(True)` switch, so nothing
ever touches production funds.

Prove the plumbing (public endpoints only, no keys needed):

```bash
python scripts/ccxt_smoke.py   # ping + fetch_time + fetch_ticker BTC/USDT → "SMOKE OK"
```

Without ccxt installed, the module still imports and every pure decision path
(guards, fill shaping, balance math) is unit-tested offline with a
`FakeExchange` stub; the ccxt-specific test prints `PASS-skipped`.

## CopyCat TG (Centaur Builder Challenge entry)

Social-copy paper trading driven by Centaur's Leaders Book
(`https://api.centaur.io/v2/signals/leaders-book`).  Every poll cycle the bot
fetches the ranked leaders' open books, normalizes each open position into a
`TraderPosition`, filters it, sizes it as a fixed slice of paper equity,
executes it on `PaperBroker`, and fires a Telegram alert (console-printed in
dry-run).  Centaur data is the core signal source; the paper broker + TG
alerts close the loop end-to-end.

**What one cycle does:** health probe → leaders-book fetch (~29 leaders /
~290 open positions observed live) → optional id→symbol join from
`/assets` (fills `ANT-PAPER`, `BTC-PAPER`, … ; falls back to
`ASSET<ID>-PAPER`) → filter → sizing → paper fill → alert → state flush.

**Copy rules** (`CopyRules`, CLI-overridable):

| Filter | Default | Notes |
|---|---|---|
| `longs_only` | `True` | short leader positions are skipped |
| `min_win_rate` | `0.55` | win-rate is NOT in the payload; computed per leader as the share of their priced book with positive `openReturnPercent`. Leaders with no priced rows are skipped (`require_win_rate`) |
| `max_position_pct` | `2.0` | % of current paper equity per copy, floored to 6dp |
| `min_notional_usd` | `5.0` | dust guard |
| `dedup` | 168 h TTL | key `(traderId, assetId, direction)`, persisted in `state/copy_state.json`, survives restarts |
| `max_copies_per_cycle` | `3` | spreads risk across polls |
| `confluence` | `>=2` holders | membership of a same-direction leaders-book `confluence[]` group relaxes the gate to `0.45` and tags alerts `[CONFLUENCE xN]` |
| `max_open_copies_per_trader` | `5` | per-leader allocation cap (`TraderCopiesLedger`, `state/copycat_trader_copies.json`) |
| `max_heat_pct` | `35.0` | gross open notional ceiling (% equity); crossing it FIFO-evicts the OLDEST paper copies first (`[COPYCAT-HEAT]` alert) |

**Exit copying:** every cycle with open copies consumes `/feed`
`type=close` events (50 rows scanned); a matching paper copy closes at the
leader's close price, P&L lands in `broker.realized_pnl`, alert
`[COPYCAT-CLOSE]`. Event ids are deduped in `state/copy_state.json`
so each feed event acts exactly once.

**Performance** (benchmarked with `scripts/copycat_perf.py`, see
`docs/copycat_perf_results.md`): median poll cycle **3378 ms → 324 ms**
(-90%) via a pooled `requests.Session`, 300 s health memoization,
ETag/sha256 leaders-book delta skipping, a 24 h disk symbol cache, and a
360 s `/feed` memo sized to outrun the 300 s poll cadence.

**Resilience:** 5 consecutive failed cycles trip a circuit breaker (10 min
silent pause, one alert, half-open probe); all JSON state is saved
atomically with a one-generation `.bak` and transparently restored on
parse errors (corrupted files are quarantined, never fatal).

**Env vars**

| Var | Required | Meaning |
|---|---|---|
| `CENTAUR_API_KEY` | yes* | Centaur API key; *falls back to parsing `../secrets/centaur.env` (kept OUTSIDE the repo, never committed/logged) |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | no | without them the Notifier dry-runs to stdout |

**Run**

```bash
python run_copycat.py --once                 # single poll (cron-able) — verified live
python run_copycat.py --interval 300         # poll loop, every 5 min
python run_copycat.py --once --verbose --min-win-rate 0.6 --max-position-pct 1.5
```

State lands in `state/copycat_broker.json` (broker: cash, positions, fills)
and `state/copy_state.json` (dedup registry); both are gitignored.

Example live cycle (2026-12-07, dry-run alerts):

```
[poll] Centaur healthy via /feed | leaders=29 | open positions=292 | symbols known=292/292
[alert:dry] [COPYCAT] trader=578 asset=ANT-PAPER BUY qty=1.61963 @ 123.485 (leader entry ref 121.005) paper equity after=9999.40  # fill fee 0.2000
[poll] filterable longs=274 shorts=18 | copies fired=3 | paper equity=9999.40 ...
```

**Honest status**

- [x] Rule-engine filters + sizing math unit-tested (118 tests green, keyless)
- [x] Live `--once` cycle verified repeatedly: healthy poll, paper copies fired, state reload + cross-restart dedup verified
- [x] Payload shapes probed live and baked into fixtures (win-rate computed, not provided by API)
- [x] Exit copying: `/feed` close events close matching paper copies ([COPYCAT-CLOSE], realized P&L, event-id dedup) — fired live 2026-12-07 (BTC-PAPER)
- [x] Confluence bonus, per-leader copy cap, portfolio heat governor with FIFO eviction ([CONFLUENCE x7] observed live)
- [ ] Telegram live-send untested (no bot token configured during dev; transport is the battle-tested `Notifier`)

## Carry-Harvester (P2 — funding-carry, PAPER ONLY)

Delta-neutral carry simulation: **spot long + perp short** on a Binance USD-M
perpetual; revenue is the 8h funding paid by longs to shorts. Keyless
(Binance public futures endpoints only). Nothing here places an order.

- `demobot/carry_scanner.py` — ranks the perp universe by annualized funding
  (`scan_top()`; universe derived from `exchangeInfo`, prices/funding from
  `premiumIndex`). Filters leveraged tokens (UP/DOWN/BULL/BEAR) and exotic
  wraps (dated delivery contracts like `ETHUSDT_270326`). Geo-blocks (451/403)
  raise an informative `CarryScanError`.
- `demobot/carry_bot.py` — `CarryBot` paper state machine
  FLAT → OPEN → ROTATING. Entry cost = 4 legs × 2 bps + 2 bps slippage
  (10 bps); the same bill again at exit (~0.20% round trip per $100).
  Accrual: $100 at 0.02%/8h collects exactly $0.02 per interval. Exits on
  2 consecutive negative *projected* intervals (`FUNDING-FLIP`) or a >15 bps
  collapse of the perp premium vs entry (`BASIS-WORSE`). Rotation to a hotter
  pair is gated: the yield uplift must beat the FULL exit+entry cost bill.
  State persists to `state/carry_<PAIR>.json` (atomic write).
- `demobot/fleet_member.py` — `FleetMemberMixin`
  (`name()` / `equity_snapshot()` / `kill_switch_check()`): the standard
  probe interface the future FleetCommander will consume. Deliberately NOT
  wired into CarryBot yet.
- `scripts/carry_scan.py` — live sweep + ranked table; archives JSON to
  `vault/research/carry_scan_<date>.json`:

  ```bash
  python scripts/carry_scan.py            # keyless, ~1s, honest top-10
  ```

**Reality check (read before dreaming of 180%/yr):** the scanner's top
prints are instantaneous — funding-mean-reverts. Historical evidence
(vault/research RESEARCH_LOG R1: 7-year multi-pair sim +13.8%/yr, 3-year
walk-forward Sharpe 3.37) supports a realistic **5–12%/yr net** expectation
in the post-ETF funding-compression regime. Documented risks: funding can
stay negative for whole quarters (Feb–Apr 2026), basis moves against you at
unwind, ADL cascades can break hedged legs mid-flight (2026-10-10: $19B
liquidated), and capacity is small — top-yield pairs are usually illiquid.
Round-trip cost (~0.20%) eats weeks of carry at 5% APR: churn is the enemy.

## Fleet Architecture (P1/P4 — see `../vault/ARCHITECTURE.md`)

Swarm of micro-capital paper bots governed by a fleet commander (doc: ARCHITECTURE
FLORTE v1.0 in the vault). Constitution: $100 capital-per-bot envelope, fee floor
(round-trip < 40% of TP distance), kill-switch per family, uniform telemetry.

- `demobot/regime.py` — `RegimeDetector`: ADX(14) classifier (SIDEWAYS /
  TRENDING_UP / TRENDING_DOWN); leaving SIDEWAYS needs 3 consecutive same-direction
  readings (hysteresis) so whipsaws never strand MR positions.
- `demobot/mr_farm.py` — `MrFarmBot` (P1 MR-FARM v0): BB(20,2) `z <= -2` dip entries
  ONLY behind the SIDEWAYS gate; TP at midband cross; stop = 1.5x entry-time
  bandwidth; fee-floor gate (4bps fees + 2bps slippage modeled); regime-flip
  flatten tagged `[MRFLIP-CLOSE]`.
- `demobot/fleet.py` — `FleetCommander`: aggregates member broker equities,
  fleet drawdown, `FLEET_DD_KILL` (fleet equity strictly below 97% of start ->
  MR family disabled + alert payload), pause/resume, `snapshot()` for telemetry.
- `demobot/telemetry.py` — P4 skeleton: `write_snapshot()` appends atomic JSON
  payloads to weekly buckets `snap_YYYY-Www.json` (ISO week from payload ts).
- `scripts/mr_farm_scan.py` — live 20-symbol watchlist sweep: prints regime/z/
  verdict per asset and archives `vault/trades/mr_scan_latest.csv`.

Kill-switch mapping to governance: regime-flip -> `[MRFLIP-CLOSE]` (MR family),
aggregate drawdown -> `FLEET_DD_KILL` (commander), fee floor -> `fee_gate_ok()`
(admission criterion). Phases P2 (CARRY), P3 (GRID), P5 (testnet pilot) follow.

## Quant analysis layer (market structure, delta, volume, sequence)

`demobot/quant.py` is the quantitative signal layer feeding the live bots
(config: `quant.toml` at the repo root — weights + thresholds, missing
file/keys fall back to compiled defaults).

- **Structure**: `swing_detection()` fractal pivots (k bars each side),
  `label_swings()` HH/HL/LH/LL over the last 6 swings, `structure_trend()`
  = UPTREND (HH after HL) / DOWNTREND (LL after LH) / RANGE.
- **Delta**: `candle_delta_proxy()` is a PROXY ONLY (volume distributed by
  where the bar closed — `v*(c-o)/(h-l)`).  The TRUE aggressor-side delta
  is `fetch_agg_delta()` from Binance `/api/v3/aggTrades` (keyless):
  `m=True` means the buyer is the taker (+qty), `m=False` seller-taker
  (−qty), summed over the last N minutes in base units and USD.
  `delta_confirmed(break, sign)` requires taker flow to agree with the
  structure break.
- **Volume**: `rel_volume()` = last bar vs mean of the previous 20 (the
  bar excludes itself from its baseline); `obv()`/`obv_slope_sign()`
  accumulation vs distribution; `volume_confirmed_move()` — a move is
  meaningful only at relvol >= 1.5.
- **Sequence**: `run_length()` consecutive same-sign closes;
  `exhaustion()` = run >= 5 AND a volume spike (blowoff chase).
- **Score**: `quant_score()` combines structure alignment (30) + delta
  confirmed (25) + relvol >= 1.5 (20) + vol-normalized position-in-range
  (15) + sequence health (10) into 0-100 with a full breakdown dict for
  logging.

**Integration hooks (additive — bot signatures and state untouched):**
`scripts/grid_mr_runner.py` wraps its existing `GridBot.cycle()` call:
GRID long fills inside a corridor require `quant_score >= grid_min_score`
(55, fail-closed on score / fail-open on data errors), and MR entries at
z <= -2 require a POSITIVE reversal-candle delta (buyers absorbing the
dip).  `scripts/quant_scan.py` prints/saves a 10-symbol live table to
`vault/trades/quant_scan_latest.csv`.

**Honest limitations**: the candle delta is an approximation (the real
tape is in `fetch_agg_delta`, which is still only the visible public
trade feed); there is NO order-book depth input anywhere in this layer —
spoofing, icebergs and wall games are invisible to it.  Structure,
volume and delta are descriptive of the past, not predictive.

## Hawkes endogeneity layer (self-exciting point-process regime)

`demobot/hawkes.py` fits a univariate exponential-kernel Hawkes process
(λ(t) = mu + Σ α·e^(−β(t−tᵢ)), Ogata 1988 recursive log-likelihood, O(n))
to the trade-event tape and reads the BRANCHING RATIO n = α/β — the share
of trades that are offspring of earlier trades — as a regime dimension:

| n = α/β | regime | meaning |
|---|---|---|
| < 0.30 | EXOGENOUS | mostly Poisson — mean-reversion friendly |
| 0.30–0.60 | MIXED | both flows present |
| 0.60–0.85 | CASCADE | trade cascades dominate — MR must sleep |
| > 0.85 | CRITICAL | near self-sustaining — step aside entirely |

- **MLE**: `fit_mle()` — hand-rolled Nelder-Mead (no scipy) on the
  stationarity-boxed transform mu = e^u, α = β·sigmoid(v)·0.999, β = e^w;
  moment-matching init; graceful `(None, reason)` for short (<100 events)
  or degenerate series.
- **Simulator**: `simulate_hawkes()` — Ogata thinning, seeded/deterministic;
  feeds the tests now and Monte-Carlo sizing later.
- **Feed**: `fetch_trade_events()` — paginated aggTrades timestamps
  (id-paged, ~2000-event cap).  `scripts/hawkes_scan.py` prints/saves the
  8-symbol table (ZRO STRK ALGO TRUMP ZEC NEAR ATOM ETH) to
  `vault/trades/hawkes_scan_latest.csv`.
- **Fleet hook**: `demobot/fleet_hook_hawkes.py` `endogeneity_verdict()`
  reads that CSV; `grid_mr_runner` skips MR entries for the cycle and logs
  `[HAWKES-OVERRIDE]` when any scanned symbol is CASCADE/CRITICAL
  (fail-open: missing CSV -> MR stays active).

**Honest limitations**: (1) the ~2000-event aggTrades cap means liquid
symbols are fitted on "the last few minutes of tape", not the full 120m
window — mu and the branching ratio are biased when the true trade count
exceeds the cap (fits below 100 events are refused); (2) exponential
kernel ONLY — no power-law/double-exponential kernels, so long-memory
excitation is under-fit; (3) `multivariate_branching()` is an APPROXIMATE
cross-excitation matrix from decay-weighted binned lagged count
residuals (same-bucket co-movement dominates; direction comes from the
lag>=1 terms) — NOT multivariate MLE, read as a directional proxy;
(4) the MLE is unprofiled and not robust to stale windows — a burst that
ended an hour ago still sits in the likelihood; re-fit often, never trade
a single stale fit.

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
- [x] ccxt testnet adapter (`CcxtBroker`, env-only keys, FakeExchange-stubbed tests, `scripts/ccxt_smoke.py` keyless Binance probe verified)
- [x] Carry-Harvester paper engine (scanner + state machine + real carry_scan archive) — 18 dedicated tests
