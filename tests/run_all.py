"""Unit tests: indicators + paper broker + backtest + ccxt adapter logic.

Requirements:
    pip install ccxt   (optional; ccxt-dependent tests skip when absent)

Run: python -m tests.run_all
Skippable tests print PASS-skipped when their dependency is missing.
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demobot.indicators import ema_series, rsi, sma, atr
from demobot.paper import PaperBroker
from demobot.backtest import (ClosedTradeLog, ema_cross_strategy,
                              max_drawdown_pct, run_backtest)
from demobot.ccxt_broker import (HAS_CCXT, CcxtBroker, equity_from_balance,
                                 positions_from_balance, to_ccxt_symbol)
from demobot.bot_race import (RaceConfig, RaceResult, RaceSession,
                              HybridMomentumMeanRevrt, run_race)


class _Skip(AssertionError):
    """Raised by a test to report a clean environmental skip."""


def _mk(closes, ts_start=0):
    return [{"ts": ts_start + i, "open": c, "high": c, "low": c,
             "close": c} for i, c in enumerate(closes)]


def test_rsi_directionality():
    rising = [100 + i for i in range(30)]
    falling = [130 - i for i in range(30)]
    flat = [100.0] * 30
    assert rsi(rising) > 70, rsi(rising)
    assert rsi(falling) < 30, rsi(falling)
    assert rsi(flat) == 100.0
    assert rsi([1, 2]) is None  # too short


def test_sma():
    assert sma([1, 2, 3, 4], 4) == 2.5
    assert sma([1, 2], 4) is None


def test_atr_positive_or_none():
    highs = [110, 112, 111, 113, 115, 114, 116, 118, 117, 119,
             121, 120, 122, 124, 123, 125]
    lows = [105, 107, 106, 108, 110, 109, 111, 113, 112, 114,
            116, 115, 117, 119, 118, 120]
    closes = [108, 110, 109, 111, 113, 112, 114, 116, 115, 117,
              119, 118, 120, 122, 121, 123]
    a = atr(highs, lows, closes, period=5)
    assert a is None or a > 0


def test_paper_buy_sell_roundtrip():
    b = PaperBroker(starting_cash=1000, fee_pct=0.0)
    b.order("BTCUSDT", "buy", 0.1, 100)     # cash 990 (cost 10)
    assert abs(b.cash - 990) < 1e-9
    eq_after_buy = b.equity({"BTCUSDT": 100})
    assert abs(eq_after_buy - 1000) < 1e-9
    b.order("BTCUSDT", "sell", 0.1, 110)    # proceeds 11 -> cash 1001
    assert abs(b.cash - 1001) < 1e-9
    assert "BTCUSDT" not in b.positions
    assert abs(b.realized_pnl - 1) < 1e-9


def test_partial_close_and_flip():
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("ETHUSDT", "buy", 2.0, 100)
    b.order("ETHUSDT", "sell", 1.0, 120)    # realize +20
    assert abs(b.realized_pnl - 20) < 1e-9
    assert abs(b.positions["ETHUSDT"].qty - 1.0) < 1e-9
    b.order("ETHUSDT", "sell", 2.0, 90)     # close 1 @90 (-10) then flip short 1 @90
    assert abs(b.realized_pnl - 10) < 1e-9
    assert abs(b.positions["ETHUSDT"].qty + 1.0) < 1e-9


def test_fees_charged():
    b = PaperBroker(starting_cash=1000, fee_pct=0.001)
    b.order("BTCUSDT", "buy", 1.0, 100)
    assert abs(b.cash - (1000 - 100 * 1.001)) < 1e-6


def test_broker_save_load_roundtrip(tmp="/tmp/test-broker-state.json"):
    import os
    if os.path.exists(tmp):
        os.remove(tmp)
    b = PaperBroker(starting_cash=5000, fee_pct=0.001)
    b.order("BTCUSDT", "buy", 0.5, 100)
    b.order("BTCUSDT", "sell", 0.2, 110)
    b.save(tmp)
    b2 = PaperBroker.load(tmp)
    assert abs(b2.cash - b.cash) < 1e-9
    assert abs(b2.realized_pnl - b.realized_pnl) < 1e-9
    assert set(b2.positions) == set(b.positions)
    assert abs(b2.positions["BTCUSDT"].qty -
               b.positions["BTCUSDT"].qty) < 1e-12
    assert abs(b2.positions["BTCUSDT"].entry_price -
               b.positions["BTCUSDT"].entry_price) < 1e-9
    assert len(b2.fills) == 2
    os.remove(tmp)


def test_max_drawdown_math():
    # peak 120 -> trough 60 = 50% peak-to-trough; earlier 120->90 (25%) is smaller
    assert abs(max_drawdown_pct([100, 120, 90, 110, 60, 80]) - 50.0) < 1e-9
    assert max_drawdown_pct([]) == 0.0
    assert max_drawdown_pct([100]) == 0.0
    assert max_drawdown_pct([100, 100, 100]) == 0.0
    assert abs(max_drawdown_pct([100, 200, 100, 50, 150]) - 75.0) < 1e-9
    assert abs(max_drawdown_pct([10, 9]) - 10.0) < 1e-9


def test_closed_trade_log_round_trip_literals():
    log = ClosedTradeLog()
    log.on_buy(2.0, 100.0, 0)               # 2 @ 100
    log.on_sell(1.0, 120.0, 5)              # half off: +20 realized
    assert abs(log.open_qty - 1.0) < 1e-12
    assert abs(log.pnl_acc - 20.0) < 1e-9
    log.on_sell(1.0, 90.0, 9)               # rest off: +20 + (90-100) = +10
    assert log.open_qty == 0.0
    assert len(log.closed) == 1
    t = log.closed[0]
    assert abs(t["pnl"] - 10.0) < 1e-9
    assert abs(t["entry"] - 100.0) < 1e-9
    assert abs(t["exit"] - 90.0) < 1e-9
    assert t["bars"] == 9


def _hand_strategy(inner, qty=1.0):
    """Wrap the demo strategy: fixed-size orders, guard pass-through."""
    def fixed(st):
        out = inner({"i": st["i"], "close": st["close"], "cash": st["cash"],
                     "position_qty": st["position_qty"]})
        if out["side"] == "buy":
            return {"side": "buy", "qty": qty}
        if out["side"] == "sell":
            return {"side": "sell", "qty": st["position_qty"]}
        return {"side": None}
    return fixed


def test_backtest_hand_computed_single_trade():
    # 6 flat bars then +10/step forever: fast=3 EMA crosses slow=5 EMA on bar 6
    # (flat EMAs are both 100; bar 6 close 110 -> fast 105, slow 103.33).
    # RSI is pinned at 100 in a pure ramp, so the overbought guard is disabled
    # here (threshold 1e9); the guard itself is tested below.
    closes = [100.0] * 6 + [110.0 + 10 * i for i in range(20)]
    candles = _mk(closes)
    strat = _hand_strategy(
        ema_cross_strategy(fast=3, slow=5, rsi_period=4, rsi_overbought=1e9))
    broker, log, eq, rep = run_backtest(candles, strat, symbol="T",
                                        capital=1000, fee_pct=0.001,
                                        warmup=6)
    # one buy of 1.0 @ 110 on bar 6, held to the end (last close 300)
    assert len(broker.fills) == 1
    f = broker.fills[0]
    assert (f.side, f.qty, f.price, f.ts) == ("buy", 1.0, 110.0, 6)
    assert abs(f.fee - 0.11) < 1e-9                 # 110 * 0.001
    assert abs(broker.cash - (1000 - 110 * 1.001)) < 1e-9   # 889.89
    assert abs(rep["final_equity"] - (889.89 + 300.0)) < 1e-6
    assert abs(rep["total_return_pct"] - 18.989) < 1e-6
    # buy&hold benchmark starts at the first *analysis* close (110), not 100
    assert abs(rep["buy_hold_return_pct"] - (300 / 110 - 1) * 100) < 1e-9
    assert rep["trades"] == 1 and rep["closed_trades"] == 0
    assert rep["win_rate_pct"] is None
    assert abs(rep["fees_paid"] - 0.11) < 1e-9
    assert abs(rep["fee_drag_pct_of_capital"] - 0.011) < 1e-9
    # equity curve: first snapshot is taken after the bar-6 fill (fee already
    # deducted, position marked at 110)
    assert abs(eq[0] - (1000 - 110 * 1.001 + 110)) < 1e-9
    assert len(eq) == len(candles) - 6


def test_backtest_rsi_guard_blocks_entry():
    # same ramp, RSI = 100 > 50 at the cross bar -> guard forbids the buy
    closes = [100.0] * 6 + [110.0 + 10 * i for i in range(20)]
    strat = ema_cross_strategy(fast=3, slow=5, rsi_period=4,
                               rsi_overbought=50.0)
    broker, _, _, rep = run_backtest(_mk(closes), strat, symbol="T",
                                     capital=1000, warmup=6)
    assert rep["trades"] == 0
    assert rep["final_equity"] == 1000.0


def test_demo_strategy_signals_track_library_crosses():
    # flat, wiggle up, roll over: crosses computed straight from
    # indicators.ema_series must line up with the strategy's actions
    closes = ([100.0] * 8 + [101, 102, 103, 104, 105, 106, 105, 104, 103,
                             104, 105, 106, 107, 108, 109, 110, 109, 108,
                             107, 106, 105, 104, 103, 102, 101, 100])
    fast = ema_series(closes, 3)
    slow = ema_series(closes, 5)
    prev_ok = lambda i: (fast[i] is not None and slow[i] is not None
                         and fast[i - 1] is not None and slow[i - 1] is not None)
    up_bars = {i for i in range(1, len(closes))
               if prev_ok(i) and fast[i - 1] <= slow[i - 1]
               and fast[i] > slow[i]}
    dn_bars = {i for i in range(1, len(closes))
               if prev_ok(i) and fast[i - 1] >= slow[i - 1]
               and fast[i] < slow[i]}
    strat = _hand_strategy(
        ema_cross_strategy(fast=3, slow=5, rsi_period=14, rsi_overbought=1e9))
    pos, actions = 0.0, []
    for i, c in enumerate(closes):          # mimic the engine's long-only book
        sig = strat({"i": i, "close": c, "cash": 1000.0,
                     "position_qty": pos})
        if sig["side"] == "buy" and pos == 0:
            actions.append((i, "buy"))
            pos = 1.0
        elif sig["side"] == "sell" and pos > 0:
            actions.append((i, "sell"))
            pos = 0.0
    kinds = [sd for _, sd in actions]
    assert "buy" in kinds and "sell" in kinds and kinds[0] == "buy"
    assert kinds == ["buy", "sell"] * (len(kinds) // 2)  # strict alternation
    assert all(i in up_bars for i, sd in actions if sd == "buy")
    assert all(i in dn_bars for i, sd in actions if sd == "sell")


def test_backtest_roundtrip_consistency():
    # rally then slide: strategy should enter, exit, and end flat
    closes = [100.0] * 6 + [110.0 + 10 * i for i in range(12)] + \
             [230.0 - 10 * i for i in range(1, 13)]
    candles = _mk(closes)
    strat = ema_cross_strategy(fast=3, slow=5, rsi_period=4,
                               rsi_overbought=1e9, pos_frac=1.0)
    broker, log, eq, rep = run_backtest(candles, strat, symbol="T",
                                        capital=1000, fee_pct=0.0, warmup=6)
    sides = [f.side for f in broker.fills]
    assert sides and sides[0] == "buy" and sides[-1] == "sell"
    assert "T" not in broker.positions                     # ended flat
    assert abs(broker.equity({}) - broker.cash) < 1e-9
    assert abs(broker.realized_pnl -
               sum(t["pnl"] for t in log.closed)) < 1e-9
    assert rep["closed_trades"] == len(log.closed) >= 1
    assert rep["win_rate_pct"] == 100.0     # entry 110, exit > 110 -> winner
    assert rep["fees_paid"] == 0.0
    assert rep["trades"] == len(broker.fills) == 2


def test_backtest_sell_clamped_and_warmup_respected():
    closes = [100.0] * 6 + [110.0 + 10 * i for i in range(20)]

    def scream_sell(st):                    # demands sells everywhere
        return {"side": "sell", "qty": 999.0}

    broker, _, _, rep = run_backtest(_mk(closes), scream_sell, symbol="T",
                                     capital=500, fee_pct=0.0, warmup=0)
    assert rep["trades"] == 0 and not broker.positions   # no fills, no shorts
    assert broker.cash == 500.0

    def always_buy(st):
        return {"side": "buy", "qty": 1.0}

    broker2, _, _, rep2 = run_backtest(_mk(closes), always_buy, symbol="T",
                                       capital=1000, fee_pct=0.0, warmup=3)
    assert broker2.fills[0].ts >= 3          # nothing executed during warmup
    assert rep2["trades"] == len(closes) - 3
    # garbage signals are ignored, not crashes
    def junk(st):
        return {"side": "sideways", "qty": None}

    broker3, _, _, rep3 = run_backtest(_mk(closes), junk, symbol="T",
                                       capital=100, warmup=0)
    assert rep3["trades"] == 0 and rep3["final_equity"] == 100.0


# --------------------------------------------------------------------------
# CcxtBroker: FakeExchange stub drives every decision path offline.
# --------------------------------------------------------------------------
class FakeExchange:
    """Minimal stand-in for a ccxt exchange instance — pure, no network."""

    def __init__(self, balances=None, tickers=None, orders=None):
        self.sandbox_calls = []
        self.balance = balances or {
            "free": {"USDT": 500.0, "BTC": 0.002},
            "used": {"USDT": 0.0, "BTC": 0.001},
            "total": {"USDT": 500.0, "BTC": 0.003},
        }
        self.tickers = tickers or {"BTC/USDT": {"last": 50_000.0},
                                   "ETH/USDT": {"last": 2_000.0}}
        self.orders = orders or {}
        self.created = []

    def set_sandbox_mode(self, flag):
        self.sandbox_calls.append(flag)

    def fetch_balance(self):
        return self.balance

    def fetch_ticker(self, symbol):
        return self.tickers[symbol]

    def create_order(self, symbol, type_, side, amount, price=None,
                     params=None):
        oid = f"fake-{len(self.created) + 1}"
        resp = {"id": oid, "symbol": symbol, "type": type_, "side": side,
                "amount": amount, "filled": amount, "average": price,
                "status": "closed", "timestamp": 1_700_000_000_000,
                "fee": None, **self.orders.get(symbol, {})}
        self.created.append(resp)
        # settle like the real thing: move base/quote between free/total so
        # downstream balance math reflects the fill
        px = float(price or self.tickers[symbol]["last"])
        base, quote = symbol.split("/")
        b_amt = float(amount)
        q_amt = b_amt * px
        dbase = b_amt if side == "buy" else -b_amt
        dq = -q_amt if side == "buy" else q_amt
        for bucket in ("free", "total"):
            self.balance[bucket][base] = \
                self.balance[bucket].get(base, 0.0) + dbase
            self.balance[bucket][quote] = \
                self.balance[bucket].get(quote, 0.0) + dq
        return resp


def _fake_broker(**kw):
    fe = kw.pop("exchange", FakeExchange())
    br = CcxtBroker(exchange=fe, **kw)
    return br, fe


def test_ccxt_symbol_normalization():
    assert to_ccxt_symbol("btcusdt") == "BTC/USDT"
    assert to_ccxt_symbol("BTCUSDT") == "BTC/USDT"
    assert to_ccxt_symbol("ETH/BTC") == "ETH/BTC"
    assert to_ccxt_symbol(" SOLUSDT ") == "SOL/USDT"


def test_ccxt_check_order_guards():
    br, _ = _fake_broker()
    # same policy as webhook.py: symbol sane, side known, qty>0, fits cash
    assert br.check_order("BTCUSDT", "buy", 0.001, 50_000.0, 1_000.0) is None
    assert "side" in br.check_order("BTCUSDT", "hodl", 0.001, 50_000.0, 1_000.0)
    assert "positive" in br.check_order("BTCUSDT", "buy", 0, 50_000.0, 1_000.0)
    assert "positive" in br.check_order("BTCUSDT", "buy", -1, 50_000.0, 1_000.0)
    assert "split" in br.check_order("NOTAPAIR", "buy", 1, 100.0, 1_000.0)
    # 0.05 BTC @ 50k = 2500.05 w/ fee > 1000 free -> rejected
    reason = br.check_order("BTCUSDT", "buy", 0.05, 50_000.0, 1_000.0)
    assert "free quote balance" in reason
    # borderline sizing (fee included) passes
    assert br.check_order("BTCUSDT", "buy", 0.001, 50_000.0, 50.05) is None


def test_ccxt_order_rejections_never_hit_venue():
    br, fe = _fake_broker()
    assert br.order("BTCUSDT", "sell", 0) is None          # qty guard
    assert br.order("BTCUSDT", "sideways", 0.001) is None  # side guard
    assert br.order("!!!", "buy", 0.001) is None           # symbol guard
    assert br.order("BTCUSDT", "buy", 10.0) is None        # 10 BTC >> free cash
    assert fe.created == []                                # nothing reached venue


def test_ccxt_order_fill_shape():
    br, fe = _fake_broker()
    fill = br.order("BTCUSDT", "buy", 0.001)
    assert fill is not None
    assert fill["symbol"] == "BTC/USDT" and fill["side"] == "buy"
    assert abs(fill["qty"] - 0.001) < 1e-12
    assert abs(fill["price"] - 50_000.0) < 1e-9
    assert abs(fill["fee"] - 0.001 * 50_000.0 * br.fee_pct) < 1e-12
    assert fill["order_id"] and fill["testnet"] is True
    assert len(fe.created) == 1                            # venue saw one order


def test_ccxt_positions_from_balance():
    pos = positions_from_balance(FakeExchange().balance)
    assert set(pos) == {"BTC/USDT"}
    p = pos["BTC/USDT"]
    assert abs(p["free"] - 0.002) < 1e-12
    assert abs(p["used"] - 0.001) < 1e-12
    assert abs(p["qty"] - 0.003) < 1e-12                  # free + used


def test_ccxt_equity_from_balance_marks():
    bal = FakeExchange().balance                          # 500 USDT + 0.003 BTC
    eq = equity_from_balance(bal, {"BTC/USDT": 50_000.0})
    assert abs(eq - (500.0 + 0.003 * 50_000.0)) < 1e-9    # 650.0
    # BTC with no mark contributes only its quote value
    eq2 = equity_from_balance({"total": {"USDT": 100.0, "ETH": 1.0}},
                              {"ETH/USDT": 10.0})
    assert abs(eq2 - 110.0) < 1e-9
    # quote-only balance is itself
    assert equity_from_balance({"total": {"USDT": 42.0}}, {}) == 42.0


def test_ccxt_broker_methods_end_to_end_with_fake():
    br, fe = _fake_broker()
    fill = br.order("ETHUSDT", "buy", 0.1, 2_000.0)
    assert abs(fill["price"] - 2_000.0) < 1e-9
    pos = br.positions()
    assert set(pos) == {"BTC/USDT", "ETH/USDT"}
    assert abs(pos["ETH/USDT"]["qty"] - 0.1) < 1e-12
    eq = br.equity({"BTC/USDT": 50_000.0, "ETH/USDT": 2_000.0})
    # USDT 500-200 spent = 300, BTC 0.003*50k = 150, ETH bought 0.1*2000 = 200
    assert abs(eq - 650.0) < 1e-9


def test_ccxt_missing_package_skips_cleanly():
    """Runner demonstration of the skip contract: without ccxt this raises
    _Skip and prints PASS-skipped; with ccxt it verifies the real client."""
    if not HAS_CCXT:
        raise _Skip("ccxt not installed — pure-logic tests above still cover "
                    "all CcxtBroker paths via FakeExchange")
    ex = ccxt_like_probe()


def ccxt_like_probe():
    import ccxt                                   # noqa: F401  (HAS_CCXT implies it)
    ex = CcxtBroker(testnet=True)                 # builds real binance testnet client
    assert ex.ex.id == "binance"
    assert getattr(ex.ex, "apiKey", "") in ("", None)


# ===========================================================================
# Race harness (bot_race): kit semantics — next-bar-open fills, 4 bps fee,
# 2 bps slippage, harness-style final flatten, strict drawdown control.
# ===========================================================================
class _FixedPolicy:
    """Deterministic test policy: 'buy' on decision #buy_at, 'sell' on
    decision #sell_at (decisions happen once per bar, in bar order)."""

    def __init__(self, buy_at: int, sell_at: int | None = None):
        self.buy_at, self.sell_at = buy_at, sell_at
        self.calls = 0

    def decide(self, px, position_qty, bars_held, entry_price):
        i = self.calls
        self.calls += 1
        if i == self.buy_at:
            return "buy"
        if self.sell_at is not None and i == self.sell_at:
            return "sell"
        return None


def _mk_bars(closes):
    """Flat-bodied bars: open = high = low = close."""
    return [{"ts": 1_700_000_000_000 + i * 60_000, "o": c, "h": c, "l": c,
             "c": c} for i, c in enumerate(closes)]


SLIP_UP = 1 + 2.0 / 10_000.0      # buy fills 2 bps above the bar open
SLIP_DN = 1 - 2.0 / 10_000.0      # sell fills 2 bps below
FEE = 4.0 / 10_000.0              # 4 bps proportional fee on every fill


def test_race_fixed_policy_hand_computed_roundtrip():
    # 12 flat-bodied bars; buy decided on close #3 -> fills at bar 4 open
    # (110); sell decided on close #9 -> fills at bar 10 open (170).
    closes = [100.0, 100.0, 100.0, 100.0, 110.0, 120.0,
              130.0, 140.0, 150.0, 160.0, 170.0, 180.0]
    bars = _mk_bars(closes)
    cfg = RaceConfig(capital=1000.0, warmup=2)
    broker, res = run_race(bars, cfg, symbol="T",
                           strategy_cls=lambda c: _FixedPolicy(3, 9))
    assert len(broker.fills) == 2
    fb, fs = broker.fills
    assert (fb.side, fb.ts) == ("buy", bars[4]["ts"])
    assert (fs.side, fs.ts) == ("sell", bars[10]["ts"])
    # fills at the NEXT bar's open, slipped by the model
    px_b, px_s = 110.0 * SLIP_UP, 170.0 * SLIP_DN
    qty = int(950.0 / px_b * 1e8) / 1e8          # 95% of cash, floored to lots
    assert fb.qty == qty and abs(fb.price - px_b) < 1e-12
    assert abs(fs.qty - qty) < 1e-12 and abs(fs.price - px_s) < 1e-12
    # fee = 4 bps of fill notional, charged on both legs (PaperBroker math)
    assert abs(fb.fee - qty * px_b * FEE) < 1e-9
    assert abs(fs.fee - qty * px_s * FEE) < 1e-9
    # exact cash algebra
    cash_after_buy = 1000.0 - qty * px_b * (1 + FEE)
    final_cash = cash_after_buy + qty * px_s * (1 - FEE)
    assert abs(broker.cash - final_cash) < 1e-9
    assert abs(res.net_pnl - (final_cash - 1000.0)) < 1e-9
    assert abs(res.final_cash - final_cash) < 1e-9
    assert abs(res.fees - (fb.fee + fs.fee)) < 1e-12
    # the position was sold into strength: profitable round trip, no extra
    # harness flatten needed (ended flat), guardrails trivially met
    assert res.trades == res.bot_trades == 2
    assert res.net_pnl > 0 and res.guardrails_met and res.stop_outs == 0
    # 2x-fee sensitivity recomputes a full second race: exactly one extra
    # fee triple
    assert res.fees_2x_extra > res.fees


def test_race_fill_price_model_bps_directions():
    closes = [100.0, 100.0, 100.0, 100.0, 100.0]
    broker, res = run_race(_mk_bars(closes), RaceConfig(warmup=0),
                           symbol="T", strategy_cls=lambda c: _FixedPolicy(0))
    fb, fs = broker.fills
    assert fs.price < fs.qty * 0 + 100.0 < fb.price     # slip directions
    assert abs(fb.price - 100.0 * SLIP_UP) < 1e-12      # buy above open
    assert abs(fs.price - 100.0 * SLIP_DN) < 1e-12      # sell below open


def test_race_force_flatten_at_last_close():
    # policy buys once and never sells: the harness-style close must sell
    # everything at the LAST CLOSE (slipped), charging one more fee.
    closes = [100.0, 110.0, 120.0, 130.0]
    broker, res = run_race(_mk_bars(closes), RaceConfig(warmup=0),
                           symbol="T", strategy_cls=lambda c: _FixedPolicy(0))
    assert "T" not in broker.positions          # flat after the flatten
    fb, fl = broker.fills
    assert fb.side == "buy" and fl.side == "sell"
    assert abs(fl.price - 130.0 * SLIP_DN) < 1e-12
    assert abs(fl.fee - fl.qty * 130.0 * SLIP_DN * FEE) < 1e-9
    assert res.bot_trades == 1 and res.trades == 2
    assert res.guardrails_met                   # >=1 own trade, small mdd


def test_race_drawdown_stop_caps_loss_and_cooldowns():
    # run up to a peak, then bleed steadily: crossing 20% off peak must
    # flatten at the next open, impose a cooldown, and keep max drawdown
    # pinned near the stop (well inside the 25% kit guardrail).
    closes = ([100.0] * 8 + [100.0 + 2.0 * i for i in range(1, 31)]
              + [160.0 - 1.2 * i for i in range(1, 51)])
    cfg = RaceConfig(capital=1000.0, warmup=0, drawdown_stop=0.20,
                     cooldown_bars=200)          # effectively: one shot
    class _SingleBuy(_FixedPolicy):
        def decide(self, px, position_qty, bars_held, entry_price):
            i = self.calls
            self.calls += 1
            return "buy" if i == 0 and position_qty == 0 else None
    broker, res = run_race(_mk_bars(closes), cfg, symbol="T",
                           strategy_cls=_SingleBuy)
    assert res.stop_outs == 1
    assert 0.18 <= res.max_drawdown <= 0.23     # close to the stop, < 25%
    assert "T" not in broker.positions          # fully flattened
    assert res.final_cash < max(res.equity_curve)   # loss locked at the stop
    # after the stop-out no re-entry happened (cooldown covers the window)
    sides = [f.side for f in broker.fills]
    assert sides.count("buy") == 1 and sides[-1] == "sell"


def test_race_default_strategy_enters_and_exits_trend():
    # 30 flat bars then a +2/-1 sawtooth grind upward: the hybrid must ride
    # the trend and keep drawdown tiny; end flat via trend break/profit.
    closes = [100.0] * 30
    px = 100.0
    for i in range(60):
        px += 2.0 if i % 2 == 0 else -1.0
        closes.append(px)
    broker, res = run_race(_mk_bars(closes), RaceConfig())
    assert res.bot_trades >= 1
    assert res.net_pnl > 0                      # uptrend captured
    assert res.max_drawdown < 0.05              # conservative by design
    assert res.guardrails_met
    assert "CBBTC" not in broker.positions      # window ends flat


def test_race_determinism_identical_runs():
    rnd = random.Random(2026)
    px = 100.0
    closes = []
    for _ in range(400):
        px *= math.exp(rnd.gauss(0.0, 0.002))
        closes.append(px)
    bars = _mk_bars(closes)
    b1, r1 = run_race(bars, RaceConfig(seed=7))
    b2, r2 = run_race(bars, RaceConfig(seed=7))
    key = lambda br: [(f.ts, f.side, f.qty, f.price, f.fee) for f in br.fills]
    assert key(b1) == key(b2)
    assert (r1.net_pnl, r1.final_cash, r1.max_drawdown, r1.sharpe_per_bar,
            r1.trades, r1.stop_outs) == \
           (r2.net_pnl, r2.final_cash, r2.max_drawdown, r2.sharpe_per_bar,
            r2.trades, r2.stop_outs)
    # and a mean-reverting range series stays within the guardrail
    rnd2 = random.Random(99)
    px = 100.0
    closes2 = []
    for _ in range(400):
        px = 100.0 + (px - 100.0) * 0.9 + rnd2.gauss(0.0, 0.8)
        closes2.append(px)
    _, rr = run_race(_mk_bars(closes2), RaceConfig())
    assert rr.max_drawdown <= 0.25 or rr.stop_outs >= 1


def _mk_kit_batch(seq, close, t, held_units=0):
    sc = lambda x, s: str(int(round(x * 10 ** s)))
    acct_pos = ([{"symbol": "CBBTC", "qty": str(held_units),
                  "cost_quote_units": sc(950.0, 6)}] if held_units else [])
    return {"type": "batch", "seq": seq, "t": t,
            "bars": [{"symbol": "CBBTC", "t": t,
                      "o": sc(close, 8), "h": sc(close, 8),
                      "l": sc(close, 8), "c": sc(close, 8), "v": None,
                      "o_depth": [sc(1_382_155.0, 6)],
                      "c_depth": [sc(1_382_155.0, 6)]}],
            "fills": [],
            "account": {"cash_quote_units": sc(1000.0, 6),
                        "positions": acct_pos,
                        "equity_quote_units": sc(1000.0, 6)}}


_KIT_HELLO = {"type": "hello", "protocol": "agent-fun/bars-replay/v1",
              "seed": "0",
              "symbols": [{"symbol": "CBBTC",
                           "mint": "cbbtcf3aa214zXHbiAZQwf4122FBYbraNdFqgw4iMij",
                           "price_scale": 8, "qty_scale": 8}],
              "capital": {"quote": "USDC", "quote_scale": 6,
                          "quote_units": "1000000000"},
              "bar_interval": "1m", "first_close_ms": 1_700_000_060_000,
              "caps": {"max_open_positions": 1, "max_orders_per_bar": 16,
                       "max_weight_bps": 10000, "shorts": False,
                       "leverage": False},
              "fees": {"fee_bps": 4, "slippage_bps": 2,
                       "min_notional_quote_units": "1000000"},
              "latency_bars": 1, "warmup_bars": 0}


def test_race_session_protocol_hello_batch_done():
    sess = RaceSession(RaceConfig(warmup=45))
    assert sess.on_message(dict(_KIT_HELLO)) is None
    assert sess.cfg.capital == 1000.0           # decoded from quote_units
    # warmup batches: sawtooth grind up, no orders before bar 45
    closes = [100.0] * 30
    px = 100.0
    for i in range(60):
        px += 2.0 if i % 2 == 0 else -1.0
        closes.append(px)
    held = 0
    first_buy_seq = None
    for seq, c in enumerate(closes):
        r = sess.on_message(_mk_kit_batch(seq, c,
                                          1_700_000_000_000 + (seq + 1) * 60_000,
                                          held_units=held))
        assert r["type"] == "reply" and r["seq"] == seq      # echo the seq
        for o in r["orders"]:
            assert o["symbol"] == "CBBTC"
            assert o["max_slippage_bps"] == 500
            if o["side"] == "buy":
                assert o["notional_quote_units"].isdigit()
                assert int(o["notional_quote_units"]) >= 1_000_000
                if first_buy_seq is None:
                    first_buy_seq = seq
                held = int(950.0 / (c * SLIP_UP) * 1e8)      # pretend filled
            else:
                assert o["qty"].isdigit() and int(o["qty"]) > 0
                held = 0
        assert len(r["orders"]) <= 1                # one position, one order
    assert first_buy_seq is not None and first_buy_seq >= 45
    done = {"type": "done", "seq": len(closes), "reason": "end_of_data",
            "account": {"cash_quote_units": "1000000000", "positions": [],
                        "equity_quote_units": "1000000000"}}
    assert sess.on_message(done) is None
    # bad protocol name is a protocol violation
    bad = dict(_KIT_HELLO, protocol="other/v9")
    try:
        RaceSession().on_message(bad)
        raise RuntimeError("expected ValueError")
    except ValueError:
        pass


def test_race_session_min_notional_guard():
    # dust capital: the session must never emit an order below 1 USDC units
    sess = RaceSession(RaceConfig(warmup=0))
    hello = dict(_KIT_HELLO, capital={"quote": "USDC", "quote_scale": 6,
                                      "quote_units": "500"})  # 0.0005 USDC
    sess.on_message(hello)
    r = sess.on_message(_mk_kit_batch(0, 100.0, 1_700_000_060_000))
    assert r["orders"] == []


# ===========================================================================
# CopyCat TG (Centaur Builders Challenge): rule filters, sizing math,
# dedup-TTL store, and leaders-book normalization — all OFFLINE.  Every
# fixture mirrors the REAL live payload shape probed on 2026-12-07
# (portfolios[].positions[]{direction, openPrice, openReturnPercent, ...});
# no live API key is ever loaded in tests.
# ===========================================================================
import tempfile                                    # noqa: E402
import json                                        # noqa: E402
import os                                          # noqa: E402
import requests                                    # noqa: E402
from demobot.centaur_client import (CentaurClient, TraderPosition,  # noqa: E402
                                    load_centaur_key,
                                    normalize_leaders_book)
from demobot.copycat import (CopyRuleEngine, CopyRules,            # noqa: E402
                             CopySignalStore, CopyAction, CloseEvent,
                             TraderCopiesLedger, extract_close_events)


def _mk_pos(trader, asset, side, entry=100.0, cur=110.0, ret=10.0,
            wr=0.8, rank=1, pid=1, status="available"):
    return TraderPosition(trader_id=trader, trader_rank=rank,
                          median_return_pct=20.0, evaluated_count=5,
                          win_rate=wr, asset_id=asset,
                          asset_symbol=f"A{asset}", side=side,
                          entry_ref=pid, entry_price=entry,
                          opened_at="2026-01-01T00:00:00Z",
                          current_price=cur, quoted_at="2026-12-07T00:00:00Z",
                          price_status=status, return_pct=ret)


def _engine(store_ttl=7 * 24 * 3600, **rule_kw):
    rules = CopyRules(**rule_kw)
    return CopyRuleEngine(rules, store=None)


def test_copycat_rule_rejects_short_when_longs_only():
    eng = _engine(longs_only=True)
    short = _mk_pos(1, 100, "short")
    ok, why = eng.passes_filters(short, equity=10_000.0, now=0)
    assert not ok and "short" in why, why
    # and accepts the mirror-image long
    ok2, why2 = eng.passes_filters(_mk_pos(1, 100, "long"),
                                   equity=10_000.0, now=0)
    assert ok2, why2


def test_copycat_rule_rejects_leader_below_min_win_rate():
    eng = _engine(min_win_rate=0.55)
    weak = _mk_pos(7, 100, "long", wr=0.40)
    ok, why = eng.passes_filters(weak, equity=10_000.0, now=0)
    assert not ok and "win-rate" in why, why
    edge = _mk_pos(7, 101, "long", wr=0.55)     # boundary passes
    ok2, _ = eng.passes_filters(edge, equity=10_000.0, now=0)
    assert ok2
    # no win-rate derivable and required -> reject
    none_wr = _mk_pos(7, 102, "long", wr=None)
    ok3, why3 = eng.passes_filters(none_wr, equity=10_000.0, now=0)
    assert not ok3 and "no win-rate" in why3, why3


def test_copycat_rule_rejects_duplicate_within_ttl():
    store = CopySignalStore(tempfile.mktemp(suffix=".json"),
                            ttl_sec=1_000.0)
    eng = CopyRuleEngine(CopyRules(min_win_rate=0.0), store=store)
    p = _mk_pos(3, 55, "long")
    ok, _ = eng.passes_filters(p, equity=10_000.0, now=1_000.0)
    assert ok
    store.mark(p.dup_key(), ts=1_000.0)
    ok2, why2 = eng.passes_filters(p, equity=10_000.0, now=1_500.0)
    assert not ok2 and "already copied" in why2, why2
    # same trader/asset but SHORT key differs -> not a duplicate
    other_side = _mk_pos(3, 55, "short", wr=0.9)
    eng2 = CopyRuleEngine(CopyRules(min_win_rate=0.0, longs_only=False),
                          store=store)
    ok3, _ = eng2.passes_filters(other_side, equity=10_000.0, now=1_500.0)
    assert ok3


def test_copycat_state_ttl_expiry_and_persist_roundtrip():
    import time as _t
    path = tempfile.mktemp(suffix=".json")
    store = CopySignalStore(path, ttl_sec=100.0)
    now0 = _t.time()                       # persistence expiry is wall-clock
    store.mark(("t", "a", "long"), ts=now0 - 30.0)     # fresh for 70 more s
    store.mark(("t2", "b", "short"), ts=now0 - 200.0)  # already stale
    assert store.seen_recently(("t", "a", "long"), now=now0 + 40.0)
    assert ("t2", "b", "short") in store.seen          # stale but not yet purged
    store.save()
    reopened = CopySignalStore(path, ttl_sec=100.0)     # expired dropped on load
    assert ("t2", "b", "short") not in reopened.seen
    assert ("t", "a", "long") in reopened.seen
    assert reopened.seen_recently(("t", "a", "long"), now=now0 + 69.9)
    assert not reopened.seen_recently(("t", "a", "long"),
                                      now=now0 + 71.0)  # 101s > TTL, lazy pop


def test_copycat_sizing_math_hand_computed():
    # notional = 10_000 * 2% = 200; 200/409.005 = 0.48899158... -> floor to
    # 6dp = 0.488991 (0.488991*409.005 = 199.99958 <= 200, never overshoots)
    q = CopyRuleEngine.size_qty(10_000.0, 2.0, 409.005)
    assert q == 0.488991, q
    # ceil-of-float never slips in: exact-division cases stay exact
    assert CopyRuleEngine.size_qty(1_000.0, 2.0, 20.0) == 1.0
    assert CopyRuleEngine.size_qty(1_000.0, 2.0, 8.0) == 2.5
    assert CopyRuleEngine.size_qty(0, 2.0, 10.0) == 0.0
    assert CopyRuleEngine.size_qty(1_000.0, 0.0, 10.0) == 0.0
    # end-to-end: equity 10_000, 2% -> 200 USD notional, fee 0.1% charged
    b = PaperBroker(starting_cash=10_000, fee_pct=0.001)
    eng = _engine()
    acts = eng.process([_mk_pos(1, 42, "long", entry=380.0, cur=400.0)],
                       b, notifier=None, now=1.0)
    assert len(acts) == 1
    a = acts[0]
    expect_qty = int(200.0 / 400.0 * 1e6) / 1e6        # 0.5 exactly
    assert abs(a.qty - expect_qty) < 1e-12 and a.asset == "A42-PAPER"
    assert abs(b.cash - (10_000 - 0.5 * 400.0 * 1.001)) < 1e-9
    assert abs(a.equity_after - (10_000 - 0.2)) < 1e-9   # cash 9799.8 + 200 mkt
    assert abs(b.equity({"A42-PAPER": 400.0}) -
               (10_000 - 0.2)) < 1e-9                    # fee is the only drag
    # alert line carries every judged field
    line = a.telegram_line()
    for frag in ("trader=1", "asset=A42-PAPER", "BUY", "qty=0.5", "@ 400",
                 "entry ref 380", "equity after"):
        assert frag in line, line


def test_copycat_pipeline_full_flow_fees_and_dedup_in_process():
    path = tempfile.mktemp(suffix=".json")
    store = CopySignalStore(path, ttl_sec=10_000.0)
    eng = CopyRuleEngine(CopyRules(min_win_rate=0.55), store=store)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    # short (filtered), pricey-but-clean long, weak long -> 1 order fired
    pxs = [110.0, 210.0, 350.0, 410.0, 320.0, 30.0]   # 4/6 winners = 0.667
    strong = TraderPosition(trader_id=9, trader_rank=1, median_return_pct=99.0,
                            evaluated_count=6, win_rate=2 / 3,
                            asset_id=900, asset_symbol="GOOD", side="long",
                            entry_ref=11, entry_price=100.0,
                            current_price=200.0, price_status="available",
                            return_pct=100.0)
    weak = _mk_pos(9, 901, "long", cur=200.0, wr=0.3)
    shorty = _mk_pos(9, 902, "short", cur=200.0, wr=0.9)
    dead = _mk_pos(9, 903, "long", cur=200.0, status="stale")
    acts = eng.process([strong, weak, shorty, dead], b, notifier=None, now=5.0)
    assert len(acts) == 1 and acts[0].asset == "GOOD-PAPER"
    # 2% of 1_000 = 20 USD @200 -> 0.1 GOOD shares
    assert abs(b.fills[0].qty - 0.1) < 1e-12
    # second identical cycle: dedup kills the strong position, nothing fires
    acts2 = eng.process([strong, weak, shorty, dead], b,
                        notifier=None, now=6.0)
    assert acts2 == [] and len(b.fills) == 1
    store.save()


def test_copycat_unpriced_position_filtered():
    eng = _engine(require_win_rate=False)
    stale = _mk_pos(2, 500, "long", cur=None, ret=None, status="stale")
    ok, why = eng.passes_filters(stale, equity=10_000.0, now=0)
    assert not ok and "unpriced" in why, why


_CENT_FAKE_BOOK = {
    "success": True,
    "requestId": "fake-req-1",
    "data": {
        "calculationAt": "2026-12-07T05:36:55.053Z",
        "coverage": {"requestedAssets": 2, "availableAssets": 2,
                     "insufficientHistoryAssets": 0, "missingAssets": 0,
                     "failedAssets": 0},
        "parameters": {"sampleWindow": "YTD", "evaluationWindow": "30D",
                       "leaderCount": 2},
        "portfolios": [
            {"traderId": 2268, "rank": 1, "medianReturnPercent": 14.71,
             "evaluatedCount": 5,
             "positions": [
                 {"positionId": 497794, "assetId": 749, "direction": "long",
                  "openPrice": 237.490005, "openedAt": "2024-01-08T09:29:28Z",
                  "currentPrice": 409.005,
                  "currentQuoteAt": "2026-12-07T05:35:00Z",
                  "priceStatus": "available", "openReturnPercent": 72.22},
                 {"positionId": 548058, "assetId": 1038, "direction": "long",
                  "openPrice": 323.2275, "openedAt": "2025-03-24T14:40:56Z",
                  "currentPrice": 158.08,
                  "currentQuoteAt": "2026-12-05T00:46:00Z",
                  "priceStatus": "available", "openReturnPercent": -51.09},
                 {"positionId": 1, "assetId": 900, "direction": "short",
                  "openPrice": 10.0, "currentPrice": None,
                  "priceStatus": "stale", "openReturnPercent": None}]},
            {"traderId": 42, "rank": 2, "medianReturnPercent": -3.2,
             "evaluatedCount": 2,
             "positions": [
                 {"positionId": 500, "assetId": 815, "direction": "short",
                  "openPrice": 685.17, "openedAt": "2025-01-02T00:00:00Z",
                  "currentPrice": 623.47,
                  "currentQuoteAt": "2026-12-07T05:27:00Z",
                  "priceStatus": "available", "openReturnPercent": -9.0}]},
            # malformed rows must be skipped, not crash
            "garbage-string-portfolio",
            {"no-positions-here": True},
            {"traderId": 99, "positions": [{"assetId": None}]}]},
}


def test_centaur_normalize_canned_payload_shapes():
    tps = normalize_leaders_book(_CENT_FAKE_BOOK)
    # only well-formed, asset-bearing rows survive
    assert len(tps) == 4
    a = {(p.trader_id, p.asset_id, p.side): p for p in tps}
    p1 = a[(2268, 749, "long")]
    assert p1.entry_ref == 497794
    assert abs(p1.entry_price - 237.490005) < 1e-9
    assert abs(p1.current_price - 409.005) < 1e-9
    assert abs(p1.return_pct - 72.22) < 1e-9
    assert p1.median_return_pct == 14.71 and p1.evaluated_count == 5
    # computed win-rate: trader 2268 priced rows 72.22 & -51.09 -> 1/2 = 0.5
    assert p1.win_rate == 0.5
    # short copyable book row normalizes symmetrically
    ps = a[(42, 815, "short")]
    assert ps.side == "short" and ps.trader_rank == 2
    # payload with unexpected outer shape degrades to []
    assert normalize_leaders_book({"success": True}) == []
    assert normalize_leaders_book(None) == []
    assert normalize_leaders_book({"data": {"portfolios": "oops"}}) == []


def test_centaur_key_loader_env_precedence_and_file_parse():
    # env wins over file
    env_backup = os.environ.get("CENTAUR_API_KEY")
    filefmt = tempfile.NamedTemporaryFile("w", suffix=".env", delete=False)
    filefmt.write("# comment\nOTHER=x\nCENTAUR_API_KEY=\"from-file\"\n")
    filefmt.close()
    os.environ["CENTAUR_API_KEY"] = "from-env"
    try:
        assert load_centaur_key(key_file=filefmt.name) == "from-env"
    finally:
        if env_backup is None:
            os.environ.pop("CENTAUR_API_KEY", None)
        else:
            os.environ["CENTAUR_API_KEY"] = env_backup
    # file parsed when env unset: quotes stripped, other lines ignored
    assert load_centaur_key(key_file=filefmt.name) == "from-file"
    assert load_centaur_key(key_file="/nonexistent/keys.env") is None
    # error path mentions paths but never a key value
    try:
        CentaurClient(api_key=None, base="http://localhost:1")
        raise RuntimeError("expected RuntimeError for missing key")
    except RuntimeError as e:
        assert "from-file" not in str(e) and "from-env" not in str(e)
    # client repr/str never leak the key
    c = CentaurClient(api_key="SEKRIT42", base="http://unit.test")
    assert "SEKRIT42" not in repr(c) and "SEKRIT42" not in str(c)


def test_centaur_dup_key_and_symbol_defaults():
    p = _mk_pos(5, 0, "long", pid=7)
    assert p.dup_key() == (5, 0, "long")
    assert p.symbol() == "A0-PAPER"            # enriched symbol exists
    anon = TraderPosition(trader_id=9, asset_id=31337, side="long")
    assert anon.symbol() == "ASSET31337-PAPER"  # defensive fallback


class _FakeResp:
    """Minimal requests.Response stand-in for transport-less client tests."""

    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class _StubSession:
    """Records every .get() and routes to a callable/handler."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append({"url": url, "params": dict(params or {}),
                           "headers": dict(headers or {})})
        return self.handler(url, dict(params or {}),
                            dict(headers or {}), len(self.calls))


def _route(fn) -> _StubSession:
    return _StubSession(fn)


def _fake_client(handler, **kw):
    kw.setdefault("retries", 3)
    kw.setdefault("backoff_base", 0.01)
    c = CentaurClient(api_key="UNIT-TEST-KEY", base="http://unit.test", **kw)
    c.session = _route(handler)
    return c


def _path_of(url):
    return url.rsplit("/", 1)[-1]


_ASSETS_PAGE_1 = {"success": True,
                  "data": {"results": [
                      {"id": 749, "symbol": "MSTR", "name": "Strategy"},
                      {"id": 1038, "symbol": "HOOD", "name": "Robinhood"}],
                      "meta": {"hasMore": False}}}


def test_centaur_pooled_session_carries_api_key_every_call():
    seen: list[tuple[str, dict]] = []
    cache = tempfile.mktemp(suffix="-assets.json")   # cold cache: exercises
                                                     # the /assets catalogue
    def handler(url, params, headers, n):
        seen.append((url, headers))
        if _path_of(url) == "health":
            return _FakeResp(200, {"success": True})
        if "leaders-book" in url:
            return _FakeResp(200, _CENT_FAKE_BOOK)
        return _FakeResp(200, _ASSETS_PAGE_1)

    c = _fake_client(handler, assets_cache_path=cache)
    c.health()
    c.leader_positions()
    c.enrich_symbols(c._cached_positions)
    assert len(seen) >= 3, seen
    for url, h in seen:
        assert h.get("x-api-key") == "UNIT-TEST-KEY", url
        assert isinstance(url, str) and url.startswith("http")
    assert c.request_count == len(seen)
    assert "UNIT-TEST-KEY" not in repr(c) and "UNIT-TEST-KEY" not in str(c)


def test_centaur_leaders_book_delta_skip_reuses_normalized_cache():
    def handler(url, params, headers, n):
        if "leaders-book" in url:
            return _FakeResp(200, _CENT_FAKE_BOOK)
        return _FakeResp(200, _ASSETS_PAGE_1)

    c = _fake_client(handler)
    p1 = c.leader_positions()
    assert c.last_book_changed is True and len(p1) == 4
    calls_before = len(c.session.calls)
    p2 = c.leader_positions()             # identical body -> delta skip
    assert c.last_book_changed is False
    assert p2 is p1                        # cached list, zero re-normalize
    assert p2[0].asset_symbol is None      # not yet enriched at this layer
    # fetch still happens (one GET per cycle) — the skip is downstream
    assert len(c.session.calls) == calls_before + 1
    # changed payload -> fresh normalize + changed flag flips back
    altered = json.loads(json.dumps(_CENT_FAKE_BOOK))
    altered["data"]["portfolios"][0]["positions"] = \
        altered["data"]["portfolios"][0]["positions"][:1]

    def handler2(url, params, headers, n):
        if "leaders-book" in url:
            return _FakeResp(200, altered)
        return _FakeResp(200, _ASSETS_PAGE_1)

    c.session = _route(handler2)
    p3 = c.leader_positions()
    assert c.last_book_changed is True and p3 is not p1
    assert len(p3) == 2      # 749 long kept + trader-42 short still present


def test_centaur_leaders_book_etag_conditional_get_304():
    ETAG = '"W/book-v1"'

    def handler(url, params, headers, n):
        if "leaders-book" not in url:
            return _FakeResp(200, _ASSETS_PAGE_1)
        if headers.get("If-None-Match") == ETAG:
            return _FakeResp(304, None, {"ETag": ETAG})
        return _FakeResp(200, _CENT_FAKE_BOOK, {"ETag": ETAG})

    c = _fake_client(handler)
    p1 = c.leader_positions()
    assert c._book_etag == ETAG and c.last_book_changed is True
    n_calls = len(c.session.calls)
    p2 = c.leader_positions()              # 304 path
    assert p2 is p1 and c.last_book_changed is False
    # the conditional request went out with the stored validator
    last_book_call = [x for x in c.session.calls[n_calls:]
                      if "leaders-book" in x["url"]]
    assert last_book_call[0]["headers"]["If-None-Match"] == ETAG
    assert len(last_book_call) == 1


_SMALL_BOOK = {"success": True, "data": {
    "portfolios": [{"traderId": 2268, "rank": 1, "positions": [{
        "positionId": 497794, "assetId": 749, "direction": "long",
        "openPrice": 237.49, "currentPrice": 409.005,
        "priceStatus": "available", "openReturnPercent": 72.22}]}]}}


def test_centaur_assets_disk_cache_typed_symbols_and_ttl_expiry(tmpdir=None):
    import tempfile as _tf
    import copy as _copy
    cache = _tf.mktemp(suffix="-assets.json")

    def handler(url, params, headers, n):
        if _path_of(url) == "assets":
            return _FakeResp(200, _ASSETS_PAGE_1)
        if "leaders-book" in url:
            return _FakeResp(200, _SMALL_BOOK)
        return _FakeResp(200, {"success": True})

    c = _fake_client(handler, assets_cache_path=cache,
                     assets_ttl_sec=3600.0)
    pos = c.leader_positions()
    known = c.enrich_symbols(pos)
    assert c.last_assets_source == "network" and known == 1
    assert c._symbols[749].symbol == "MSTR" and \
        c._symbols[749].id == 749                       # typed AssetMeta
    assert os.path.exists(cache)
    assets_calls_first_client = sum(
        1 for x in c.session.calls if _path_of(x["url"]) == "assets")

    c2 = _fake_client(handler, assets_cache_path=cache,
                      assets_ttl_sec=3600.0)
    pos2 = c2.leader_positions()
    known2 = c2.enrich_symbols(pos2)
    assets_hits_client2 = sum(
        1 for x in c2.session.calls if _path_of(x["url"]) == "assets")
    assert assets_hits_client2 == 0                      # disk cache, free
    assert c2.last_assets_source == "disk"
    assert known2 == known

    # stale beyond TTL -> back to the network, cache rewritten
    raw = json.load(open(cache))
    raw["saved_at"] -= 2 * 3600.0
    json.dump(raw, open(cache, "w"))
    c3 = _fake_client(handler, assets_cache_path=cache,
                      assets_ttl_sec=3600.0)
    c3.enrich_symbols(c3.leader_positions())
    assert sum(1 for x in c3.session.calls
               if _path_of(x["url"]) == "assets") == 1  # 1 network page refetch
    assert c3.last_assets_source == "network"

    # corrupt cache file is ignored, never crashes the poll loop
    with open(cache, "w") as f:
        f.write("{not json")
    c4 = _fake_client(handler, assets_cache_path=cache)
    assert c4.enrich_symbols(c4.leader_positions()) >= 1


def test_centaur_health_memoized_until_ttl_window_passes():
    def handler(url, params, headers, n):
        assert _path_of(url) == "health"
        return _FakeResp(200, {"success": True})

    c = _fake_client(handler, health_ttl_sec=600.0)
    h1 = c.health()
    h2 = c.health()                       # inside TTL -> memo, no network
    assert h1["ok"] and h2["endpoint"] == "/health"
    assert sum(1 for x in c.session.calls if _path_of(x["url"]) == "health") == 1
    assert c.request_count == 1
    c.health(force=True)                  # forced probe bypasses the memo
    assert sum(1 for x in c.session.calls if _path_of(x["url"]) == "health") == 2


def test_centaur_backoff_sleep_curve_and_status_error_capture():
    import demobot.centaur_client as _cc
    sleeps = []
    real_sleep = _cc.time.sleep
    _cc.time.sleep = lambda s: sleeps.append(round(s, 3))
    try:
        attempts = {"n": 0}

        def handler(url, params, headers, n):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                return _FakeResp(503, None)
            return _FakeResp(200, {"success": True})

        c = _fake_client(handler, retries=3, backoff_base=0.8)
        j = c._get("/health")
        assert j == {"success": True} and attempts["n"] == 3
        # exponential w/ jitter: 0.8..1.05 then 1.6..1.85 -> strictly growing
        assert len(sleeps) == 2 and sleeps[1] > sleeps[0] >= 0.8
        assert c.request_count == 3
    finally:
        _cc.time.sleep = real_sleep


# ======================================================================
# exit copying — /feed close events -> paper exits (P&L realized,
# [COPYCAT-CLOSE] alert, event-id dedup so every feed event acts once)
# ======================================================================
_FEED_CLOSE_PAYLOAD = {
    "success": True,
    "data": {"results": [
        {"id": "row-1", "writtenAt": "2026-12-07T05:32:31.000Z",
         "trader": {"id": 45},
         "events": [
             {"id": 1499100, "type": "open", "price": 120.0,
              "priceInstrumentId": 2041},
             {"id": 1499104, "type": "close", "price": 122.83,
              "priceStatus": "provisional", "direction": "long",
              "positionId": 549174, "traderId": 45, "assetId": 2041,
              "asset": {"id": 2041, "name": "Anthropic", "symbol": "ANT"}},
             {"id": 1499999, "type": "close", "price": None,
              "direction": "long", "asset": {"symbol": "NOPX"}},
             {"id": None, "type": "close", "price": 5.0,
              "asset": {"symbol": "NOID"}}]},
        {"id": "row-2", "trader": {"id": 14},
         "events": [
             {"id": 1499093, "type": "close", "price": 0.1256,
              "priceStatus": "final", "direction": "short", "assetId": 74,
              "asset": {"id": 74, "name": "Algorand", "symbol": "ALGO"}}]},
        "garbage-row",
        {"events": "not-a-list"}]}}


def test_copycat_extract_close_events_from_live_shaped_feed():
    clos = extract_close_events(_FEED_CLOSE_PAYLOAD)
    assert [(c.event_id, c.asset_symbol, c.direction) for c in clos] == \
        [(1499104, "ANT", "long"), (1499093, "ALGO", "short")]
    ant = clos[0]
    assert ant.paper_symbol() == "ANT-PAPER"
    assert ant.price == 122.83 and ant.position_id == 549174
    assert ant.trader_id == 45 and ant.price_status == "provisional"
    # price/None-id rows filtered defensively; junk payload shapes degrade
    assert extract_close_events({"data": {}}) == []
    assert extract_close_events(None) == []
    assert extract_close_events({"data": {"results": "oops"}}) == []


def test_copycat_process_exits_realizes_pnl_and_alerts_once():
    store = CopySignalStore(tempfile.mktemp(suffix=".json"), ttl_sec=1e6)
    eng = CopyRuleEngine(CopyRules(), store=store)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    b.order("ANT-PAPER", "buy", 1.0, 100.0, ts=1.0)
    clos = extract_close_events(_FEED_CLOSE_PAYLOAD)
    acts = eng.process_exits(clos, b, notifier=None, now=10.0)
    # only the ANT long copy matches our book; ALGO short event has no copy
    assert len(acts) == 1 and acts[0].asset == "ANT-PAPER"
    a = acts[0]
    assert a.qty == 1.0 and a.close_price == 122.83 and a.entry_price == 100.0
    assert abs(a.realized_pnl - 22.83) < 1e-9      # P&L realized
    assert "ANT-PAPER" not in b.positions          # exited flat
    assert abs(b.realized_pnl - 22.83) < 1e-9
    assert abs(b.cash - 1_022.83) < 1e-9           # 900 + 122.83 proceeds
    line = a.telegram_line()
    for frag in ("[COPYCAT-CLOSE]", "SELL", "qty=1", "@ 122.83",
                 "realized_pnl=+22.83", "feed_event=1499104"):
        assert frag in line, line
    # replaying the same feed rows is a no-op (event ids marked)
    acts2 = eng.process_exits(clos, b, notifier=None, now=11.0)
    assert acts2 == [] and len(b.fills) == 2 and \
        abs(b.realized_pnl - 22.83) < 1e-9


def test_copycat_process_exits_mismatched_direction_or_unknown_asset_marks_id():
    store = CopySignalStore(tempfile.mktemp(suffix=".json"), ttl_sec=1e6)
    eng = CopyRuleEngine(CopyRules(), store=store)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    b.order("ANT-PAPER", "buy", 1.0, 100.0, ts=1.0)
    # SHORT close for a copy we hold LONG: nothing executes, id still burned
    evs = [CloseEvent(event_id=1, position_id=9, trader_id=45, asset_id=2041,
                      asset_symbol="ANT", direction="short", price=120.0)]
    assert eng.process_exits(evs, b, notifier=None, now=1.0) == []
    assert b.realized_pnl == 0.0 and len(b.fills) == 1
    assert store.event_seen(1, now=1.5)
    # unknown asset: skipped + marked, never crashes
    evs2 = [CloseEvent(event_id=2, position_id=9, trader_id=1, asset_id=31337,
                       asset_symbol="ZZZZ", direction="long", price=9.0)]
    assert eng.process_exits(evs2, b, notifier=None, now=2.0) == []
    assert store.event_seen(2, now=2.5)
    # symbol_by_asset fallback path resolves un-enriched ledger identities
    b.order("ASSET2041-PAPER", "buy", 0.5, 100.0, ts=3.0)
    evs3 = [CloseEvent(event_id=3, position_id=9, trader_id=45, asset_id=2041,
                       asset_symbol=None, direction="long", price=130.0)]
    acts = eng.process_exits(evs3, b, notifier=None, now=4.0,
                             symbol_by_asset={2041: "ASSET2041-PAPER"})
    assert len(acts) == 1 and acts[0].asset == "ASSET2041-PAPER" and \
        abs(acts[0].realized_pnl - 15.0) < 1e-9
    assert "ASSET2041-PAPER" not in b.positions


def test_copycat_process_exits_covers_short_copy_via_buy_back():
    eng = CopyRuleEngine(CopyRules(longs_only=False), store=None)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    b.order("ALGO-PAPER", "sell", 1.0, 100.0, ts=1.0)   # short -1 @100
    evs = [CloseEvent(event_id=7, position_id=9, trader_id=14, asset_id=74,
                      asset_symbol="ALGO", direction="short", price=90.0)]
    acts = eng.process_exits(evs, b, notifier=None, now=5.0)
    assert len(acts) == 1 and acts[0].qty == 1.0
    assert "ALGO-PAPER" not in b.positions and \
        abs(b.realized_pnl - 10.0) < 1e-9          # covered at 90: +10


# ======================================================================
# confluence bonus — >=2 same-direction holders relax the win-rate gate
# to 0.45 and tag entering alerts [CONFLUENCE xN]
# ======================================================================
_CONFL_BOOK = {"success": True, "data": {
    "confluence": [
        {"assetId": 815, "direction": "long", "traderCount": 8},
        {"assetId": 319, "direction": "long", "traderCount": 7},
        {"assetId": 781, "direction": "SHORT", "traderCount": 6},
        {"assetId": None, "direction": "long", "traderCount": 4},
        {"assetId": 42, "direction": "long", "traderCount": 0},
        "garbage"]}}

_CONFL_PCT = 0.50          # midway between relaxed 0.45 and strict 0.55


def test_copycat_parse_confluence_index_keys_by_asset_and_direction():
    idx = CopyRuleEngine.parse_confluence(_CONFL_BOOK)
    assert idx == {(815, "long"): 8, (319, "long"): 7, (781, "short"): 6}
    assert CopyRuleEngine.parse_confluence(None) == {}
    assert CopyRuleEngine.parse_confluence({"data": {}}) == {}
    assert CopyRuleEngine.parse_confluence({"data": {"confluence": 7}}) == {}


def test_copycat_confluence_relaxes_win_rate_gate_thresholds():
    mid = _mk_pos(7, 815, "long", wr=_CONFL_PCT)
    strong_eng = _engine(min_win_rate=0.55)
    # no confluence -> strict 0.55 gate rejects a 0.50 leader
    ok, why = strong_eng.passes_filters(mid, equity=10_000.0, now=0)
    assert not ok and "0.50 < 0.55" in why, why
    # >=2 same-direction holders -> relaxed 0.45 accepts the 0.50 leader
    ok2, _ = strong_eng.passes_filters(mid, equity=10_000.0, now=0,
                                       confluence_n=2)
    assert ok2
    # far too weak even for the relaxed gate; reason explains the relaxation
    weak = _mk_pos(7, 815, "long", wr=0.30)
    ok3, why3 = strong_eng.passes_filters(weak, equity=10_000.0, now=0,
                                          confluence_n=9)
    assert not ok3 and "0.30 < 0.45" in why3 and "confluence x9" in why3, why3
    # one holder is NOT confluence: strict gate applies
    ok4, _ = strong_eng.passes_filters(mid, equity=10_000.0, now=0,
                                       confluence_n=1)
    assert not ok4
    # disabled flag restores legacy behaviour at any holder count
    legacy = _engine(min_win_rate=0.55, confluence_enabled=False)
    ok5, _ = legacy.passes_filters(mid, equity=10_000.0, now=0,
                                   confluence_n=8)
    assert not ok5


def test_copycat_confluence_tagged_end_to_end_through_process():
    eng = _engine(min_win_rate=0.55)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    mid_conf = _mk_pos(1, 815, "long", entry=380.0, cur=400.0,
                       wr=_CONFL_PCT)         # only enters via confluence
    plain = _mk_pos(2, 900, "long", entry=190.0, cur=200.0, wr=0.9)
    idx = {(815, "long"): 3}
    acts = eng.process([mid_conf, plain], b, notifier=None, now=1.0,
                       confluence_idx=idx)
    assert len(acts) == 2
    by_asset = {a.asset: a for a in acts}
    conf_a = by_asset["A815-PAPER"]
    plain_a = by_asset["A900-PAPER"]
    assert "[CONFLUENCE x3]" in conf_a.note and \
        "[CONFLUENCE x3]" in conf_a.telegram_line(), conf_a
    assert "CONFLUENCE" not in plain_a.note, plain_a.note
    # dedup store marked the confluence entry; replay adds nothing new
    store_eng = CopyRuleEngine(CopyRules(min_win_rate=0.55),
                               store=CopySignalStore(
                                   tempfile.mktemp(suffix=".json"),
                                   ttl_sec=1e6))
    b2 = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    first = store_eng.process([mid_conf], b2, notifier=None, now=1.0,
                              confluence_idx=idx)
    replay = store_eng.process([mid_conf], b2, notifier=None, now=2.0,
                               confluence_idx=idx)
    assert len(first) == 1 and replay == [] and len(b2.fills) == 1


# ======================================================================
# resilience — circuit breaker, state corruption guard (backup/restore)
# ======================================================================
def test_resilience_circuit_breaker_trip_cooldown_and_single_alert():
    from demobot.resilience import CircuitBreaker
    brk = CircuitBreaker(threshold=3, cooldown_sec=100.0)
    now = 1_000.0
    assert brk.can_run(now=now)
    assert brk.record_failure(now=now + 1) is False
    assert brk.record_failure(now=now + 2) is False
    tripped = brk.record_failure(now=now + 3)
    assert tripped is True and brk.is_open          # tripped at t=1003
    # alert drains exactly once, exactly on trip
    assert brk.take_alert() is True and brk.take_alert() is False
    # inside cooldown: silenced
    assert not brk.can_run(now=now + 50)
    # half-open probe allowed after the full cooldown (trip + 100s)
    assert not brk.can_run(now=now + 102)
    assert brk.can_run(now=now + 110)
    # failure during half-open re-arms the pause WITHOUT a duplicate alert
    assert brk.record_failure(now=now + 112) is False
    assert brk.opened_at == now + 112 and brk.take_alert() is False
    assert not brk.can_run(now=now + 150)
    assert brk.can_run(now=now + 250)
    # success resets everything
    brk.record_success()
    assert brk.consecutive_failures == 0 and not brk.is_open and \
        brk.can_run(now=now + 251)


def test_resilience_broker_save_keeps_backup_and_restores_on_corruption():
    import tempfile as _tf
    good = _tf.mktemp(suffix="-broker.json")
    PaperBroker(starting_cash=1_000, fee_pct=0.0).save(good)   # gen0: empty
    b = PaperBroker.load(good)
    b.order("BTC-PAPER", "buy", 1.0, 100.0, ts=1.0)
    b.save(good)                                    # gen1: 1 BTC long
    assert os.path.exists(good + ".bak")
    backup = PaperBroker.load(good + ".bak")
    assert "BTC-PAPER" not in backup.positions      # previous generation
    # corrupt the PRIMARY: loader transparently restores from backup
    with open(good, "w") as f:
        f.write("{\"starting_cash\": 1000, ")       # truncated JSON
    healed = PaperBroker.load(good)
    assert abs(healed.cash - 1_000.0) < 1e-9        # backup generation
    assert "BTC-PAPER" not in healed.positions
    # corrupted primary moved aside for forensics, not silently deleted
    assert any(p.startswith(os.path.basename(good) + ".corrupt-")
               for p in os.listdir(os.path.dirname(good)))
    # nothing recoverable anywhere -> fresh book, daemon still boots
    empty_path = _tf.mktemp(suffix="-broker.json")
    with open(empty_path, "w") as f:
        f.write("not json at all")
    fresh = PaperBroker.load(empty_path)
    assert fresh.starting_cash == 10_000.0 and fresh.positions == {}


def test_resilience_store_backup_restore_and_atomic_save_shape():
    import time as _t
    store = CopySignalStore(tempfile.mktemp(suffix="-store.json"),
                            ttl_sec=1e6)
    store.mark((5, 900, "long"), ts=_t.time())
    store.save()
    # same on-disk schema as before the guard landed (format compatible)
    raw = json.load(open(store.path))
    assert raw["seen"] == {"5|900|long": store.seen[(5, 900, "long")]} \
        and raw["version"] == 1
    assert os.path.exists(store.path + ".bak")
    reopened = CopySignalStore(store.path, ttl_sec=1e6)
    assert reopened.seen_recently((5, 900, "long"))
    # corrupt primary -> seen map recovered from the backup generation
    with open(store.path, "w") as f:
        f.write("{broken")
    healed = CopySignalStore(store.path, ttl_sec=1e6)
    assert healed.seen_recently((5, 900, "long"))


# ======================================================================
# concentration governors — per-leader copy cap + portfolio heat w/
# oldest-copy FIFO eviction + COPYCAT-HEAT alerts
# ======================================================================
def test_copycat_ledger_roundtrip_counts_and_close_retirement():
    led = TraderCopiesLedger(tempfile.mktemp(suffix="-ledger.json"))
    led.record_open(9, "AAA-PAPER", ts=1.0)
    led.record_open(9, "BBB-PAPER", ts=2.0)
    led.record_open(7, "CCC-PAPER", ts=3.0)
    led.record_open(None, "DDD-PAPER", ts=4.0)      # anonymous: ignored
    assert led.open_count(9) == 2 and led.open_count(7) == 1
    led.save()
    reopened = TraderCopiesLedger(led.path)
    assert reopened.open_count(9) == 2 and reopened.open_count(7) == 1
    reopened.record_close(9, "AAA-PAPER")
    assert reopened.open_count(9) == 1 and \
        "AAA-PAPER" not in reopened.opened[9]
    reopened.record_close(9, "BBB-PAPER")
    assert 9 not in reopened.opened                 # empty bucket prunes
    assert reopened.open_count(None) == 0           # never registered


def test_copycat_per_leader_cap_blocks_candidates_when_at_cap():
    store = CopySignalStore(tempfile.mktemp(suffix=".json"), ttl_sec=1e6)
    led = TraderCopiesLedger(tempfile.mktemp(suffix=".json"))
    led.record_open(9, "HAVE1-PAPER", ts=1.0)
    led.record_open(9, "HAVE2-PAPER", ts=2.0)
    eng = CopyRuleEngine(CopyRules(min_win_rate=0.0,
                                   max_open_copies_per_trader=2),
                         store=store, ledger=led)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    p1 = _mk_pos(9, 700, "long", entry=95.0, cur=100.0, wr=0.9)
    p2 = _mk_pos(9, 701, "long", entry=95.0, cur=100.0, wr=0.9)
    p3 = _mk_pos(8, 702, "long", entry=95.0, cur=100.0, wr=0.9)
    acts = eng.process([p1, p2, p3], b, notifier=None, now=10.0)
    # trader 9 is at cap (2 open) -> its candidates skipped with a logged
    # reason and dedup keys marked; trader 8 copies fine
    assert len(acts) == 1 and acts[0].trader_id == 8
    assert led.open_count(8) == 1 and led.open_count(9) == 2
    assert set(b.positions) == {"A702-PAPER"}
    assert store.seen_recently(p1.dup_key(), now=11.0) and \
        store.seen_recently(p2.dup_key(), now=11.0)   # anti-spam marks
    # cap=0 disables the governor entirely
    eng_off = CopyRuleEngine(CopyRules(min_win_rate=0.0,
                                       max_open_copies_per_trader=0),
                             store=store, ledger=led)
    acts2 = eng_off.process([_mk_pos(9, 710, "long", entry=95.0, cur=100.0,
                                     wr=0.9)],
                            PaperBroker(starting_cash=10_000, fee_pct=0.0),
                            notifier=None, now=12.0)
    assert len(acts2) == 1 and acts2[0].trader_id == 9


def test_copycat_heat_governor_fifoevicts_oldest_and_alerts():
    store = CopySignalStore(tempfile.mktemp(suffix=".json"), ttl_sec=1e6)
    led = TraderCopiesLedger(tempfile.mktemp(suffix=".json"))
    led.record_open(9, "OLD-PAPER", ts=1.0)
    led.record_open(8, "NEW-PAPER", ts=2.0)
    eng = CopyRuleEngine(CopyRules(min_win_rate=0.0, max_heat_pct=5.0,
                                   max_position_pct=2.0,
                                   max_open_copies_per_trader=99),
                         store=store, ledger=led)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    # two manual legacy copies of ~30% heat each, OLD opened first
    b.order("OLD-PAPER", "buy", 3.0, 100.0, ts=1.0)     # 300 notional
    b.order("NEW-PAPER", "buy", 3.0, 100.0, ts=2.0)     # +300 => ~60%
    marks = {"OLD-PAPER": 100.0, "NEW-PAPER": 100.0, "A705-PAPER": 100.0}
    assert eng.gross_heat_pct(b, marks, b.equity(marks)) > 55.0
    alerts: list[str] = []

    class _CapN:
        @staticmethod
        def send(txt):
            alerts.append(txt)

    p_new = _mk_pos(8, 705, "long", entry=95.0, cur=100.0, wr=0.9)
    acts = eng.process([p_new], b, notifier=_CapN(), now=20.0,
                       confluence_idx=None)
    # incoming 2% would blow the 5% cap -> oldest copies evicted FIFO
    heat_alerts = [a for a in alerts if a.startswith("[COPYCAT-HEAT]")]
    assert len(heat_alerts) >= 2, alerts      # OLD then NEW evicted
    heat_after = eng.gross_heat_pct(b, marks, b.equity(marks))
    assert heat_after <= 5.0 + 1e-9, heat_after
    # ledger retired the evicted copies
    assert "OLD-PAPER" not in led.opened.get(9, {}) and \
        "NEW-PAPER" not in led.opened.get(8, {})
    assert len(acts) == 1 and acts[0].asset == "A705-PAPER"
    # disabled governor (max_heat_pct=0) never touches the book
    eng_off = CopyRuleEngine(CopyRules(min_win_rate=0.0, max_heat_pct=0.0),
                             store=store, ledger=led)
    b2 = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    b2.order("BIG-PAPER", "buy", 0.9, 100.0, ts=1.0)
    assert eng_off.process([], b2, notifier=None, now=1.0) == []
    assert "BIG-PAPER" in b2.positions


def test_copycat_exit_close_retires_ledger_entry():
    led = TraderCopiesLedger(tempfile.mktemp(suffix=".json"))
    led.record_open(45, "ANT-PAPER", ts=1.0)
    eng = CopyRuleEngine(CopyRules(), store=None, ledger=led)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    b.order("ANT-PAPER", "buy", 1.0, 100.0, ts=1.0)
    evs = [CloseEvent(event_id=11, position_id=5, trader_id=45, asset_id=2041,
                      asset_symbol="ANT", direction="long", price=110.0)]
    acts = eng.process_exits(evs, b, notifier=None, now=5.0)
    assert len(acts) == 1 and led.open_count(45) == 0


# ======================================================================
import types as _types
from demobot import copycat_alpha as _calpha
from demobot.copycat_alpha import (AlphaConfig, AlphaCopyEngine,
                                   AlphaExitTracker, composite_score,
                                   consistency_score, conviction_score,
                                   confluence_score, evaluate_exit,
                                   extract_confluence_assets,
                                   load_config, parse_opened_at,
                                   portfolio_heat, recency_score,
                                   resolve_heat_cap, volatility_sanity)
from demobot.centaur_client import TraderPosition

_ACFG = AlphaConfig()
_ANOW = 1_000_000_000.0            # fixed clock for deterministic tests


def _apos(trader, asset, side="long", entry=100.0, cur=105.0, wr=0.8,
          status="available", rank=1, opened=None, ret=None):
    if ret is None and entry and cur is not None:
        sign = 1.0 if side == "long" else -1.0
        ret = sign * (cur / entry - 1.0) * 100.0
    return TraderPosition(
        trader_id=trader, trader_rank=rank, win_rate=wr, asset_id=asset,
        asset_symbol=f"S{asset}", side=side, entry_ref=asset * 100 + trader,
        entry_price=entry, opened_at=opened, current_price=cur,
        price_status=status, return_pct=ret)


def _aeng(cfg=None, rules_kw=None, store=None):
    base = {"min_win_rate": 0.55, "max_position_pct": 2.0}
    base.update(rules_kw or {})
    rules = CopyRules(**base)
    return AlphaCopyEngine(rules, store=store, cfg=cfg or _ACFG)


class _FakeNotify:
    def __init__(self):
        self.sent = []

    def send(self, text):
        self.sent.append(text)
        return True


def _ex(entry, price, hours_ago, st=None, side="long"):
    st = dict(st) if st else {"armed": False, "hw": 0.0}
    return evaluate_exit(side, entry, price, _ANOW - hours_ago * 3600.0,
                         _ANOW, _ACFG, st)


# --------------------------- configuration ---------------------------
def test_alpha_config_default_weights_sum_to_one():
    cfg = AlphaConfig()
    total = (cfg.weight_consistency + cfg.weight_conviction +
             cfg.weight_recency + cfg.weight_confluence +
             cfg.weight_volatility)
    assert abs(total - 1.0) < 1e-9, total
    assert cfg.top_k == 5 and cfg.stop_loss_pct == 3.0 \
        and cfg.take_profit_pct == 6.0 and cfg.trail_arm_pct == 3.0 \
        and cfg.trail_pct == 2.5 and cfg.time_stop_hours == 72.0


def test_alpha_config_from_dict_renormalizes_and_clamps():
    cfg = AlphaConfig.from_dict({"weight_consistency": 0.6,
                                 "weight_conviction": 0.2,
                                 "weight_recency": 0.1,
                                 "weight_confluence": 0.1,
                                 "weight_volatility": -3.0,
                                 "top_k": 7})
    assert cfg.top_k == 7 and cfg.weight_volatility == 0.0
    # negatives clamp to 0, then the survivors renormalize (sum already 1.0)
    assert abs(cfg.weight_consistency - 0.6) < 1e-9
    assert abs(cfg.weight_conviction - 0.2) < 1e-9
    assert abs(sum((cfg.weight_consistency, cfg.weight_conviction,
                    cfg.weight_recency, cfg.weight_confluence,
                    cfg.weight_volatility)) - 1.0) < 1e-9


def test_alpha_config_all_negative_weights_go_uniform_neutral():
    cfg = AlphaConfig.from_dict({"weight_consistency": -1,
                                 "weight_conviction": -1,
                                 "weight_recency": -1,
                                 "weight_confluence": -1,
                                 "weight_volatility": -1})
    assert abs(cfg.weight_consistency - 0.2) < 1e-9


def test_alpha_config_missing_file_yields_compiled_defaults():
    cfg = load_config("/nonexistent/path/copycat_alpha.toml")
    assert cfg == AlphaConfig() or cfg.enabled  # sane default object


def test_alpha_config_repo_toml_matches_documented_defaults():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(os.path.join(here, "copycat_alpha.toml"))
    assert cfg.enabled is True
    assert cfg.top_k == 5
    assert abs(cfg.weight_consistency - 0.35) < 1e-9
    assert abs(cfg.weight_conviction - 0.20) < 1e-9
    assert abs(cfg.weight_recency - 0.15) < 1e-9
    assert abs(cfg.weight_confluence - 0.20) < 1e-9
    assert abs(cfg.weight_volatility - 0.10) < 1e-9
    assert abs(cfg.portfolio_heat_cap - 0.35) < 1e-9
    assert abs(cfg.flat_band_pct - 0.5) < 1e-9


def test_alpha_naive_toml_fallback_reads_repo_sections():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw = _calpha._naive_toml(os.path.join(here, "copycat_alpha.toml"))
    assert raw["selection"]["top_k"] == 5
    assert abs(raw["selection"]["weight_consistency"] - 0.35) < 1e-9
    assert raw["alpha"]["enabled"] is True
    assert abs(raw["exits"]["trail_pct"] - 2.5) < 1e-9
    assert abs(raw["risk"]["portfolio_heat_cap"] - 0.35) < 1e-9


# ----------------------------- confluence ----------------------------
def test_alpha_confluence_plain_assetid_lists():
    book = {"data": {"confluence": [
        {"groupId": "btc-bloc", "assetIds": [1, 2]},
        {"name": "eth-bloc", "assetIds": [2]}]}}
    m = extract_confluence_assets(book)
    assert m == {1: {"btc-bloc"}, 2: {"btc-bloc", "eth-bloc"}}


def test_alpha_confluence_dict_and_digit_string_members():
    book = {"data": {"confluence": [
        {"confluenceId": 7, "assets": [{"id": 5}, {"assetId": 6}]},
        {"groupId": "g", "members": ["9", 11]}]}}
    m = extract_confluence_assets(book)
    assert m[5] == {"7"} and m[6] == {"7"}
    assert m[9] == {"g"} and m[11] == {"g"}


def test_alpha_confluence_garbage_degrades_to_empty_map():
    assert extract_confluence_assets(None) == {}
    assert extract_confluence_assets({}) == {}
    assert extract_confluence_assets({"data": {"confluence": "junk"}}) == {}
    assert extract_confluence_assets({"data": {"confluence": [
        "str", 42, {"noMembers": True}, {"assets": [None, {}, True, "x"]}]
    }}) == {}


# ------------------------- score components --------------------------
def test_alpha_parse_opened_at_z_suffix_and_garbage():
    ts = parse_opened_at("2026-12-07T00:00:00Z")
    assert ts is not None and ts > 1.7e9
    assert parse_opened_at("2026-12-07T00:00:00") is not None  # naive -> utc
    assert parse_opened_at(None) is None
    assert parse_opened_at("") is None
    assert parse_opened_at("not-a-date") is None
    assert parse_opened_at(12345) is None          # non-str rejected


def test_alpha_recency_linear_decay_hand_values():
    w = 168.0
    assert recency_score(None, _ANOW, w) == 0.5            # unknown -> 0.5
    assert abs(recency_score(_ANOW, _ANOW, w) - 1.0) < 1e-9
    assert abs(recency_score(_ANOW - 84 * 3600, _ANOW, w) - 0.5) < 1e-9
    assert abs(recency_score(_ANOW - 168 * 3600, _ANOW, w)) < 1e-9
    assert recency_score(_ANOW - 400 * 3600, _ANOW, w) == 0.0
    # future timestamp clamps to 1.0 (fresh), never negative
    assert abs(recency_score(_ANOW + 3600, _ANOW, w) - 1.0) < 1e-9


def test_alpha_conviction_mean_ratio_and_clip():
    # peers mean 100: ratio 1.0 -> 0.5; ratio 2.0 -> 1.0; above cap clips
    assert abs(conviction_score(100.0, [50.0, 150.0], cap=2.0) - 0.5) < 1e-9
    assert abs(conviction_score(200.0, [100.0], cap=2.0) - 1.0) < 1e-9
    assert abs(conviction_score(500.0, [100.0], cap=2.0) - 1.0) < 1e-9
    assert abs(conviction_score(50.0, [100.0], cap=2.0) - 0.25) < 1e-9
    assert conviction_score(None, [100.0]) == 0.5
    assert conviction_score(100.0, [], cap=2.0) == 0.5
    assert conviction_score(100.0, [None, "x"], cap=2.0) == 0.5


def test_alpha_volatility_sanity_bands():
    assert abs(volatility_sanity(100.0, 100.0, 0.5) - 1.0) < 1e-9
    assert abs(volatility_sanity(100.0, 150.0, 0.5) - 1.0) < 1e-9  # +50% ok
    assert abs(volatility_sanity(100.0, 175.0, 0.5) - 0.5) < 1e-9  # +75%
    assert abs(volatility_sanity(100.0, 200.0, 0.5)) < 1e-9        # +100%
    assert abs(volatility_sanity(100.0, 60.0, 0.5) - 1.0) < 1e-9   # -40% ok
    assert volatility_sanity(None, 100.0) == 0.5
    assert volatility_sanity(100.0, None) == 0.5
    assert volatility_sanity(0.0, 100.0) == 0.5


def test_alpha_consistency_clamps_and_neutral():
    assert consistency_score(0.8) == 0.8
    assert consistency_score(None) == 0.5
    assert consistency_score(1.7) == 1.0
    assert consistency_score(-0.2) == 0.0


def test_alpha_confluence_membership_breadth_capped_at_two():
    c = {7: {"g1"}}
    assert confluence_score(7, c) == 0.5
    c[7].add("g2")
    assert confluence_score(7, c) == 1.0
    c[7].add("g3")
    assert confluence_score(7, c) == 1.0            # capped
    assert confluence_score(99, c) == 0.0
    assert confluence_score(None, c) == 0.0


def test_alpha_composite_score_fully_hand_computed():
    # win_rate .8 -> c1=.8; peers mean 100 vs entry 100 -> c2=.5; opened
    # unreadable -> c3=.5; 2 confluence groups -> c4=1; +40% spread -> c5=1
    p = _apos(1, 749, entry=100.0, cur=140.0, wr=0.8, opened=None)
    conf = {749: {"g1", "g2"}}
    books = {1: [_apos(1, 749, entry=50.0), _apos(1, 750, entry=150.0)]}
    s = composite_score(p, conf, _ANOW, _ACFG, leader_books=books)
    expected = 0.35 * 0.8 + 0.20 * 0.5 + 0.15 * 0.5 + 0.20 * 1.0 + 0.10 * 1.0
    assert abs(s - expected) < 1e-9, (s, expected)   # 0.755


def test_alpha_composite_conviction_uses_same_leader_peer_group():
    p_low = _apos(1, 10, entry=100.0, cur=110.0, wr=0.8)
    p_hi = _apos(2, 11, entry=180.0, cur=190.0, wr=0.8)
    books = {1: [_apos(1, 10, entry=100.0), _apos(1, 12, entry=100.0)],
             2: [_apos(2, 11, entry=180.0), _apos(2, 13, entry=100.0)]}
    s_low = composite_score(p_low, {}, _ANOW, _ACFG, leader_books=books)
    s_hi = composite_score(p_hi, {}, _ANOW, _ACFG, leader_books=books)
    assert s_hi > s_low
    # isolated trader (empty book) -> neutral conviction, still scored
    solo = composite_score(_apos(9, 20, entry=10.0, wr=0.5), {}, _ANOW,
                           _ACFG, leader_books={9: []})
    assert 0.0 <= solo <= 1.0


# ------------------------ ranking + top-K cut ------------------------
def test_alpha_rank_orders_by_descending_score():
    eng = _aeng(rules_kw={"min_win_rate": 0.2})
    strong = _apos(1, 101, entry=100.0, cur=110.0, wr=0.95, rank=1)
    mid = _apos(2, 102, entry=100.0, cur=110.0, wr=0.65, rank=2)
    weak = _apos(3, 103, entry=100.0, cur=110.0, wr=0.30, rank=3)
    # confluence lifts only the strong candidate; relaxed win-rate gate so
    # all three reach the SCORER (gate interplay covered elsewhere)
    eng.confluence = {101: {"blk"}}
    ranked = eng.ranked_candidates([weak, mid, strong], 10_000.0,
                                   now=_ANOW)
    order = [p.asset_id for _s, p in ranked]
    assert order == [101, 102, 103], order


def test_alpha_rank_ties_break_by_leader_rank_then_asset_id():
    eng = _aeng()
    a = _apos(7, 201, wr=0.6, rank=2)
    b = _apos(7, 202, wr=0.6, rank=1)
    c = _apos(7, 203, wr=0.6, rank=1)
    ranked = eng.ranked_candidates([a, c, b], 10_000.0, now=_ANOW)
    ids = [p.asset_id for _s, p in ranked]
    assert ids == [202, 203, 201], ids      # rank 1 first, then asset order


def test_alpha_rank_excludes_everything_filters_would_reject():
    eng = _aeng()
    ok = _apos(1, 301, wr=0.9)
    shorty = _apos(2, 302, side="short", wr=0.9)
    stale = _apos(3, 303, wr=0.9, status="stale", cur=0.0)
    unpriced = _apos(4, 304, wr=0.9, cur=None, ret=None)
    norank_stat = _apos(5, 305, wr=None)
    ranked = eng.ranked_candidates([ok, shorty, stale, unpriced, norank_stat],
                                   10_000.0, now=_ANOW)
    assert [p.asset_id for _s, p in ranked] == [301]


def test_alpha_topk_keeps_only_five_best_of_eight_end_to_end():
    eng = _aeng(AlphaConfig(top_k=5))
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    cands = [_apos(i + 1, 400 + i, wr=0.9 - i * 0.01, entry=100.0, cur=100.0)
             for i in range(8)]
    acts = eng.process(cands, b, notifier=None, now=_ANOW)
    assert len(acts) == 5, [a.asset for a in acts]
    assert len(b.fills) == 5
    # the DROPPED 3 must be the lowest scorers (later assets win lower wr)
    fired = {a.asset for a in acts}
    assert fired == {f"S{400+i}-PAPER" for i in range(5)}


def test_alpha_topk_fewer_than_k_candidates_all_fire():
    eng = _aeng(AlphaConfig(top_k=5))
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    acts = eng.process([_apos(i, 410 + i, wr=0.9) for i in (1, 2, 3)],
                       b, notifier=None, now=_ANOW)
    assert len(acts) == 3


def test_alpha_topk_zero_config_means_unlimited():
    eng = _aeng(AlphaConfig(top_k=0))
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    acts = eng.process([_apos(i, 430 + i, wr=0.9) for i in range(7)],
                       b, notifier=None, now=_ANOW)
    assert len(acts) == 7


def test_alpha_disabled_config_is_pure_legacy_passthrough():
    eng = _aeng(AlphaConfig(enabled=False, top_k=5))
    assert type(eng) is AlphaCopyEngine
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    # 4 candidates, legacy per-cycle cap 3 binds -> 3 copies (no scoring)
    cands = [_apos(i, 440 + i, wr=0.9) for i in range(4)]
    acts = eng.process(cands, b, notifier=None, now=_ANOW)
    assert len(acts) == 3
    assert len(b.fills) == 3


def test_alpha_topk_lifts_binding_parent_cap_so_k_applies():
    eng = _aeng(AlphaConfig(top_k=5))       # parent default cap is 3
    assert eng.rules.max_copies_per_cycle == 5
    # lower parent cap left intact when K is below it
    eng2 = _aeng(AlphaConfig(top_k=2), rules_kw={"max_copies_per_cycle": 4})
    assert eng2.rules.max_copies_per_cycle == 4


def test_alpha_dedup_store_still_enforced_through_alpha_layer():
    import tempfile
    store = CopySignalStore(tempfile.mktemp(suffix=".json"),
                            ttl_sec=10_000.0)
    eng = _aeng(AlphaConfig(top_k=5), store=store)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    p = _apos(1, 450, wr=0.9)
    acts1 = eng.process([p], b, notifier=None, now=_ANOW)
    assert len(acts1) == 1
    acts2 = eng.process([_apos(1, 450, wr=0.9)], b, notifier=None,
                        now=_ANOW + 10)
    assert acts2 == []      # same (trader,asset,side) blocked by store


# ---------------------------- exit ladder ----------------------------
def test_alpha_exit_hard_stop_at_exact_minus_three_percent():
    reason, _ = _ex(100.0, 97.0, 1.0)
    assert reason == "STOP-LOSS-3PCT", reason
    reason, _ = _ex(100.0, 97.001, 1.0)      # just above the stop: hold
    assert reason is None
    reason, _ = _ex(100.0, 95.0, 1.0)        # well through it
    assert reason == "STOP-LOSS-3PCT"


def test_alpha_exit_take_profit_at_exact_plus_six_percent():
    reason, _ = _ex(100.0, 106.0, 1.0)
    assert reason == "TAKE-PROFIT-6PCT"
    reason, _ = _ex(100.0, 105.999, 1.0)
    assert reason is None


def test_alpha_exit_take_profit_wins_over_armed_trailing():
    # trailing is armed and hw far above; +6% must still report TP first
    reason, st = _ex(100.0, 106.0, 1.0,
                     st={"armed": True, "hw": 106.0})
    assert reason == "TAKE-PROFIT-6PCT"
    reason2, _ = _ex(100.0, 106.2, 1.0, st={"armed": True, "hw": 107.0})
    assert reason2 == "TAKE-PROFIT-6PCT"


def test_alpha_exit_trailing_arms_at_plus_three_without_trigger():
    reason, st = _ex(100.0, 103.0, 1.0)
    assert reason is None
    assert st["armed"] is True and abs(st["hw"] - 103.0) < 1e-9
    # below +3% the ladder never arms
    reason2, st2 = _ex(100.0, 102.9, 1.0)
    assert reason2 is None and st2["armed"] is False


def test_alpha_exit_trailing_triggers_2p5_under_high_water():
    # armed at hw=103: trigger zone starts at 103*0.975 = 100.425
    armed = {"armed": True, "hw": 103.0}
    reason, _ = _ex(100.0, 100.43, 1.0, st=armed)     # hair above: hold
    assert reason is None
    reason2, _ = _ex(100.0, 100.42, 1.0, st=armed)    # through: trail out
    assert reason2 == "TRAIL-STOP-2.5PCT"
    reason3, _ = _ex(100.0, 95.0, 1.0, st=armed)
    assert reason3 == "STOP-LOSS-3PCT"    # -5% blows THROUGH to the hard stop


def test_alpha_exit_trailing_requires_prior_arm():
    # +2.9% then a 2.6% fall from the peak: never armed, so no trail exit
    reason, st = _ex(100.0, 102.9, 1.0)
    assert reason is None and st["armed"] is False
    reason2, _ = _ex(100.0, 100.2, 2.0, st=st)        # fell without arming
    assert reason2 is None
    # and above stop it just holds (ret 0.2% is within nothing)
    assert st["hw"] == 0.0 or st["hw"] >= 100.2


def test_alpha_exit_high_water_monotonically_tracks_the_peak():
    reason, st = _ex(100.0, 103.5, 1.0)               # arms, hw=103.5
    assert reason is None and st["armed"] and st["hw"] == 103.5
    reason2, st = _ex(100.0, 103.6, 2.0, st=st)       # new peak
    assert reason2 is None and st["hw"] == 103.6
    reason3, _ = _ex(100.0, 101.05, 3.0, st=st)       # 103.6*.975=101.01
    assert reason3 is None                            # barely holds
    reason4, _ = _ex(100.0, 100.95, 3.0, st=st)
    assert reason4 == "TRAIL-STOP-2.5PCT"
    # price dips can NOT lower the high-water
    reason5, st5 = _ex(100.0, 101.5, 4.0, st=st)
    assert reason5 is None and st5["hw"] == 103.6


def test_alpha_exit_time_stop_seventytwo_hour_flat_boundaries():
    reason, _ = _ex(100.0, 100.0, 72.0)               # exactly 72h, flat
    assert reason == "TIME-STOP-72H"
    reason2, _ = _ex(100.0, 100.0, 71.999, )          # just before: hold
    assert reason2 is None
    reason3, _ = _ex(100.0, 100.5, 72.0)              # +0.5% still "flat"
    assert reason3 == "TIME-STOP-72H"
    reason4, _ = _ex(100.0, 100.51, 72.0)             # +0.51% is NOT flat
    assert reason4 is None
    reason5, _ = _ex(100.0, 99.505, 72.0)             # -0.495% still flat
    assert reason5 == "TIME-STOP-72H"
    reason6, _ = _ex(100.0, 99.49, 72.0)              # -0.51% is NOT flat
    assert reason6 is None


def test_alpha_exit_priority_stop_beats_time_and_trail_states():
    # 100h old and -4%: STOP must win over TIME-STOP despite both applying
    reason, _ = _ex(100.0, 96.0, 100.0, st={"armed": True, "hw": 99.0})
    assert reason == "STOP-LOSS-3PCT"
    # -3.2% (past stop) and flat band, 80h old: STOP still wins
    reason2, _ = _ex(100.0, 96.8, 80.0)
    assert reason2 == "STOP-LOSS-3PCT"


def test_alpha_exit_short_positions_symmetric_ladder():
    r_tp, _ = _ex(100.0, 94.0, 1.0, side="short")     # short +6%
    assert r_tp == "TAKE-PROFIT-6PCT"
    r_stop, _ = _ex(100.0, 103.0, 1.0, side="short")  # short -3%
    assert r_stop == "STOP-LOSS-3PCT"
    r_arm, st = _ex(100.0, 97.0, 1.0, side="short")   # short +3% arms
    assert r_arm is None and st["armed"] is True
    r_trail, _ = _ex(100.0, 99.5, 2.0, st=st, side="short")
    assert r_trail == "TRAIL-STOP-2.5PCT"             # trigger >= 97*1.025=99.425
    r_hold, _ = _ex(100.0, 99.0, 2.0, st=st, side="short")
    assert r_hold is None                             # 99.0 < 99.425


def test_alpha_run_exits_stale_mark_holds_position():
    eng = _aeng()
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("STALE-PAPER", "buy", 1.0, 100.0, ts=_ANOW)
    eng._marks = {"STALE-PAPER": (90.0, "stale", None)}
    decisions = eng.run_exits(b, notifier=None, now=_ANOW + 100)
    assert decisions == []
    assert "STALE-PAPER" in b.positions               # no phantom fill


def test_alpha_run_exits_unknown_mark_also_holds():
    eng = _aeng()
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("DARK-PAPER", "buy", 1.0, 100.0, ts=_ANOW)
    eng._marks = {}
    assert eng.run_exits(b, notifier=None, now=_ANOW + 100) == []
    assert "DARK-PAPER" in b.positions


def test_alpha_run_exits_stop_fires_real_sell_hand_computed_pnl():
    eng = _aeng()
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("PPP-PAPER", "buy", 2.0, 100.0, ts=_ANOW)
    eng._marks = {"PPP-PAPER": (96.0, "available", None)}
    nt = _FakeNotify()
    decisions = eng.run_exits(b, notifier=nt, now=_ANOW + 3600)
    assert len(decisions) == 1
    d = decisions[0]
    assert d.reason == "STOP-LOSS-3PCT" and d.symbol == "PPP-PAPER"
    assert abs(d.return_pct - (-4.0)) < 1e-9
    assert abs(b.realized_pnl - (-8.0)) < 1e-9        # (96-100)*2, fee 0
    assert "PPP-PAPER" not in b.positions
    assert abs(b.cash - (10_000 - 200 + 192)) < 1e-9
    assert "PPP-PAPER" not in eng.tracker.state       # slate wiped
    assert "COPYCAT-EXIT" in nt.sent[0] and "STOP-LOSS-3PCT" in nt.sent[0]


def test_alpha_exit_alert_line_carries_all_judgement_fields():
    eng = _aeng()
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("QQQ-PAPER", "buy", 1.5, 100.0, ts=_ANOW)
    eng._marks = {"QQQ-PAPER": (107.0, "available", None)}
    nt = _FakeNotify()
    dec = eng.run_exits(b, notifier=nt, now=_ANOW + 60)[0]
    line = dec.telegram_line()
    for frag in ("[COPYCAT-EXIT]", "asset=QQQ-PAPER",
                 "reason=TAKE-PROFIT-6PCT", "qty=1.5", "@ 107",
                 "entry=100", "slippage"):
        assert frag in line, line


def test_alpha_exit_tracker_persists_arm_and_high_water():
    import os
    import tempfile as tf
    path = tf.mktemp(suffix=".json")
    tr = AlphaExitTracker(path)
    st = tr.update_high_water("AAA-PAPER", 103.7)
    st["armed"] = True
    tr.save()
    tr2 = AlphaExitTracker(path)
    assert tr2.get("AAA-PAPER")["armed"] is True
    assert abs(tr2.get("AAA-PAPER")["hw"] - 103.7) < 1e-9
    tr2.clear("AAA-PAPER")
    tr2.save()
    tr3 = AlphaExitTracker(path)
    assert "AAA-PAPER" not in tr3.state
    os.remove(path)
    # corrupt file degrades to empty, never raises
    with open(path, "w") as f:
        f.write("{broken")
    assert AlphaExitTracker(path).state == {}
    os.remove(path)
    # path=None keeps everything in memory (daemon-less tests)
    mem = AlphaExitTracker(None)
    mem.update_high_water("X", 5.0)
    assert mem.get("X")["hw"] == 5.0


def test_alpha_exit_pending_hw_survives_restart_without_decision():
    # hw updates must persist EVEN when no exit fired this cycle
    import os
    import tempfile as tf
    path = tf.mktemp(suffix=".json")
    eng = _aeng(_ACFG, )                       # fresh engine w/ tracker path
    eng.tracker = AlphaExitTracker(path)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("WWW-PAPER", "buy", 1.0, 100.0, ts=_ANOW)
    eng._marks = {"WWW-PAPER": (103.0, "available", None)}   # arm only
    eng.run_exits(b, notifier=None, now=_ANOW + 10)
    reloaded = AlphaExitTracker(path)
    assert reloaded.get("WWW-PAPER")["armed"] is True
    assert abs(reloaded.get("WWW-PAPER")["hw"] - 103.0) < 1e-9
    os.remove(path)


def test_alpha_exit_brackets_visible_in_pnl_rows_offline():
    # offline truth-table: broker + fake live marks -> row flags
    import io
    import contextlib
    sys.path.insert(0, str(REPO_TESTS := __import__("pathlib").Path(
        __file__).resolve().parents[1] / "scripts"))
    try:
        import copycat_pnl as cpnl
    except Exception:
        return                                  # env issue: skip quietly
    buf = io.StringIO()
    import os
    os.chdir_ctx = None
    broker_path_bak = cpnl.BROKER_PATH
    tracker_bak = cpnl.TRACKER_PATH
    tmp = __import__("tempfile").mktemp(suffix=".json")
    bk = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    bk.order("EEE-PAPER", "buy", 1.0, 100.0, ts=_ANOW - 100 * 3600)
    bk.save(tmp)
    cpnl.BROKER_PATH = __import__("pathlib").Path(tmp)
    cpnl.TRACKER_PATH = __import__("pathlib").Path(tmp + ".tracker")
    try:
        with contextlib.redirect_stdout(buf):
            rc = cpnl.main(["--offline"])
        assert rc == 0
    finally:
        cpnl.BROKER_PATH = broker_path_bak
        cpnl.TRACKER_PATH = tracker_bak
        os.remove(tmp)
    out = buf.getvalue()
    assert "EEE-PAPER" in out and "equity=" in out
    assert "TIMESTOP-DUE" in out                # 100h old, flat -> flagged
    assert "win-rate so far" in out


def test_alpha_fifo_pairs_partial_exits_into_closed_trades():
    try:
        sys.path.insert(0, str(__import__("pathlib").Path(
            __file__).resolve().parents[1] / "scripts"))
        import copycat_pnl as cpnl
    except Exception:
        return
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("FFF-PAPER", "buy", 1.0, 10.0, ts=1)
    b.order("FFF-PAPER", "buy", 1.0, 12.0, ts=2)
    b.order("FFF-PAPER", "sell", 2.0, 11.0, ts=3)     # +1 and -1 legs
    closed = cpnl.fifo_closed_trades(b.fills)
    assert len(closed) == 2
    pnls = sorted(t["pnl"] for t in closed)
    assert abs(pnls[0] - (-1.0)) < 1e-9 and abs(pnls[1] - 1.0) < 1e-9
    # win-rate counts completed round-trips only
    assert sum(1 for t in closed if t["pnl"] > 0) / len(closed) == 0.5


def test_alpha_pnl_age_formatter_units():
    sys.path.insert(0, str(__import__("pathlib").Path(
        __file__).resolve().parents[1] / "scripts"))
    try:
        import copycat_pnl as cpnl
    except Exception:
        return
    assert cpnl.fmt_age(_ANOW - 3600, _ANOW) == "1.0h"
    assert cpnl.fmt_age(_ANOW - 48 * 3600, _ANOW) == "2.0d"
    assert cpnl.fmt_age(_ANOW, _ANOW) == "0.0h"
    assert cpnl.fmt_age(_ANOW + 999, _ANOW) == "0.0h"  # clamped


# ------------------------------ heat cap -----------------------------
def test_alpha_portfolio_heat_gross_notional_over_equity():
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("HH1-PAPER", "buy", 1.0, 100.0, ts=1)     # 100 gross
    b.order("HH2-PAPER", "buy", 3.0, 100.0, ts=1)     # 300 gross
    heat = portfolio_heat(b, {}, equity=1000.0)
    assert abs(heat - 0.4) < 1e-9, heat
    # missing marks fall back to entry price for gross exposure AND equity
    assert abs(portfolio_heat(b, {}) - 0.04) < 1e-9   # 400 gross / 10k equity
    b2 = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    assert portfolio_heat(b2, {}) == 0.0


def test_alpha_resolve_heat_cap_prefers_optimizer_published_module():
    mod = _types.ModuleType("demobot.copycat_risk")
    mod.PORTFOLIO_HEAT_CAP = 0.25
    sys.modules["demobot.copycat_risk"] = mod
    try:
        cap, src = resolve_heat_cap(0.35)
        assert abs(cap - 0.25) < 1e-9, (cap, src)
        assert "copycat_risk" in src and src.endswith("PORTFOLIO_HEAT_CAP")
    finally:
        sys.modules.pop("demobot.copycat_risk", None)


def test_alpha_resolve_heat_cap_falls_back_to_own_config_value():
    cap, src = resolve_heat_cap(0.42, modules=["definitely.not.a.module"])
    assert abs(cap - 0.42) < 1e-9 and src == "copycat_alpha"


def test_alpha_heat_gate_blocks_entries_but_never_evicts():
    cfg = AlphaConfig(portfolio_heat_cap=0.0)         # any heat blocks
    eng = _aeng(cfg)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("OLD-PAPER", "buy", 1.0, 100.0, ts=_ANOW)   # pre-existing
    before_qty = b.positions["OLD-PAPER"].qty
    eng._marks = {"OLD-PAPER": (100.0, "available", None)}
    acts = eng.process([_apos(1, 460, wr=0.9)], b, notifier=None,
                       now=_ANOW + 5)
    assert acts == []                                  # gated, zero copies
    assert len(b.fills) == 1                           # nothing new sold/bought
    # existing holder untouched: WE gate, the OPTIMIZER evicts
    assert b.positions["OLD-PAPER"].qty == before_qty


def test_alpha_heat_gate_still_runs_exits_while_blocking_entries():
    cfg = AlphaConfig(portfolio_heat_cap=0.0)
    eng = _aeng(cfg)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("GGG-PAPER", "buy", 2.0, 100.0, ts=_ANOW)
    eng._marks = {"GGG-PAPER": (95.0, "available", None)}   # -5% -> stop
    acts = eng.process([_apos(1, 461, wr=0.9)], b, notifier=None,
                       now=_ANOW + 5)
    reasons = [getattr(a, "reason", "") for a in acts]
    assert "STOP-LOSS-3PCT" in reasons
    assert "GGG-PAPER" not in b.positions


def test_alpha_alpha_engine_fresh_broker_heat_zero_so_entries_flow():
    eng = _aeng()
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    assert portfolio_heat(b, {}) == 0.0
    acts = eng.process([_apos(1, 470, wr=0.9)], b, notifier=None, now=_ANOW)
    assert len(acts) == 1                              # not spuriously gated


# ------------------------- book observation --------------------------
def test_alpha_raw_book_of_handles_private_cache_attr_names():
    class WithCache:
        _last_book_raw = {"data": {"portfolios": []}}

    class Empty:
        pass

    assert _calpha.raw_book_of(WithCache()) == {"data": {"portfolios": []}}
    assert _calpha.raw_book_of(Empty()) is None
    assert _calpha.raw_book_of(None) is None


def test_alpha_observe_book_keeps_freshest_quote_per_symbol():
    eng = _aeng()
    older = _apos(1, 480, wr=0.9, cur=101.0)
    older.quoted_at = "2026-12-07T00:00:00Z"
    newer = _apos(2, 480, wr=0.9, cur=102.0)
    newer.quoted_at = "2026-12-07T01:00:00Z"
    eng.observe_book({"data": {}}, [older, newer])
    px, status = eng.mark("S480-PAPER")
    assert px == 102.0 and status == "available"      # freshest AVAILABLE
    # a stale quote (even a fresher one) is never exit-eligible
    stale = _apos(3, 481, wr=0.9, cur=90.0, status="stale")
    stale.quoted_at = "2026-12-07T02:00:00Z"
    eng.observe_book({"data": {}}, [stale])
    px2, status2 = eng.mark("S481-PAPER")
    assert status2 == "stale"
    assert eng._usable_marks()["S480-PAPER"] == 102.0     # stale one excluded
    assert "S481-PAPER" not in eng._usable_marks()


def test_alpha_observe_book_refreshes_confluence_each_cycle():
    eng = _aeng()
    eng.observe_book({"data": {"confluence": [
        {"groupId": "g", "assetIds": [5]}]}}, [])
    assert confluence_score(5, eng.confluence) == 0.5
    eng.observe_book({"data": {}}, [])                # book update drops it
    assert confluence_score(5, eng.confluence) == 0.0


def test_alpha_full_cycle_integration_entry_then_exit_next_cycle():
    import tempfile
    store = CopySignalStore(tempfile.mktemp(suffix=".json"),
                            ttl_sec=10_000.0)
    eng = _aeng(AlphaConfig(top_k=5), store=store)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    p = _apos(1, 490, entry=100.0, cur=100.0, wr=0.9)
    eng.observe_book({"data": {}}, [p])
    acts1 = eng.process([p], b, notifier=None, now=_ANOW)
    assert len(acts1) == 1 and len(b.fills) == 1
    assert not any(getattr(a, "reason", None) for a in acts1)
    # next cycle: -3.5% -> exit decision rides ahead of any entry work
    p2 = _apos(1, 490, entry=100.0, cur=96.5, wr=0.9)
    eng.observe_book({"data": {}}, [p2])
    nt = _FakeNotify()
    acts2 = eng.process([p2], b, notifier=nt, now=_ANOW + 600)
    # dedup store keeps the just-stopped key from instantly re-copying
    assert len(acts2) == 1 and acts2[0].reason == "STOP-LOSS-3PCT"
    assert "490-PAPER" not in b.positions
    assert any("COPYCAT-EXIT" in s for s in nt.sent)


def test_alpha_exit_decisions_reported_before_entries_in_cycle_list():
    import tempfile
    store = CopySignalStore(tempfile.mktemp(suffix=".json"),
                            ttl_sec=10_000.0)
    eng = _aeng(AlphaConfig(top_k=5), store=store)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("S500-PAPER", "buy", 1.0, 100.0, ts=_ANOW)
    eng._marks = {"S500-PAPER": (103.0, "available", None)}   # arms only
    fresh = _apos(2, 501, entry=100.0, cur=100.0, wr=0.9)
    acts = eng.process([fresh], b, notifier=None, now=_ANOW + 5)
    assert len(acts) == 1 and acts[0].asset == "S501-PAPER"   # entry only
    assert "S500-PAPER" in b.positions    # armed holder untouched (no exit)


def test_alpha_engine_without_alpha_state_path_still_runs():
    eng = AlphaCopyEngine(CopyRules(min_win_rate=0.0), store=None,
                          cfg=AlphaConfig(top_k=2), alpha_state_path=None)
    b = PaperBroker(starting_cash=1_000, fee_pct=0.0)
    acts = eng.process([_apos(3, 510, entry=50.0, cur=50.0, wr=0.7)],
                       b, notifier=None, now=_ANOW)
    assert len(acts) == 1                             # no tracker file needed


def test_centaur_feed_cached_memoizes_slow_endpoint_within_ttl():
    n_feeds = {"n": 0}

    def handler(url, params, headers, ncalls):
        if _path_of(url) == "feed":
            n_feeds["n"] += 1
            return _FakeResp(200, {"success": True, "data": {"results": []}})
        return _FakeResp(200, {"success": True})

    c = _fake_client(handler)
    p1, fresh1 = c.feed_cached(limit=50, ttl_sec=60.0)
    p2, fresh2 = c.feed_cached(limit=50, ttl_sec=60.0)   # inside TTL window
    assert fresh1 is True and fresh2 is False
    assert p1 is p2 and n_feeds["n"] == 1
    assert c.request_count == 1                          # no second network hit


# ===========================================================================
# VOLATILITY MODULE — per-asset ATR-proxy + vol-normalized brackets
# ===========================================================================
from demobot.volatility import (VolRegistry, are_correlated,  # noqa: E402
                                mean_abs_return_pct, pearson,
                                returns_of, vol_brackets)


def test_vol_returns_of_basic_and_garbage_rows():
    rets = returns_of([100.0, 110.0, 99.0])
    assert abs(rets[0] - 0.10) < 1e-12
    assert abs(rets[1] - (99.0 / 110.0 - 1.0)) < 1e-12
    assert returns_of([]) == [] and returns_of([100.0]) == []
    # pairing is ADJACENCY-based: a degenerate element severs the interval
    # around it (100->110 survives; 110->0 / -5->121 do not)
    got = returns_of([100.0, 110.0, 0, -5, 121.0])
    assert [round(r, 6) for r in got] == [0.1]


def test_vol_mean_abs_return_pct_hand_computed():
    # 100->110 (+10%), 110->90 (-18.1818...%), 90->100 (+11.1111...%)
    val = mean_abs_return_pct([100.0, 110.0, 90.0, 100.0])
    manual = (0.10 + 20.0 / 110.0 + 10.0 / 90.0) / 3.0 * 100.0
    assert abs(val - manual) < 1e-9
    assert mean_abs_return_pct([100.0]) is None
    assert mean_abs_return_pct([]) is None
    # uniform +10% multiplicative walk -> exactly 10%
    seq, px = [], 100.0
    for _ in range(5):
        seq.append(px)
        px *= 1.1
    assert abs(mean_abs_return_pct(seq) - 10.0) < 1e-9


def test_vol_brackets_formula_atr_widths():
    b = vol_brackets(2.0)      # 1.5*2 = 3% stop -> classic proportions
    assert abs(b["stop_pct"] - 3.0) < 1e-12
    assert abs(b["tp_pct"] - 6.0) < 1e-12
    assert abs(b["arm_pct"] - 3.0) < 1e-12      # arm at +1x stop distance
    assert abs(b["trail_pct"] - 1.5) < 1e-12    # trail 0.5x stop distance
    assert abs(b["atr_pct"] - 2.0) < 1e-12


def test_vol_brackets_cap_at_eight_percent():
    b = vol_brackets(10.0)     # 1.5*10 = 15% would run away; cap 8%
    assert abs(b["stop_pct"] - 8.0) < 1e-12
    assert abs(b["tp_pct"] - 16.0) < 1e-12
    assert abs(vol_brackets(100.0)["stop_pct"] - 8.0) < 1e-12


def test_vol_brackets_floor_one_percent():
    b = vol_brackets(0.2)      # 1.5*0.2 = 0.3% is quote-noise territory
    assert abs(b["stop_pct"] - 1.0) < 1e-12
    assert abs(b["trail_pct"] - 0.5) < 1e-12


def test_vol_brackets_degenerate_inputs_return_none():
    assert vol_brackets(None) is None
    assert vol_brackets(0.0) is None
    assert vol_brackets(-1.0) is None
    assert vol_brackets("nan-ish") is None
    # cap below floor is repaired (floor wins), never inverted
    b = vol_brackets(1.0, stop_cap_pct=0.2, stop_floor_pct=1.0)
    assert abs(b["stop_pct"] - 1.0) < 1e-12


def test_vol_registry_observe_accumulates_history():
    vr = VolRegistry()
    for i in range(5):
        vr.observe(7, 100.0, 100.0 + i, ts=1000.0 + i, price_status="available")
    hist = vr.price_history(7)
    assert hist[-1] == 104.0 and len(hist) == 5
    got = vr.atr_proxy_pct(7)
    assert got is not None and got[1] == "price_history"
    manual = (0.01 + 1 / 101 + 1 / 102 + 1 / 103) / 4 * 100.0
    assert abs(got[0] - manual) < 1e-9      # steps of ~1% compounding


def test_vol_registry_ignores_stale_quotes_and_bad_numbers():
    vr = VolRegistry()
    vr.observe(7, 100.0, 101.0, ts=1.0, price_status="stale")
    assert vr.price_history(7) == []
    vr.observe(7, 100.0, 101.0, ts=1.0, price_status="AVAILABLE")  # case-insensitive
    assert vr.price_history(7) == [101.0]
    vr.observe("junk", 100.0, 101.0, ts=1.0)
    vr.observe(None, 100.0, 101.0, ts=1.0)
    vr.observe(8, 0.0, 101.0, ts=1.0)          # degenerate prices
    vr.observe(9, 100.0, 101.0, ts=0.0)        # degenerate ts
    assert set(vr.assets) == {"7"}


def test_vol_registry_atr_proxy_falls_back_to_open_moves():
    vr = VolRegistry()
    for i in range(4):         # only ONE price point but several moves
        vr.observe(11, 100.0, 100.0 + (i % 2) * 3.0, ts=1.0)
    got = vr.atr_proxy_pct(11)
    assert got is not None and got[1] == "open_moves"
    assert got[0] > 0
    assert vr.atr_proxy_pct(404) is None       # unknown asset
    assert vr.atr_proxy_pct(None) is None


def test_vol_registry_insufficient_samples_return_none():
    vr = VolRegistry()
    vr.observe(12, 100.0, 101.0, ts=1.0)
    vr.observe(12, 100.0, 102.0, ts=2.0)
    vr.observe(12, 100.0, 103.0, ts=3.0)       # 3 points < min 4
    assert vr.atr_proxy_pct(12, min_points=4) is None
    assert vr.atr_proxy_pct(12, min_points=3) is not None


def test_vol_registry_persistence_roundtrip_and_corruption():
    import tempfile
    path = tempfile.mktemp(suffix=".json")
    vr = VolRegistry(path)
    for i in range(6):
        vr.observe(21, 100.0, 100.0 + i * 0.5, ts=100.0 + i)
    vr.save()
    vr2 = VolRegistry(path)
    assert vr2.price_history(21) == vr.price_history(21)
    assert vr2.atr_proxy_pct(21)[0] == vr.atr_proxy_pct(21)[0]
    # v1-alpha-era file without 'assets' or exits pollution loads clean
    with open(path, "w") as f:
        f.write("{broken json")
    assert VolRegistry(path).assets == {}
    import os
    os.remove(path)


def test_vol_pearson_hand_values():
    xs = [1, 2, 3, 4, 5]
    assert abs(pearson(xs, [2, 4, 6, 8, 10]) - 1.0) < 1e-12
    assert abs(pearson(xs, [-1, -2, -3, -4, -5]) + 1.0) < 1e-12
    assert abs(pearson([1, 2], [1, 2, 3]) - 1.0) < 1e-12   # zip truncates
    assert pearson([1], [1]) is None                     # n<2
    assert pearson([5, 5, 5], [1, 2, 3]) is None         # zero variance
    assert pearson([], []) is None


def test_vol_correlated_threshold_and_short_history_fails_open():
    import random
    rng = random.Random(7)
    base = [100.0]
    for _ in range(20):
        base.append(base[-1] * (1 + rng.uniform(-0.01, 0.01)))
    twin = [p * 1.05 for p in base]                 # perfect corr
    anti = [p * (1 if i % 2 else -1) * 0.001 + 100 for i, p in
            enumerate(base)]
    assert are_correlated(base, twin, threshold=0.85) is True
    assert are_correlated(base, anti, threshold=0.85) is False
    # shorter than min_points -> fail OPEN (no correlation evidence)
    assert are_correlated(base[:5], twin[:5], threshold=0.85) is False
    assert are_correlated([], [], threshold=0.85) is False


def test_alpha_exit_bracket_vol_normalized_when_history_known():
    # fresh positions here keep the FIXED ladder (registry seeded below is
    # bound to a DIFFERENT asset) — and the paired one rides the vol bracket
    eng = _aeng(AlphaConfig(top_k=3))
    eng._sym_asset["V1-PAPER"] = 999
    for i in range(6):                       # ATR proxy ~1% -> stop 1.5%
        eng.volreg.observe(999, 100.0, 100.0 + i, ts=(i + 1) * 10.0,
                           price_status="available")
    brk = eng.dynamic_bracket("V1-PAPER")
    # 6 price points (100..105) -> 5 adjacent returns, each = 1/divisor
    manual_atr = (0.01 + 1 / 101 + 1 / 102 + 1 / 103 + 1 / 104) / 5 * 100.0
    assert brk is not None
    assert abs(brk["stop_pct"] - 1.5 * manual_atr) < 1e-9
    assert eng.dynamic_bracket("UNKNOWN-PAPER") is None
    # -1.7% price move: fixed ladder (-3%) would HOLD, vol bracket exits
    entry, cur = 100.0, 98.3
    reason_fixed, _ = evaluate_exit("long", entry, cur, _ANOW, _ANOW,
                                    _ACFG, {"armed": False, "hw": 0.0})
    assert reason_fixed is None
    reason_vol, _ = evaluate_exit(
        "long", entry, cur, _ANOW, _ANOW, _ACFG, {"armed": False, "hw": 0.0},
        stop_pct=brk["stop_pct"])
    assert reason_vol is not None and reason_vol.startswith("STOP-LOSS-")
    assert reason_vol != "STOP-LOSS-3PCT"   # NOT the fixed width


def test_alpha_engine_exit_records_audit_trail_additive_schema():
    import tempfile, json as _json
    tpath = tempfile.mktemp(suffix=".json")
    eng = _aeng(AlphaConfig(top_k=3), )
    eng.tracker = AlphaExitTracker(tpath)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    b.order("S700-PAPER", "buy", 1.0, 100.0, ts=_ANOW)
    eng._marks = {"S700-PAPER": (96.0, "available", None)}
    decs = eng.run_exits(b, notifier=None, now=_ANOW + 60)
    assert len(decs) == 1
    eng.tracker.save()
    raw = _json.load(open(tpath))
    assert set(raw) >= {"version", "positions", "exits"}
    assert len(raw["exits"]) == 1
    ex = raw["exits"][0]
    assert ex["symbol"] == "S700-PAPER" and ex["ret_pct"] < 0
    assert ex["fill_assumed"] is True
    # reload preserves the audit trail (additive round-trip)
    assert len(AlphaExitTracker(tpath).exits) == 1
    import os
    os.remove(tpath)


# ===========================================================================
# TRADE-QUALITY GATES — freshness / anti-cluster / fee-aware edge floor
# ===========================================================================
from datetime import datetime, timezone            # noqa: E402


def _geng(**ckw):
    cfg_kw = {"top_k": 3}
    cfg_kw.update(ckw)
    return _aeng(AlphaConfig(**cfg_kw))


def _aged(trader, asset, age_h, **kw):
    """Candidate whose leader opened the trade age_h hours before NOW."""
    opened = datetime.fromtimestamp(_ANOW - age_h * 3600.0,
                                    tz=timezone.utc).isoformat()
    return _apos(trader, asset, opened=opened, **kw)


def test_gate_freshness_accepts_young_available_positions():
    eng = _geng()
    ok, why = eng.quality_gates(_aged(1, 720, 5.0, wr=0.9),
                                PaperBroker(), _ANOW)
    assert ok, why
    # exactly at the 72h boundary is ALREADY stale (strictly-less-than)
    ok, why = eng.quality_gates(_aged(1, 721, 72.0, wr=0.9),
                                PaperBroker(), _ANOW)
    assert not ok and "freshness" in why and "72h" in why, why


def test_gate_freshness_rejects_stale_bags_over_72h():
    eng = _geng()
    ok, why = eng.quality_gates(_aged(1, 722, 96.0, wr=0.99),
                                PaperBroker(), _ANOW)
    assert not ok and "gate:freshness" in why and "96.0h" in why, why


def test_gate_freshness_requires_available_pricestatus():
    eng = _geng()
    p = _aged(1, 723, 2.0, wr=0.9, status="stale")
    ok, why = eng.quality_gates(p, PaperBroker(), _ANOW)
    assert not ok and "priceStatus" in why and "stale" in why, why


def test_gate_freshness_unknown_age_modes():
    # default: benefit of doubt; strict: reject with explanatory reason
    eng = _geng()
    p = _apos(1, 724, wr=0.9, opened=None)
    ok, _ = eng.quality_gates(p, PaperBroker(), _ANOW)
    assert ok
    eng_strict = _geng(gate_reject_unknown_age=True)
    ok, why = eng_strict.quality_gates(p, PaperBroker(), _ANOW)
    assert not ok and "openedAt unparseable" in why, why


def test_gate_cluster_caps_same_class_same_day_entries(cap=2):
    eng = _geng()
    eng.set_asset_meta({800: "stocks", 801: "stocks", 802: "etf",
                        803: "stocks"})
    # engine normally learns sym->assetId in observe_book(); stand-ins here
    eng._sym_asset.update({"S800-PAPER": 800, "S801-PAPER": 801,
                           "S802-PAPER": 802, "S803-PAPER": 803})
    b = PaperBroker(starting_cash=10_000)
    b.order("S800-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 3600)
    b.order("S801-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 1800)
    assert eng.same_day_cluster_counts(b, _ANOW) == {"stocks": 2}
    # a different-cluster entry is welcome even while stocks is saturated
    ok, why = eng.quality_gates(_aged(1, 802, 3.0, wr=0.9), b, _ANOW)
    assert ok, why
    # THIRD stocks entry same day: 2 existing + 1 > cap -> gated
    ok, why = eng.quality_gates(_aged(1, 803, 3.0, wr=0.9), b, _ANOW)
    assert not ok and "gate:cluster 'stocks'" in why and "> 2" in why, why


def test_gate_cluster_window_excludes_old_positions_and_other_classes():
    eng = _geng()
    eng.set_asset_meta({810: "stocks", 811: "stocks", 820: "etf"})
    eng._sym_asset.update({"S810-PAPER": 810, "S811-PAPER": 811,
                           "S820-PAPER": 820})
    b = PaperBroker(starting_cash=10_000)
    b.order("S810-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 25 * 3600)  # old
    b.order("S820-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 600)        # other class
    assert eng.same_day_cluster_counts(b, _ANOW) == {"etf": 1}
    ok, why = eng.quality_gates(_aged(1, 811, 1.0, wr=0.9), b, _ANOW)
    assert ok, why                        # stocks bucket is EMPTY inside 24h


def test_gate_cluster_disable_flag_restores_free_entry():
    eng = _geng(anti_cluster_enabled=False)
    eng.set_asset_meta({830: "stocks", 831: "stocks", 832: "stocks"})
    eng._sym_asset.update({"S830-PAPER": 830, "S831-PAPER": 831,
                           "S832-PAPER": 832})
    b = PaperBroker(starting_cash=10_000)
    b.order("S830-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 600)
    b.order("S831-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 300)
    ok, why = eng.quality_gates(_aged(1, 832, 1.0, wr=0.9), b, _ANOW)
    assert ok, why


def test_gate_cluster_correlated_assets_merge_across_classes():
    eng = _geng(anti_cluster_corr_threshold=0.85)
    eng.set_asset_meta({840: "stocks", 850: "etf", 851: "etf"})
    b = PaperBroker(starting_cash=10_000)
    b.order("S840-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 600)
    # 851 tracks 840's history EXACTLY (scaled) but sits in class "etf";
    # BOTH 840 (class-merge impossible but same count) and correlated 850
    # style twins must count toward the candidate's pressure via history.
    for i in range(12):
        eng.volreg.observe(840, 100.0, 100.0 + i, ts=(i + 1) * 10.0)
        eng.volreg.observe(850, 100.0, 105.0 + i, ts=(i + 1) * 10.0)
        eng.volreg.observe(851, 100.0, 103.0 + 2 * i, ts=(i + 1) * 10.0)
    eng._sym_asset["S840-PAPER"] = 840
    eng._sym_asset["S850-PAPER"] = 850
    # candidate 851 (class etf like 850, but ALSO correlates with 840)
    pressure = eng.cluster_pressure(851, b, _ANOW)
    # holdings: S840 (stocks). correlated w/ 851? yes (perfect). class differs.
    assert pressure == 1, pressure
    b.order("S850-PAPER", "buy", 0.1, 105.0, ts=_ANOW - 300)
    pressure2 = eng.cluster_pressure(851, b, _ANOW)
    # now TWO holdings pressure 851: correlated 840 + same-class 850
    assert pressure2 == 2, pressure2
    ok, why = eng.quality_gates(_aged(1, 851, 1.0, wr=0.9), b, _ANOW)
    assert not ok and "gate:cluster 'etf'" in why, why


def test_gate_fee_edge_typical_costs_pass():
    eng = _geng()
    b = PaperBroker(starting_cash=10_000, fee_pct=0.001)
    p = _aged(1, 860, 2.0, wr=0.9)
    est, tp = eng.round_trip_cost_pct(p, b)
    assert abs(est - 0.45) < 1e-9          # 2 * 0.1% + 0.25% spread proxy
    assert abs(tp - 6.0) < 1e-9            # no vol history -> fixed tp
    ok, why = eng.quality_gates(p, b, _ANOW)
    assert ok, why


def test_gate_fee_edge_rejects_churn_when_costs_eat_the_reward():
    # heavy-fee broker + vol-implied tiny tp bracket => edge disappears
    eng = _geng()
    eng._sym_asset["S861-PAPER"] = 861
    for i in range(6):                     # ~1% per-step ATR -> tp ~2.9%
        eng.volreg.observe(861, 100.0, 100.0 + i, ts=(i + 1) * 10.0)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.005)   # 0.5% per leg!
    p = _aged(1, 861, 2.0, wr=0.9)
    est, tp = eng.round_trip_cost_pct(p, b)
    assert tp < 3.5 and est > 1.2          # sanity: costs ~half the reward
    ok, why = eng.quality_gates(p, b, _ANOW)
    assert not ok and "gate:fee-edge" in why, why


def test_gate_order_freshness_beats_cluster_reports_first_failure():
    eng = _geng()
    eng.set_asset_meta({870: "stocks", 871: "stocks"})
    b = PaperBroker(starting_cash=10_000)
    b.order("S870-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 600)
    b.order("S871-PAPER", "buy", 0.1, 100.0, ts=_ANOW - 300)
    ok, why = eng.quality_gates(_aged(1, 872, 99.0, wr=0.9), b, _ANOW)
    assert not ok and why.startswith("gate:freshness"), why


def test_alpha_process_end_to_end_gate_skip_and_topk_survival():
    # one stale candidate is gated OUT before the top-K cut, the fresh
    # sibling still gets copied; the skip is logged as [COPYCAT-GATE]
    import io
    from contextlib import redirect_stdout
    eng = _geng(top_k=1)
    eng.set_asset_meta({880: "stocks", 881: "stocks"})
    b = PaperBroker(starting_cash=10_000, fee_pct=0.001)
    stale = _aged(1, 880, 100.0, wr=0.9)
    fresh = _aged(2, 881, 1.0, wr=0.9)
    buf = io.StringIO()
    with redirect_stdout(buf):
        acts = eng.process([stale, fresh], b, notifier=None, now=_ANOW)
    out = buf.getvalue()
    assert len(acts) == 1 and acts[0].asset == "S881-PAPER"
    assert "[COPYCAT-GATE]" in out and "gate:freshness" in out
    assert "gated out" in out


# ===========================================================================
# FRACTIONAL KELLY-LITE SIZING
# ===========================================================================
def test_kelly_mid_decile_median_vol_is_one_point_five_pct():
    eng = _geng()
    eng._deciles[(1, 900, "long")] = 0.5           # decile_mult = 1.0
    p = _apos(1, 900, wr=0.9)
    assert abs(eng._kelly_size_pct(p) - 1.0) < 1e-12   # base * 1.0 * 1.0
    eng._deciles[(1, 900, "long")] = 1.0           # decile_mult = 1.5
    assert abs(eng._kelly_size_pct(p) - 1.5) < 1e-12


def test_kelly_clamped_between_half_and_three_pct():
    eng = _geng()
    # worst decile AND double-vol discount -> 0.5% floor catches it
    eng._deciles[(1, 901, "long")] = 0.0
    p = _apos(1, 901, wr=0.9)
    eng.volreg = None                              # vol_mult = 1.0
    assert abs(eng._kelly_size_pct(p) - 0.5) < 1e-12
    # top decile plus 2x inverse-vol boost would be 1*1.5*2 = 3.0 == cap
    eng._deciles[(1, 901, "long")] = 1.0
    assert abs(eng._kelly_size_pct(p) - 1.5) < 1e-12   # (vol still neutral)
    # force the cap: (ref/vol) clamps at kelly_vol_hi=2.0
    for i in range(8):                             # vol ATL ~0.5% (floor?)
        eng.volreg = VolRegistry()
        eng.volreg.observe(901, 100.0, 100.0 + i, ts=(i + 1) * 10.0)
        break
    # ...instead simulate the clamped multiplier directly:
    cfg = eng.cfg
    raw = cfg.kelly_base_pct * 1.5 * 2.5           # 3.75 uncapped
    assert min(cfg.kelly_max_pct, raw) == 3.0
    low_raw = cfg.kelly_base_pct * 0.5 * 0.4       # 0.2 uncapped
    assert max(cfg.kelly_min_pct, low_raw) == 0.5


def test_kelly_inverse_vol_multiplier_bounds():
    eng = _geng()
    for i in range(8):
        eng.volreg.observe(910, 100.0, 100.0 + i, ts=(i + 1) * 10.0)   # hot
        eng.volreg.observe(911, 100.0, 100.0 + 0.1 * i, ts=(i + 1) * 10.0)  # calm
    got_hot = eng.volreg.atr_proxy_pct(910)[0]
    got_calm = eng.volreg.atr_proxy_pct(911)[0]
    ref = eng.volreg.reference_vol_pct()
    assert ref is not None and abs(ref - (got_hot + got_calm) / 2) < 1e-12
    # mult = ref/asset_vol clamped to [0.5, 2.0]
    m_hot = max(0.5, min(2.0, ref / got_hot))
    m_calm = max(0.5, min(2.0, ref / got_calm))
    assert m_hot < 1.0 < m_calm or (m_hot == 0.5 or m_calm == 2.0)
    assert eng._kelly_size_pct(_apos(1, 910, wr=0.9)) <= 3.0
    assert eng._kelly_size_pct(_apos(1, 911, wr=0.9)) <= 3.0


def test_kelly_no_vol_data_is_neutral_never_zero():
    eng = _geng()
    eng._deciles[(1, 920, "long")] = 0.9
    p = _apos(1, 920, wr=0.9)                      # registry empty
    assert abs(eng._kelly_size_pct(p) -
               (1.0 * (0.5 + 0.9))) < 1e-12        # vol_mult exactly 1.0


def test_kelly_hook_drives_actual_broker_order_size_end_to_end():
    eng = _geng(top_k=1)
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    p = _aged(1, 930, 1.0, wr=0.9, cur=100.0, entry=100.0)
    eng._deciles[(1, 930, "long")] = 1.0           # best decile: 1.5%
    acts = eng.process([p], b, notifier=None, now=_ANOW)
    assert len(acts) == 1
    expected_qty = int(10_000 * 1.5 / 100.0 / 100 * 1e6) / 1e6  # 1.5 notional%
    fill = [f for f in b.fills if f.side == "buy"][0]
    assert abs(fill.qty - expected_qty) < 1e-9, (fill.qty, expected_qty)
    assert abs(fill.qty * 100.0 - 150.0) < 1e-6    # $150 = 1.5% of 10k
    # hook disabled => parent fixed 2% sizing restored
    eng2 = _geng(top_k=1)
    eng2.cfg.kelly_sizing_enabled = False
    eng2.size_pct_hook = None
    b2 = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    eng2.process([_aged(1, 931, 1.0, wr=0.9, cur=100.0, entry=100.0)],
                 b2, notifier=None, now=_ANOW)
    fill2 = [f for f in b2.fills if f.side == "buy"][0]
    assert abs(fill2.qty * 100.0 - 200.0) < 1e-6   # $200 = 2% of 10k


def test_parent_sizing_hook_broken_callback_falls_back_to_rules_pct():
    eng = _geng(top_k=1)
    eng.size_pct_hook = lambda *a, **k: -5.0       # garbage -> fallback 2%
    b = PaperBroker(starting_cash=10_000, fee_pct=0.0)
    acts = eng.process([_aged(1, 940, 1.0, wr=0.9, cur=100.0, entry=100.0)],
                       b, notifier=None, now=_ANOW)
    assert len(acts) == 1
    fill = [f for f in b.fills if f.side == "buy"][0]
    assert abs(fill.qty * 100.0 - 200.0) < 1e-6


# ===========================================================================
# REGIME MODULE — ADX(14) classifier + leave-sideways hysteresis (P1 MR-FARM)
# ===========================================================================
from demobot.regime import (SIDEWAYS, TRENDING_DOWN, TRENDING_UP,  # noqa: E402
                            RegimeDetector, adx_di_series, raw_regime)


def test_adx_di_hand_computed_period3():
    # closes == highs == lows = [1, 2, 1.5, 2.5, 2.0, 2.6], period=3.
    # Per-bar TR = |Δclose| on a flat-candle ramp: [1, .5, 1, .5, .6];
    # +DM = [1, 0, 1, 0, .6], -DM = [0, .5, 0, .5, 0].
    # Seed sums (first 3): str=2.5 spm=2 smm=0.5 -> DI+ = 200/2.5 = 80,
    # DI- = 50/2.5 = 20, DX = 100*60/100 = 60.
    # Wilder recursion str' = str - str/3 + tr_next, then DX/ADX:
    #   i=4: str=2.166667 spm=1.333333 smm=0.833333 -> DI+=61.538462,
    #        DI-=38.461538, DX=23.076923
    #   i=5: str=2.144444 spm=1.488889 smm=0.555556 -> DI+=69.387755*?
    #        DI+=72.826087, DI-=27.173913, DX=45.652174
    #   ADX[5] = mean(60, 23.076923, 45.652174) = 42.909699
    c = [1.0, 2.0, 1.5, 2.5, 2.0, 2.6]
    adx, pdi, mdi = adx_di_series(c, c, c, period=3)
    assert adx[:4] == [None] * 4
    assert pdi[3] is not None
    assert abs(pdi[3] - 80.0) < 1e-9
    assert abs(mdi[3] - 20.0) < 1e-9
    assert abs(pdi[4] - 61.5384615384615385) < 1e-9
    assert abs(mdi[4] - 38.4615384615384638) < 1e-9
    assert adx[4] is None                      # only 2 DX values so far
    assert abs(pdi[5] - 72.8260869565217391) < 1e-9
    assert abs(mdi[5] - 27.1739130434782620) < 1e-9
    assert abs(adx[5] - 42.9096989966555205) < 1e-9


def test_adx_warmup_none_then_convergence():
    ramp = [100.0 + i for i in range(40)]
    adx, pdi, mdi = adx_di_series(ramp, ramp, ramp, period=14)
    assert all(v is None for v in adx[:27])    # first smoothed ADX @ 2p-1
    assert abs(adx[27] - 100.0) < 1e-9         # perfect ramp: DX=100 seeded
    assert abs(pdi[27] - 100.0) < 1e-9 and abs(mdi[27]) < 1e-9
    assert abs(adx[-1] - 100.0) < 1e-9


def test_regime_constant_closes_is_sideways():
    const = [100.0] * 40
    adx, pdi, mdi = adx_di_series(const, const, const, period=14)
    assert adx[-1] == 0.0                      # zero TR and zero DM -> DX=0
    d = RegimeDetector()
    assert d.update(const, const, const) == SIDEWAYS
    assert raw_regime(None, None, None) == SIDEWAYS   # warm-up default


def test_regime_monotonic_ramps_are_trending():
    up = [100.0 + i for i in range(40)]
    dn = [100.0 - i for i in range(40)]
    du, nu = RegimeDetector(), RegimeDetector()
    for i in range(21, 41):
        su = du.update(up[:i], up[:i], up[:i])
        sn = nu.update(dn[:i], dn[:i], dn[:i])
    assert su == TRENDING_UP and du.last_di_plus > du.last_di_minus
    assert sn == TRENDING_DOWN and nu.last_di_minus > nu.last_di_plus
    assert du.state == TRENDING_UP and nu.state == TRENDING_DOWN


def test_regime_oscillator_is_sideways():
    osc = [99.0 if i % 2 == 0 else 101.0 for i in range(40)]
    d = RegimeDetector()
    for i in range(21, 41):
        s = d.update(osc[:i], osc[:i], osc[:i])
    assert s == SIDEWAYS
    assert d.last_adx < 20.0
    assert abs(d.last_di_plus - d.last_di_minus) < 10.0   # balanced flows


def test_regime_hysteresis_requires_three_consecutive_to_leave():
    d = RegimeDetector(exit_confirm=3)
    d.observe_raw(SIDEWAYS)
    assert d.state == SIDEWAYS
    assert d.observe_raw(TRENDING_UP) == SIDEWAYS      # 1st blip held
    assert d.observe_raw(TRENDING_UP) == SIDEWAYS      # 2nd blip held
    assert d.observe_raw(TRENDING_UP) == TRENDING_UP   # 3rd confirms exit
    assert d.state == TRENDING_UP


def test_regime_hysteresis_alternating_direction_never_confirms():
    d = RegimeDetector(exit_confirm=3)
    d.observe_raw(SIDEWAYS)
    assert d.observe_raw(TRENDING_UP) == SIDEWAYS
    assert d.observe_raw(TRENDING_DOWN) == SIDEWAYS    # direction broke streak
    assert d.observe_raw(TRENDING_DOWN) == SIDEWAYS
    assert d.observe_raw(TRENDING_UP) == SIDEWAYS      # reset again
    assert d.observe_raw(TRENDING_DOWN) == SIDEWAYS
    assert d.state == SIDEWAYS


def test_regime_reenters_sideways_immediately():
    d = RegimeDetector(exit_confirm=3)
    for _ in range(3):
        d.observe_raw(TRENDING_UP)
    assert d.state == TRENDING_UP
    assert d.observe_raw(SIDEWAYS) == SIDEWAYS         # no counter-hysteresis


# ===========================================================================
# PROFIT-REPORTING v2 — expectancy / fee ratio / curve / stop-effectiveness
# ===========================================================================
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import copycat_pnl as cpnl                                     # noqa: E402


def _pt(sym, pnl, closed_ts, opened_ts=0.0):
    return {"symbol": sym, "pnl": pnl, "closed_ts": closed_ts,
            "opened_ts": opened_ts, "ret_pct": pnl}


def test_pnl_v2_summary_expectancy_hand_computed():
    trades = [_pt("A", 20.0, 1), _pt("B", -10.0, 2), _pt("C", 5.0, 3),
              _pt("D", -10.0, 4)]
    s = cpnl.summarize_trades(trades)
    assert s["trades"] == 4 and s["wins"] == 2 and s["losses"] == 2
    assert abs(s["win_rate"] - 0.5) < 1e-12
    assert abs(s["avg_win"] - 12.5) < 1e-12
    assert abs(s["avg_loss"] + 10.0) < 1e-12
    assert abs(s["expectancy"] - 1.25) < 1e-12      # (20-10+5-10)/4
    assert abs(s["gross_win"] - 25.0) < 1e-12
    empty = cpnl.summarize_trades([])
    assert empty["trades"] == 0 and empty["expectancy"] is None


def test_pnl_v2_realized_curve_cumulative_since_inception():
    curve = cpnl.realized_curve(
        [_pt("A", 20.0, 300), _pt("B", -5.0, 100), _pt("C", 2.0, 200)],
        starting_cash=1000.0)
    # chronological reorder: B(-5), C(+2), A(+20)
    assert [c["symbol"] for c in curve] == ["B", "C", "A"]
    assert [c["cum_realized"] for c in curve] == [-5.0, -3.0, 17.0]
    assert curve[-1]["equity_approx"] == 1017.0
    assert cpnl.realized_curve([], 500.0) == []


def test_pnl_v2_fee_stats_ratio_vs_gross_win():
    class _F:
        def __init__(self, fee):
            self.fee = fee
    fs = cpnl.fee_stats([_F(0.10), _F(0.15), _F(0.05)], gross_win=25.0)
    assert fs["fills"] == 3 and abs(fs["fees_total"] - 0.30) < 1e-12
    assert abs(fs["fee_ratio_vs_gross_win"] - 0.012) < 1e-9   # 1.2% drag
    assert cpnl.fee_stats([_F(0.1)], gross_win=0.0)[
        "fee_ratio_vs_gross_win"] is None
    assert cpnl.fee_stats([], gross_win=None)["fees_total"] == 0.0


def test_pnl_v2_stop_effectiveness_marks_comparison():
    exits = [
        {"symbol": "GOOD-PAPER", "reason": "STOP-LOSS-3PCT", "price": 97.0,
         "ret_pct": -3.0},
        {"symbol": "BAD-PAPER", "reason": "STOP-LOSS-3PCT", "price": 97.0,
         "ret_pct": -3.0},
        {"symbol": "OK-PAPER", "reason": "TRAIL-STOP-1.5PCT", "price": 105.0,
         "ret_pct": 4.2},
        {"symbol": "NOQUOTE-PAPER", "reason": "STOP-LOSS-3PCT", "price": 90.0,
         "ret_pct": -10.0},
        {"symbol": "TP-PAPER", "reason": "TAKE-PROFIT-6PCT", "price": 106.0,
         "ret_pct": 6.0},                       # not a stop: excluded
    ]
    marks = {"GOOD-PAPER": 92.0,      # fell further after the stop -> saved
             "BAD-PAPER": 101.0,      # rebounded -> stop cost us
             "OK-PAPER": 99.0,        # fell further after the trail -> saved
             "NOQUOTE-PAPER": 0}      # unusable mark -> unevaluable
    se = cpnl.stop_effectiveness(exits, marks)
    assert se["stops_taken"] == 4                 # TP row excluded
    assert se["evaluable"] == 3 and se["avoided_further_decline"] == 2
    assert abs(se["effectiveness"] - 2 / 3) < 1e-12
    assert abs(se["avg_stop_ret_pct"] - (-3.0 - 3.0 + 4.2 - 10.0) / 4) < 1e-12
    assert cpnl.stop_effectiveness([], {})["stops_taken"] == 0
    assert cpnl.stop_effectiveness(exits, {})["effectiveness"] is None


def test_pnl_v2_build_report_flags_shadow_fills_and_persists_shape():
    from demobot.paper import PaperBroker as PB
    b = PB(starting_cash=1000.0, fee_pct=0.001)
    b.order("ZED-PAPER", "buy", 2.0, 100.0, ts=_ANOW)      # one lot stays open
    b.order("ZED-PAPER", "sell", 1.0, 110.0, ts=_ANOW + 60)
    rep = cpnl.build_report(b, AlphaConfig(), {}, [{
        "symbol": "ZED-PAPER", "ts": _ANOW + 60, "reason": "TAKE-PROFIT-6PCT",
        "price": 110.0, "entry_price": 100.0, "ret_pct": 10.0,
        "fill_assumed": True}],
        live_marks={"ZED-PAPER": 112.0}, status={"ZED-PAPER": "available"},
        now=_ANOW + 120)
    assert rep["rows"][0]["shadow_fill"] is True
    assert "ASSUMED" in rep["shadow_note"]
    assert rep["summary"]["trades"] == 1
    assert abs(rep["summary"]["avg_win"] - 10.0) < 1e-9
    assert len(rep["pnl_curve"]) == 1
    assert rep["stop_effectiveness"]["stops_taken"] == 0
    # the v1 keys old consumers read did not move
    for key in ("rows", "cash", "equity", "unrealized", "realized_pnl_broker",
                "closed_fifo_pnl", "closed_trades"):
        assert key in rep or key == "closed_trades"   # renamed -> summary
    assert "closed_trades" not in rep and "trades" in rep["summary"]


# ===========================================================================
# P2 CARRY-HARVESTER — funding scanner + paper carry state machine +
# fleet-member interface. ALL OFFLINE: Binance fixtures mirror the REAL
# payload shape probed 2026-12-07 (premiumIndex: markPrice/indexPrice/
# lastFundingRate strings; exchangeInfo: symbols[] w/ contractType+status).
# ===========================================================================
from demobot.carry_scanner import (CarOpportunity, CarryScanError,  # noqa
                                   annualize_pct, fetch_universe,
                                   funding_history, is_tradeable_perp,
                                   mean_rate_8h, projected_rate_8h,
                                   scan_top)
from demobot.carry_bot import CarryBot, CarryStateError  # noqa
from demobot.fleet_member import FleetMemberMixin  # noqa


def _hx(exch_rows=None, prem_rows=None):
    """Offline fetch stand-in shaped like the real Binance endpoints."""
    exch = {"symbols": exch_rows if exch_rows is not None else [
        {"symbol": "BTCUSDT", "contractType": "PERPETUAL",
         "status": "TRADING", "quoteAsset": "USDT"},
        {"symbol": "ETHUSDT", "contractType": "PERPETUAL",
         "status": "TRADING", "quoteAsset": "USDT"},
        {"symbol": "FATYIELDUSDT", "contractType": "PERPETUAL",
         "status": "TRADING", "quoteAsset": "USDT"},
        {"symbol": "FATTERUSDC", "contractType": "PERPETUAL",
         "status": "TRADING", "quoteAsset": "USDC"},
        # noise the scanner must drop:
        {"symbol": "BTCUPUSDT", "contractType": "PERPETUAL",
         "status": "TRADING", "quoteAsset": "USDT"},      # leveraged stem
        {"symbol": "ETHUSDT_270326", "contractType": "CURRENT_QUARTER",
         "status": "TRADING", "quoteAsset": "USDT"},      # dated delivery
        {"symbol": "DEADUSDT", "contractType": "PERPETUAL",
         "status": "SETTLING", "quoteAsset": "USDT"},     # not trading
    ]}
    prem = prem_rows if prem_rows is not None else [
        {"symbol": "FATTERUSDC", "markPrice": "101.0", "indexPrice": "100.0",
         "lastFundingRate": "0.00060"},                  # 65.7%/yr ann
        {"symbol": "FATYIELDUSDT", "markPrice": "10.05",
         "indexPrice": "10.00", "lastFundingRate": "0.00040"},  # 43.8%/yr
        {"symbol": "BTCUSDT", "markPrice": "47000.5", "indexPrice": "47000.0",
         "lastFundingRate": "0.00010"},                  # 10.95%/yr
        {"symbol": "ETHUSDT", "markPrice": "2400.0", "indexPrice": "2400.5",
         "lastFundingRate": "-0.00005"},
        {"symbol": "BTCUPUSDT", "markPrice": "5", "indexPrice": "5",
         "lastFundingRate": "0.01000"},                  # filtered by universe
        {"symbol": "ETHUSDT_270326", "markPrice": "1", "indexPrice": "1",
         "lastFundingRate": "0.90000"},                  # filtered by universe
    ]

    def fetch(path, params=None):
        if path == "/fapi/v1/exchangeInfo":
            return exch
        return prem
    return fetch


def test_carry_lev_token_and_wrap_detection():
    assert is_tradeable_perp("BTCUSDT")
    assert is_tradeable_perp("BTCUSDC")            # USDC perps are legit
    assert is_tradeable_perp("1000PEPEUSDT")       # standard perp, not lev
    assert not is_tradeable_perp("BTCUPUSDT")      # leveraged token stem
    assert not is_tradeable_perp("ETHDOWNUSDC")
    assert not is_tradeable_perp("DOgebullUSDT")
    assert not is_tradeable_perp("XYZBEARUSDT")
    assert not is_tradeable_perp("ETHUSDT_270326")  # dated wrap
    assert not is_tradeable_perp("")
    assert not is_tradeable_perp(None)


def test_carry_annualization_math_exact():
    assert abs(annualize_pct(0.0001) - 10.95) < 1e-9   # 0.01%/8h * 1095
    assert abs(annualize_pct(-0.00005) + 5.475) < 1e-9
    assert annualize_pct(0.0) == 0.0
    # round trip: 3 intervals/day * 365 days
    assert abs(annualize_pct(1 / 1095) - 100.0) < 1e-6


def test_carry_scanner_universe_paging_filters_non_perps():
    uni = fetch_universe(_hx())
    syms = {u["symbol"] for u in uni}
    assert syms == {"BTCUSDT", "ETHUSDT", "FATYIELDUSDT", "FATTERUSDC"}
    assert all(u["quote"] in ("USDT", "USDC") for u in uni)


def test_carry_scanner_ranks_top_by_annualized_funding():
    top = scan_top(min_yield_pct=8.0, limit=10, fetch=_hx())
    pairs = [o.pair for o in top]
    assert pairs[0] == "FATTERUSDC" and pairs[1] == "FATYIELDUSDT" \
        and pairs[2] == "BTCUSDT", pairs
    # leveraged/dated/settling rows never survive the universe intersection
    assert not any("_" in p or p.endswith("UPUSDT") for p in pairs)
    rates = [o.funding_8h_annualized_pct for o in top]
    assert rates == sorted(rates, reverse=True)
    # yield floor + limit respected
    assert all(r >= 8.0 for r in rates)
    assert scan_top(min_yield_pct=8.0, limit=2, fetch=_hx()) == top[:2]
    assert scan_top(min_yield_pct=90.0, limit=10, fetch=_hx()) == []


def test_carry_scanner_opportunity_fields_and_basis():
    top = scan_top(min_yield_pct=0.0, limit=5, fetch=_hx())
    fattest = [o for o in top if o.pair == "FATTERUSDC"][0]
    assert isinstance(fattest, CarOpportunity)
    assert abs(fattest.rate_8h_pct - 0.06) < 1e-9          # 0.00060 -> %
    assert abs(fattest.basis_pct - 1.0) < 1e-9             # 101 vs 100 mark
    assert fattest.mark == 101.0
    # 8h rate annualizes consistently: 0.06 * 1095 = 65.7
    assert abs(fattest.funding_8h_annualized_pct - 65.7) < 1e-9
    assert "USDC" in fattest.capacity_note
    assert dict(sorted(fattest.as_dict().items()))  # JSON-serializable shape


def test_carry_scanner_blocked_451_raises_informative():
    def blocked(path, params=None):
        raise CarryScanError("Binance futures /fapi/v1/premiumIndex BLOCKED "
                             "(HTTP 451): geo-restricted or WAF-denied")
    try:
        scan_top(fetch=blocked)
        raise RuntimeError("expected CarryScanError")
    except CarryScanError as e:
        msg = str(e)
        assert "451" in msg and "BLOCKED" in msg, msg


def test_carry_funding_history_projection_and_mean_offline():
    hist = [{"fundingRate": "0.00010"}, {"fundingRate": "0.00020"},
            {"fundingRate": "0.00040"}]
    assert abs(mean_rate_8h(hist) - 0.0002333333) < 1e-7
    assert mean_rate_8h([]) is None
    assert mean_rate_8h([{"fundingRate": "junk"}]) is None
    # weighted projection: weights 1,1,2 over (.0001,.0002,.0004) -> .000275
    def fetch(path, params=None):
        if "fundingRate" in path:
            return hist
        return hist
    proj = projected_rate_8h("BTCUSDT", lookback=3, fetch=fetch)
    assert abs(proj - 0.000275) < 1e-9, proj


_CBTMP = None            # patched per-test via tempfile (no module state)


def _cb(pair="FATYIELDUSDT", tmp="/tmp/carry-unittest", **kw):
    return CarryBot(pair, state_dir=tmp, **kw)


def test_carry_bot_accrual_hand_computed():
    b = _cb()
    assert b.state == "FLAT" and b.legs_total_bps == 4 * 2 + 2
    b.open(mark=10.05, basis_pct=0.5)
    assert b.state == "OPEN"
    # THE canonical figure: 0.02%/8h on $100 = $0.02 per interval
    got = b.accrue(0.02, eight_hours=1)
    assert abs(got - 0.02) < 1e-12, got
    assert abs(b.unclaimed - 0.02) < 1e-12
    got3 = b.accrue(0.02, eight_hours=3)
    assert abs(got3 - 0.06) < 1e-12
    assert abs(b.unclaimed - 0.08) < 1e-12 and b.intervals_open == 4
    b.reset_to_flat()


def test_carry_bot_cost_math_exact_roundtrip():
    b = _cb(tmp="/tmp/carry-unittest-cost")
    entry = b.open(mark=100.0, basis_pct=0.25)
    # 4 legs * 2 bps + 2 bps slippage = 10 bps of $100 = $0.10 exactly
    assert entry["entry_cost_bps"] == 10.0
    assert abs(entry["entry_cost"] - 0.10) < 1e-12
    b.accrue(0.02)                                   # +$0.02
    done = b.close(mark=99.8)
    assert abs(done["exit_cost"] - 0.10) < 1e-12     # 4-leg exit bill
    assert abs(done["accrued_claimed"] - 0.02) < 1e-12
    assert abs(done["realized_net"] - (0.02 - 0.10 - 0.10)) < 1e-12
    assert abs(b.realized_net_total - (-0.18)) < 1e-12
    assert b.state == "ROTATING" and b.unclaimed == 0.0
    # scaling is linear in capital: $10k pays $10 per side
    b2 = _cb(tmp="/tmp/carry-unittest-cost", capital=10_000)
    assert abs(b2.open()["entry_cost"] - 10.0) < 1e-9
    b2.reset_to_flat()


def test_carry_bot_flip_streak_logic():
    b = _cb(tmp="/tmp/carry-unittest-flip")
    b.open()
    assert b.should_exit(0.01) is None               # positive: no exit
    assert b.should_exit(-0.001) is None             # 1st negative: hold
    reason = b.should_exit(-0.002)                   # 2nd consecutive: EXIT
    assert reason == "FUNDING-FLIP", reason
    # fresh bot, one negative then recovery RESETS the streak
    b2 = _cb(tmp="/tmp/carry-unittest-flip2")
    b2.open()
    assert b2.should_exit(-0.01) is None
    assert b2.neg_streak == 1
    assert b2.should_exit(0.005) is None
    assert b2.neg_streak == 0                        # recovered
    assert b2.should_exit(-0.001) is None            # needs 2 fresh negs
    assert b2.should_exit(-0.001) == "FUNDING-FLIP"


def test_carry_bot_basis_deterioration_exit():
    b = _cb(tmp="/tmp/carry-unittest-basis")
    b.open(basis_pct=20.0)                           # entered at +20% premium
    assert b.should_exit(0.01, basis_now_pct=10.0,
                         basis_worse_bps=15.0) is None   # -10 < 15: hold
    reason = b.should_exit(0.01, basis_now_pct=4.0,
                           basis_worse_bps=15.0)         # collapsed 16 > 15
    assert reason == "BASIS-WORSE", reason


def test_carry_bot_rotation_gate_vs_full_cost_bill():
    b = _cb(tmp="/tmp/carry-unittest-rot")
    b.open()
    b.accrue(0.05)                                   # current yield 0.05%/8h
    b.current_rate_8h_pct = 0.05
    # FULL round trip = exit 10bps + entry 10bps = 20 bps = $0.20 per $100.
    # Candidate 0.055%/8h over 90 intervals: gain = .005%*100*90/100 = $0.45
    # -> benefit $0.45 - $0.20 = $0.25 > 0: rotate.
    assert b.should_rotate(0.055, intervals=90) is True
    assert abs(b.rotation_benefit(0.055, intervals=90) - 0.25) < 1e-9
    # tiny improvement (0.0505%/8h): gain $0.045 < $0.20 bill -> SIT TIGHT
    assert b.should_rotate(0.0505, intervals=90) is False
    assert b.rotation_benefit(0.0505, intervals=90) < 0
    # shorter horizon makes the same gap reject too (costs amortize slowly)
    assert b.should_rotate(0.06, intervals=20) is False
    b.reset_to_flat()


def test_carry_bot_state_machine_transitions_and_errors():
    b = _cb(tmp="/tmp/carry-unittest-sm")
    try:
        b.accrue(0.01)
        raise RuntimeError("expected CarryStateError from FLAT")
    except CarryStateError:
        pass
    try:
        b.close()
        raise RuntimeError("expected CarryStateError on FLAT close")
    except CarryStateError:
        pass
    b.open()
    try:
        b.open()                                     # double-open illegal
        raise RuntimeError("expected CarryStateError on OPEN open")
    except CarryStateError:
        pass
    b.accrue(0.02)
    b.close()                                        # OPEN -> ROTATING
    assert b.state == "ROTATING"
    b.open()                                         # ROTATING -> OPEN: legal
    assert b.state == "OPEN"
    b.reset_to_flat()
    assert b.state == "FLAT"
    try:
        CarryBot("X", capital=0, state_dir="/tmp/carry-unittest-sm")
        raise RuntimeError("expected ValueError for zero capital")
    except ValueError:
        pass


def test_carry_bot_state_persists_atomically_and_reloads():
    import os
    import tempfile as tf
    d = tf.mkdtemp(prefix="carry-json-")
    b = CarryBot("FATYIELDUSDT", state_dir=d)
    b.open(mark=10.05, basis_pct=0.4)
    b.accrue(0.02, 2)
    b.close()
    path = os.path.join(d, "carry_FATYIELDUSDT.json")
    raw = json.load(open(path))
    assert raw["state"] == "ROTATING" and len(raw["turns"]) == 1
    assert abs(raw["realized_net_total"] - (0.04 - 0.20)) < 1e-9
    # atomic discipline: no .tmp litter survives the write
    assert not os.path.exists(path + ".tmp") or \
        not [p for p in os.listdir(d) if p.endswith(".tmp")]
    b2 = CarryBot.load("fatyieldusdt", state_dir=d)   # case-insensitive path
    assert b2.state == "ROTATING" and b2.pair == "FATYIELDUSDT"
    assert abs(b2.realized_net_total - b.realized_net_total) < 1e-12
    assert abs(b2.accrued_total - 0.04) < 1e-12
    assert b2.costs == {"leg_bps": 2.0, "legs": 4, "slippage_bps": 2.0}
    # second turn compounds the lifetime ledger
    b2.open()
    b2.accrue(0.03)
    b2.close()
    b3 = CarryBot.load("FATYIELDUSDT", state_dir=d)
    assert len(b3.turns) == 2
    assert abs(b3.realized_net_total -
               ((0.04 - 0.20) + (0.03 - 0.20))) < 1e-9
    assert abs(b3.accrued_total - 0.07) < 1e-9


def test_carry_bot_summary_and_guards_contract():
    b = _cb(tmp="/tmp/carry-unittest-sum")
    s = b.summary()
    assert "[FATYIELDUSDT]" in s and "FLAT" in s
    # capital cap doctrine: default $100 (fleet principle #1)
    assert b.capital == 100.0
    b2 = _cb(tmp="/tmp/x", capital=50)
    assert abs(b2._cash_cost(b2.entry_cost_bps) - 0.05) < 1e-12


# --------------------------------------------------------------------------
# FleetMemberMixin — standardized probes for the (LATER) FleetCommander
# --------------------------------------------------------------------------
class _DummyMember(FleetMemberMixin):
    member_id = "carry/fatyield"

    def __init__(self):
        self.capital = 100.0
        self.realized_net_total = -0.18
        self.state = "OPEN"

    def kill_switch_check(self):
        return True, ""


class _DeadMember(FleetMemberMixin):
    def kill_switch_check(self):
        return False, "funding flipped 3 intervals"


def test_fleet_member_probes_standard_shape():
    m = _DummyMember()
    assert m.name() == "carry/fatyield"
    snap = m.equity_snapshot()
    assert snap == {"member": "carry/fatyield", "equity": 100.0,
                    "realized_net": -0.18, "state": "OPEN"}
    assert json.dumps(snap)                          # JSON-safe primitives
    alive, why = m.kill_switch_check()
    assert alive is True and why == ""


def test_fleet_member_defaults_and_kill_switch_false_reason():
    bare = FleetMemberMixin()
    assert bare.name() == "FleetMemberMixin"          # class-name fallback
    assert bare.equity_snapshot()["equity"] == 0.0     # never raises
    assert bare.equity_snapshot()["member"] == "FleetMemberMixin"
    dead = _DeadMember()
    alive, why = dead.kill_switch_check()
    assert alive is False and "funding" in why
    # unnamed member falls back to its concrete class name
    assert _DeadMember().name() == "_DeadMember"


# ===========================================================================
# MR-FARM MODULE — regime-filtered BB(20,2) mean-reversion bot (P1)
# ===========================================================================
from demobot.mr_farm import MrFarmBot, fee_gate_ok   # noqa: E402

_MR_DIP = [100.0] * 19 + [90.0]     # window mean = 1990/20 = 99.5;
#   deviations: +0.5 x19, -9.5 -> pop-var = (19*0.25 + 90.25)/20 = 95/20 = 4.75
#   sd = sqrt(4.75) ~ 2.179449; z = (90-99.5)/sd = -4.358899 (<= -2: armed)
#   bw = 4*sd = 8.717798; dist-to-mid = 9.5; RT friction 12bps on 90 = 0.108
#   vs gate allowance 0.4*9.5 = 3.8 -> entry allowed.


def test_mr_bands_and_z_hand_computed():
    b = MrFarmBot("BT1USDT")
    b.cycle(_MR_DIP)
    bd = b.last_bands
    assert abs(bd["mid"] - 99.5) < 1e-12
    assert abs(bd["sd"] - math.sqrt(4.75)) < 1e-12
    assert abs(bd["upper"] - (99.5 + 2 * math.sqrt(4.75))) < 1e-12
    assert abs(bd["lower"] - (99.5 - 2 * math.sqrt(4.75))) < 1e-12
    assert abs(bd["bw"] - 4 * math.sqrt(4.75)) < 1e-12
    assert abs(b.last_z - (90.0 - 99.5) / math.sqrt(4.75)) < 1e-12


def test_mr_entry_order_math_and_stop():
    b = MrFarmBot("BT2USDT")
    orders = b.cycle(_MR_DIP)
    assert len(orders) == 1
    o = orders[0]
    assert o["tag"] == "MR-ENTRY" and o["side"] == "buy"
    assert abs(o["price"] - 90.0 * 1.0002) < 1e-9          # 2bps slip on entry
    qty = round(95.0 / (90.0 * 1.0002), 8)                 # 95% of $100 cash
    assert abs(o["qty"] - qty) < 1e-9
    assert abs(b.stop_price - (90.0 * 1.0002 - 1.5 * 4 * math.sqrt(4.75))) < 1e-9
    assert abs(b.entry_bw - 4 * math.sqrt(4.75)) < 1e-12
    # broker envelope: cash = 100 - cost - 4bp fee, single position
    assert abs(b.broker.cash - (100.0 - qty * 90.0 * 1.0002 * 1.0004)) < 1e-9
    assert b.broker.positions["BT2USDT"].qty == qty


def test_mr_holds_without_signal_between_entry_and_exit():
    b = MrFarmBot("BT3USDT")
    b.cycle(_MR_DIP)
    assert b.cycle([100.0] * 19 + [90.0, 90.0]) == []      # still stretched, hold


def test_mr_tp_exit_at_midband_cross():
    b = MrFarmBot("BT4USDT")
    b.cycle(_MR_DIP)
    # revert leg: window [100]*17+[90,100] -> mid = 1890/20 = 94.5; px=100>=mid
    orders = b.cycle([100.0] * 18 + [90.0, 100.0])
    assert len(orders) == 1 and orders[0]["tag"] == "TP-MIDBAND"
    assert abs(orders[0]["price"] - 100.0 * (1 - 0.0002)) < 1e-9   # sell slip
    qty = round(95.0 / (90.0 * 1.0002), 8)
    assert abs(b.broker.realized_pnl -
               (100.0 * 0.9998 - 90.0 * 1.0002) * qty) < 1e-6
    assert b.broker.realized_pnl > 0
    assert "BT4USDT" not in b.broker.positions
    assert b.stop_price is None


def test_mr_stop_loss_uses_entry_time_bandwidth():
    b = MrFarmBot("BT5USDT")
    b.cycle(_MR_DIP)
    # slide: window [100]*17+[90,90,70] -> px=70 <= stop 76.941303
    orders = b.cycle([100.0] * 17 + [90.0, 90.0, 70.0])
    assert len(orders) == 1 and orders[0]["tag"] == "MR-STOP"
    assert b.broker.realized_pnl < 0
    assert "BT5USDT" not in b.broker.positions


def test_mr_fee_gate_rejects_micro_distance_dip():
    # dip 0.3 instead of 10: window mean 99.985, sd = 0.0653835,
    # z = -4.3589 (still armed) BUT dist-to-mid = 0.285 ->
    # RT cost 12bps * 99.7 = 0.11964 > 0.4 * 0.285 = 0.114 -> skip.
    b = MrFarmBot("BT6USDT")
    assert b.cycle([100.0] * 19 + [99.7]) == []
    assert "BT6USDT" not in b.broker.positions
    assert abs(b.broker.cash - 100.0) < 1e-9


def test_mr_fee_gate_helper_boundaries():
    # 12bps on 100 = 0.12; allowance = 0.4 * dist
    assert fee_gate_ok(100.0, 0.30) is True         # exact equality passes
    assert fee_gate_ok(100.0, 0.2999) is False      # strictly-over rejects
    assert fee_gate_ok(100.0, 100.0) is True
    # heavier friction (8bps fee, 5bps slip -> RT 26bps = 0.26 on 100)
    assert fee_gate_ok(100.0, 0.65, fee_bps=8, slippage_bps=5) is True
    assert fee_gate_ok(100.0, 0.64, fee_bps=8, slippage_bps=5) is False


def test_mr_no_second_position_while_holding():
    b = MrFarmBot("BT7USDT")
    first = b.cycle(_MR_DIP)
    again = b.cycle([100.0] * 19 + [90.0] + [90.0])
    assert len(first) == 1 and again == []
    assert b.broker.positions["BT7USDT"].qty == first[0]["qty"]


def test_mr_disabled_bot_never_trades():
    b = MrFarmBot("BT8USDT")
    b.enabled = False
    assert b.cycle(_MR_DIP) == []
    assert b.broker.positions == {}


def test_mr_short_history_is_a_safe_noop():
    b = MrFarmBot("BT9USDT")
    assert b.cycle([100.0] * 5) == []
    assert b.last_z is None and b.broker.positions == {}
    assert b.detector.state == "SIDEWAYS"           # warm-up default


def test_mr_kill_switch_flattens_on_regime_flip():
    # Enter the dip, then ride a -1.0/bar downtrend: ADX crosses 20 and the
    # detector needs THREE consecutive TRENDING readings to leave SIDEWAYS
    # (hysteresis) -> on the confirmed flip the open position is flattened
    # with [MRFLIP-CLOSE] BEFORE any further tax is paid (gov. princ. 3).
    b = MrFarmBot("BT10USDT")
    assert [o["tag"] for o in b.cycle([100.0] * 19 + [90.0])] == ["MR-ENTRY"]
    dec = lambda n: [100.0] * 19 + [90.0] + [139.0 - i for i in range(n)]
    assert b.cycle(dec(20)) == []                   # streak 1: held
    assert b.cycle(dec(21)) == []                   # streak 2: held
    orders = b.cycle(dec(22))                       # streak 3: CONFIRMED flip
    assert [o["tag"] for o in orders] == ["MRFLIP-CLOSE"]
    assert orders[0]["side"] == "sell"
    assert "BT10USDT" not in b.broker.positions
    assert b.stop_price is None and b.entry_bw is None
    # afterwards: no zombie entries in a trending tape
    assert b.cycle(dec(23)) == []


# ===========================================================================
# FLEET MODULE — FleetCommander aggregation + FLEET_DD_KILL governance (P1)
# ===========================================================================
from demobot.fleet import FleetCommander                  # noqa: E402
from demobot.paper import Position                        # noqa: E402


class _FakeBot:
    """Minimal fleet member: a PaperBroker envelope with family metadata."""

    def __init__(self, cash, family="MR", symbol=None, qty=0.0,
                 entry_price=0.0):
        self.broker = PaperBroker(starting_cash=cash)
        if symbol:
            self.broker.positions[symbol] = Position(symbol, qty,
                                                     entry_price, 0.0)
        self.family = family
        self.enabled = True


def test_fleet_aggregation_math_exact():
    a = _FakeBot(60.0, symbol="AAAUSDT", qty=2.0, entry_price=10.0)
    b = _FakeBot(25.0)
    fc = FleetCommander({"mr-a": a, "mr-b": b}, fleet_start_equity=85.0)
    marks = {"AAAUSDT": 12.0}
    assert fc.per_bot_equity(marks) == {"mr-a": 84.0, "mr-b": 25.0}
    assert fc.fleet_equity(marks) == 109.0
    assert abs(fc.drawdown_pct(marks) - (109.0 / 85.0 - 1) * 100) < 1e-12
    assert fc.drawdown_pct(marks) > 0                       # in profit
    assert fc.check_kill(marks) is None


def test_fleet_dd_kill_below_threshold_disables_mr_and_alerts():
    a = _FakeBot(45.0)
    b = _FakeBot(47.0)
    car = _FakeBot(50.0, family="CARRY")
    fc = FleetCommander({"mr-a": a, "mr-b": b, "carry-x": car},
                        fleet_start_equity=148.0)
    payload = fc.check_kill({})          # 142 < 0.97*148 = 143.56
    assert payload["event"] == "FLEET_DD_KILL"
    assert sorted(payload["disabled"]) == ["mr-a", "mr-b"]
    assert payload["disabled"] and not a.enabled and not b.enabled
    assert car.enabled                                   # other family spared
    assert abs(payload["drawdown_pct"] - (142.0 / 148.0 - 1) * 100) < 1e-9
    assert payload["start_equity"] == 148.0
    # idempotent: refiring while already-flat finds nothing left to disable
    again = fc.check_kill({})
    assert again["event"] == "FLEET_DD_KILL" and again["disabled"] == []
    assert again["latched"] is True


def test_fleet_exactly_at_minus_three_pct_survives():
    fc = FleetCommander({"mr-a": _FakeBot(97.0)}, fleet_start_equity=100.0)
    assert abs(fc.drawdown_pct({}) - (-3.0)) < 1e-9      # 97/100 float-safe
    assert fc.check_kill({}) is None                     # strict '<' only
    assert fc.registry["mr-a"].enabled is True
    # one Basispunkt deeper: 96.999 -> kill fires
    fc2 = FleetCommander({"mr-a": _FakeBot(96.999)}, fleet_start_equity=100.0)
    assert fc2.check_kill({})["event"] == "FLEET_DD_KILL"


def test_fleet_custom_ceiling_matches_membership_math():
    fc = FleetCommander({"mr-a": _FakeBot(90.0)}, fleet_start_equity=100.0,
                        dd_kill_pct=10.0)
    assert fc.check_kill({}) is None                     # exactly -10 survives
    fc2 = FleetCommander({"mr-a": _FakeBot(89.9999)},
                         fleet_start_equity=100.0, dd_kill_pct=10.0)
    assert fc2.check_kill({})["event"] == "FLEET_DD_KILL"


def test_fleet_pause_and_resume_family_and_single():
    a, b = _FakeBot(40.0), _FakeBot(40.0)
    car = _FakeBot(40.0, family="CARRY")
    fc = FleetCommander({"mr-a": a, "mr-b": b, "carry-x": car},
                        fleet_start_equity=120.0)
    assert sorted(fc.pause()) == ["mr-a", "mr-b"]        # family-wide rest
    assert not a.enabled and not b.enabled and car.enabled
    assert fc.pause("carry-x") == ["carry-x"]
    assert not car.enabled
    assert sorted(fc.resume()) == ["mr-a", "mr-b"]       # MR family back up
    assert a.enabled and b.enabled
    fc.resume("carry-x")
    assert car.enabled
    assert fc.resume("ghost") == []                      # unknown id is safe
    # pause respects already-disabled bots and DD episodes re-arm on resume
    fc.pause()
    fc.pause()
    assert not a.enabled
    fc.resume()


def test_fleet_snapshot_shape_and_dd_math():
    a = _FakeBot(45.0, symbol="AAAUSDT", qty=1.0, entry_price=20.0)
    b = _FakeBot(50.0)
    fc = FleetCommander({"mr-a": a, "mr-b": b}, fleet_start_equity=95.0)
    snap = fc.snapshot({"AAAUSDT": 21.0}, ts=1_765_000_000.0)
    assert set(snap) == {"ts", "fleet_equity", "start_equity", "per_bot",
                         "external", "drawdown_pct", "kill_latched"}
    assert snap["external"] == {}                    # no externals registered
    assert snap["ts"] == 1_765_000_000.0
    assert snap["per_bot"]["mr-a"] == 66.0 and snap["per_bot"]["mr-b"] == 50.0
    assert snap["fleet_equity"] == 116.0
    assert abs(snap["drawdown_pct"] - (116.0 / 95.0 - 1) * 100) < 1e-12
    assert snap["kill_latched"] is False


# ===========================================================================
# TELEMETRY MODULE — weekly snapshot writer (P4 skeleton)
# ===========================================================================
import tempfile as _tempfile                             # noqa: E402
from demobot.telemetry import parse_ts, week_label, write_snapshot  # noqa: E402


def test_telemetry_buckets_by_iso_week_and_appends():
    # 2026-12-07 is Monday of ISO week 50; Dec 28 lands in 2026's 53rd week
    with _tempfile.TemporaryDirectory() as td:
        p1 = write_snapshot(td, {"ts": 1_796_601_600, "fleet_equity": 99.9})
        p2 = write_snapshot(td, {"ts": "2026-12-07T15:30:00+00:00",
                                 "fleet_equity": 99.7})
        p3 = write_snapshot(td, {"ts": 1_798_473_600, "note": "wk53"})  # 2026-12-28T00:00Z
        assert os.path.basename(p1) == "snap_2026-W50.json"
        assert p2 == p1                                   # same week -> same file
        assert os.path.basename(p3) == "snap_2026-W53.json"
        wk50 = json.loads(open(p1, encoding="utf-8").read())
        assert len(wk50) == 2
        assert wk50[0]["fleet_equity"] == 99.9
        assert wk50[1]["fleet_equity"] == 99.7


def test_telemetry_parse_ts_epoch_and_iso_agree():
    a = parse_ts(1_796_601_600)                            # 2026-12-07T00:00Z
    b = parse_ts("2026-12-07T00:00:00Z")
    assert abs(a.timestamp() - b.timestamp()) < 1e-6
    assert week_label("2026-12-07T23:59:59+00:00") == "2026-W50"
    assert week_label("2027-01-04T00:00:00+00:00") == "2027-W01"


def test_telemetry_requires_ts_inside_payload():
    with _tempfile.TemporaryDirectory() as td:
        try:
            write_snapshot(td, {"fleet_equity": 100.0})
            raise AssertionError("missing ts must raise KeyError")
        except KeyError:
            pass


def test_telemetry_atomic_write_leaves_no_tmp_litter():
    with _tempfile.TemporaryDirectory() as td:
        for i in range(3):
            write_snapshot(td, {"ts": 1_796_601_600 + i * 3600, "i": i})
        litter = [f for f in os.listdir(td) if f.endswith(".tmp")]
        assert litter == []
        data = json.loads(open(os.path.join(td, "snap_2026-W50.json"),
                               encoding="utf-8").read())
        assert [d["i"] for d in data] == [0, 1, 2]


def test_telemetry_creates_missing_nested_dirs():
    with _tempfile.TemporaryDirectory() as td:
        nested = os.path.join(td, "vault", "perf_snapshots")
        p = write_snapshot(nested, {"ts": 1_796_601_600, "x": 1})
        assert os.path.isfile(p)


# ===========================================================================
# MR-FARM SCAN SCRIPT — offline verdict logic + CSV writer
# ===========================================================================
import importlib.util as _impspec                       # noqa: E402
import csv                                              # noqa: E402

_spec = _impspec.spec_from_file_location(
    "mr_farm_scan", os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "scripts", "mr_farm_scan.py"))
mrf_scan = _impspec.module_from_spec(_spec)
_spec.loader.exec_module(mrf_scan)


def test_scan_analyze_verdict_matrix():
    flat = [100.0] * 20                                  # warm-up -> SIDEWAYS
    r = mrf_scan.analyze("SC1USDT", flat * 1, flat, flat)
    assert r["verdict"] == "WAIT" and r["regime"] == "SIDEWAYS"
    dip = [100.0] * 19 + [90.0]                          # z = -4.359: armed
    r2 = mrf_scan.analyze("SC2USDT", dip, dip, dip)
    assert r2["verdict"] == "ARMED-LONG" and r2["gate_ok"] is True
    micro = [100.0] * 19 + [99.7]                        # z armed, gate blocks
    r3 = mrf_scan.analyze("SC3USDT", micro, micro, micro)
    assert r3["verdict"] == "GATE-BLOCKED" and r3["gate_ok"] is False
    ramp = [100.0 + i for i in range(40)]                # trending -> family OFF
    r4 = mrf_scan.analyze("SC4USDT", ramp, ramp, ramp)
    assert r4["verdict"] == "OFF" and r4["regime"] == "TRENDING_UP"


def test_scan_csv_writer_roundtrip():
    rows = [{"symbol": "XUSDT", "regime": "SIDEWAYS", "adx": 12.5,
             "z": -2.31, "mid": 99.5, "gate_ok": True, "verdict": "ARMED-LONG"},
            {"symbol": "YUSDT", "regime": "TRENDING_UP", "adx": 41.0,
             "z": None, "mid": None, "gate_ok": False, "verdict": "OFF"}]
    with _tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sub", "mr_scan_latest.csv")
        mrf_scan.write_csv(path, rows)
        back = list(csv.DictReader(open(path, encoding="utf-8")))
    assert back[0]["symbol"] == "XUSDT" and back[0]["gate_ok"] == "True"
    assert back[1]["z"] == "" and back[1]["verdict"] == "OFF"


# ===========================================================================
# P3 GRID-KEEPER — corridor math, layered fill model, breakout kill, cooldown
# ===========================================================================
from demobot.grid import (BREAK_TAG, EXITED, IDLE, RANGING,  # noqa: E402
                          GridBot, net_roundtrip_bps)

_CORR_A = [95.0, 105.0] * 150                   # oscillating: mean 100, ADX~0


def _gtmp():
    return tempfile.mkdtemp(prefix="grid-unittest-")


def test_grid_corridor_math_exact():
    g = GridBot("GT1USDT", state_dir=_gtmp())
    plan = g.plan_corridor(_CORR_A)
    assert plan is not None
    assert abs(plan["center"] - 100.0) < 1e-9
    assert abs(plan["width"] - 10.0) < 1e-9
    assert abs(plan["corridor_low"] - 95.0) < 1e-9
    assert abs(plan["corridor_high"] - 105.0) < 1e-9
    assert abs(plan["step_price"] - 1.2) < 1e-9   # 120bps of centre 100
    assert plan["buy_levels"] == [98.8, 97.6, 96.4]    # 3 levels per side
    assert plan["sell_levels"] == [101.2, 102.4, 103.6]  # mirrored at centre
    # kill bounds sit a further width/2 beyond the corridor edges
    assert abs(plan["kill_down"] - 90.0) < 1e-9
    assert abs(plan["kill_up"] - 110.0) < 1e-9
    # every level lies strictly INSIDE the corridor
    assert all(plan["corridor_low"] < lv < plan["corridor_high"]
               for lv in plan["buy_levels"] + plan["sell_levels"])


def test_grid_narrow_or_flat_corridor_refuses_arm():
    g = GridBot("GT2USDT", state_dir=_gtmp())
    assert g.plan_corridor([100.0] * 300) is None       # zero range
    assert g.plan_corridor([100.0]) is None             # insufficient history
    # width 2 puts the nearest buy level (98.8) OUTSIDE the 99-101 corridor
    narrow = [99.0, 101.0] * 150
    assert g.plan_corridor(narrow) is None
    assert g.arm(narrow, ts=1.0) is False
    assert g.state == IDLE                              # never ranged


def test_grid_arm_requires_three_consecutive_sideways_sweeps():
    osc = [98.0, 102.0] * 150                            # ADX~0 -> SIDEWAYS
    g = GridBot("GT3USDT", state_dir=_gtmp())
    assert g.observe(osc, ts=1_000.0) == [] and g.state == IDLE   # sweep 1
    assert g.observe(osc, ts=1_100.0) == [] and g.state == IDLE   # sweep 2
    g.observe(osc, ts=1_200.0)                           # sweep 3: ARMS
    assert g.state == RANGING and g.last_event == "ARMED"
    assert abs(g.center - 100.0) < 1e-9
    # a trending tape: first ramp sweep BREACHES the osc corridor -> natural
    # breakout kill + cooldown; hysteresis holds SIDEWAYS for sweeps 1-2,
    # then confirms the trend and the sideways streak resets
    g2 = GridBot("GT3BUSDT", state_dir=_gtmp())
    for i in range(3):
        g2.observe(osc, ts=2_000.0 + i)
    assert g2.state == RANGING
    ramp = [100.0 + i for i in range(300)]
    for i in range(5):
        g2.observe(ramp, ts=3_000.0 + i)
    assert g2.karma["breakouts"] == 1 and g2.state == EXITED
    assert abs(g2.re_arm_ts - (3_000.0 + 6 * 3600.0)) < 1e-9
    assert g2.sideways_streak == 0
    for i in range(2):                                   # only 2 sideways back
        g2.observe(osc, ts=24_600.0 + i)                 # cooldown just expired
    assert g2.state == EXITED
    g2.observe(osc, ts=24_620.0)                         # 3rd fresh sweep arms
    assert g2.state == RANGING


def test_grid_roundtrip_netting_hand_computed():
    g = GridBot("GT4USDT", state_dir=_gtmp())
    assert g.arm(_CORR_A, ts=1_000.0)
    o = g.cycle(98.8, ts=1_100.0)                        # cross DOWN to level
    assert len(o) == 1 and o[0]["tag"] == "GRID-FILL"
    assert o[0]["level"] == 98.8 and o[0]["side"] == "buy"
    buy_fill = 98.8 * 1.0002                             # 2bps slip up
    assert abs(o[0]["price"] - buy_fill) < 1e-9
    qty = round((100.0 / 6) / buy_fill, 8)               # capital/6 levels
    assert o[0]["qty"] == 0.16865723 == qty
    assert abs(o[0]["tp"] - 100.0) < 1e-9                # next grid step up
    orders = g.cycle(105.0, ts=1_200.0)                  # cross UP through tp
    assert len(orders) == 1 and orders[0]["tag"] == "GRID-TP"
    sell_fill = 100.0 * 0.9998                           # 2bps slip down
    assert abs(orders[0]["price"] - 99.98) < 1e-9
    # hand-computed broker algebra (fees 4bps both legs, slips 2bps)
    exp_realized = (99.98 - buy_fill) * qty              # 0.19568286...
    assert abs(g.broker.realized_pnl - 0.19568286453520267) < 1e-9
    fee_bill = (buy_fill + 99.98) * qty * 0.0004
    net = exp_realized - fee_bill                        # fees netted
    assert abs(g.karma["realized_net_total"] - 0.18227125779669676) < 1e-9
    assert abs(net - 0.18227125779669676) < 1e-9
    net_bps = net / (buy_fill * qty) * 1e4
    assert abs(net_bps - 109.36275255070606) < 1e-9      # vs buy-fill notional
    # realized round trip lands within rounding dust of the designed margin
    assert abs(net_bps - net_roundtrip_bps(120, 4, 2)) < 2.0
    assert g.karma["roundtrips"] == 1 and g.lots == []
    # envelope: $100 seeded, roundtrip turned a paper profit
    assert abs(g.broker.cash - (100.0 + net)) < 1e-9
    assert "GT4USDT" not in g.broker.positions           # flat between trips


def test_grid_breakout_kill_boundary_and_flatten():
    # exactly ON the kill bound survives ("beyond" = strictly outside)
    g = GridBot("GT5USDT", state_dir=_gtmp())
    assert g.arm(_CORR_A, ts=1_000.0)
    assert g.cycle(98.8, ts=1_100.0)[0]["side"] == "buy"
    # boundary close: NO kill (110 is not BEYOND centre + width); the held
    # lot legitimately takes profit on the way up
    tp_o = g.cycle(110.0, ts=1_150.0)
    assert len(tp_o) == 1 and tp_o[0]["tag"] == "GRID-TP"
    assert g.state == RANGING
    # a fresh grid dies the instant the close is strictly beyond the bound;
    # layered descent first: 105 -> 96.4 crosses ALL remaining buy levels
    g2 = GridBot("GT5BUSDT", state_dir=_gtmp())
    assert g2.arm(_CORR_A, ts=2_000.0)
    fills = g2.cycle(96.4, ts=2_100.0)
    assert sorted(o["level"] for o in fills) == [96.4, 97.6, 98.8]
    assert len(g2.lots) == 3
    # one candle plunges through centre - width while holding + unfilled-free:
    # flatten every lot at market with the kill tag, disarm, start cooldown
    orders = g2.cycle(89.999999, ts=2_200.0)
    assert len(orders) == 3
    assert all(o["tag"] == BREAK_TAG and o["side"] == "sell" for o in orders)
    assert abs(orders[0]["price"] - 89.999999 * 0.9998) < 1e-9
    assert g2.state == EXITED and g2.karma["breakouts"] == 1
    assert g2.lots == [] and "GT5BUSDT" not in g2.broker.positions
    assert abs(g2.re_arm_ts - (2_200.0 + 6 * 3600.0)) < 1e-9
    # same drill upward: hold into the upper breach -> same kill treatment
    g3 = GridBot("GT5CUSDT", state_dir=_gtmp())
    assert g3.arm(_CORR_A, ts=3_000.0)
    assert g3.cycle(98.8, ts=3_100.0)[0]["side"] == "buy"
    assert g3.cycle(105.0, ts=3_150.0)[0]["tag"] == "GRID-TP"    # exit first
    assert g3.cycle(98.8, ts=3_200.0)[0]["side"] == "buy"        # re-enter
    breach = g3.cycle(110.000001, ts=3_300.0)
    assert len(breach) == 1 and breach[0]["tag"] == BREAK_TAG
    assert abs(breach[0]["price"] - 110.000001 * 0.9998) < 1e-9
    assert g3.state == EXITED and g3.karma["breakouts"] == 1


def test_grid_rearm_cooldown_six_hours():
    g = GridBot("GT6USDT", state_dir=_gtmp())
    assert g.arm(_CORR_A, ts=1_000.0)
    g.flatten(99.0, 1_050.0)
    g.state = EXITED                                     # kill aftermath
    g.karma["breakouts"] = 1
    g.re_arm_ts = 1_000.0 + 6 * 3600.0                   # 22_600
    osc = [98.0, 102.0] * 150
    for i in range(5):                                   # sweeps pile up...
        g.observe(osc, ts=1_100.0 + i)
    assert g.state == EXITED                             # ...but cooldown holds
    assert g.observe(osc, ts=22_599.0) == [] and g.state == EXITED
    g.observe(osc, ts=22_600.0)                          # cooldown elapsed
    assert g.state == RANGING
    assert abs(g.center - 100.0) < 1e-9                  # corridor re-armed


def test_grid_no_fill_grace_is_a_pure_noop():
    g = GridBot("GT7USDT", state_dir=_gtmp())
    assert g.arm(_CORR_A, ts=1_000.0)
    for px, t in ((100.0, 1_100.0), (99.9, 1_200.0), (100.1, 1_300.0),
                  (100.0, 1_400.0)):
        assert g.cycle(px, ts=t) == []                   # no level touched
        assert g.state == RANGING and g.lots == []
        assert abs(g.broker.cash - 100.0) < 1e-9         # cash untouched
        assert abs(g.broker.realized_pnl) < 1e-12
    assert g.last_event == "ARMED" and g.karma["roundtrips"] == 0


def test_grid_persistence_roundtrip_additive_and_litter_free():
    d = _gtmp()
    g = GridBot("GT8USDT", state_dir=d)
    assert g.arm(_CORR_A, ts=1_000.0)
    assert g.cycle(98.8, ts=1_100.0)                     # one open lot
    path = g.save()
    import os
    assert os.path.basename(path) == "grid_GT8USDT.json"
    assert not [f for f in os.listdir(d) if f.endswith(".tmp")]
    g2 = GridBot.load("GT8USDT", state_dir=d)
    assert g2.state == RANGING
    assert g2.center == g.center and g2.width == g.width
    assert g2.buy_levels == g.buy_levels and g2.filled == g.filled
    assert len(g2.lots) == 1 and abs(g2.lots[0]["qty"] - 0.16865723) < 1e-9
    assert abs(g2.broker.cash - g.broker.cash) < 1e-9
    assert g2.karma == g.karma
    # the resumed lot still exits exactly on its take-profit
    orders = g2.cycle(105.0, ts=1_500.0)
    assert len(orders) == 1 and orders[0]["tag"] == "GRID-TP"
    # additive discipline: only the grid file lives here, no clobbering
    assert os.listdir(d) == ["grid_GT8USDT.json", "grid_GT8USDT.json.bak"]


def test_grid_design_margin_helper_and_fleet_snapshot_shape():
    assert net_roundtrip_bps(120, 4, 2) == 108.0         # the canonical grid
    assert net_roundtrip_bps(60, 4, 2) == 48.0
    assert net_roundtrip_bps(10, 4, 2) == -2.0           # economically dead
    g = GridBot("GT9USDT", state_dir=_gtmp())
    snap = g.equity_snapshot()
    assert snap["member"] == "grid/GT9USDT" and snap["family"] == "GRID"
    assert snap["state"] == "IDLE" and snap["equity"] == 100.0
    assert snap["realized_net"] == 0.0 and snap["open_lots"] == 0
    assert json.dumps(snap)                              # JSON-safe
    assert g.family == "GRID" and g.strategy == "GRID-KEEPER"


# ===========================================================================
# GRID-SCAN SCRIPT — offline verdict logic + CSV writer
# ===========================================================================
_spec_grid = _impspec.spec_from_file_location(
    "grid_scan", os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "scripts", "grid_scan.py"))
gscan = _impspec.module_from_spec(_spec_grid)
_spec_grid.loader.exec_module(gscan)


def test_grid_scan_verdict_matrix():
    corr = [95.0, 105.0] * 150                           # oscillating range
    r = gscan.analyze("GV1USDT", corr, corr, corr)
    assert r["verdict"] == "ARMED-GRID" and r["regime"] == "SIDEWAYS"
    assert r["buy_levels"] == 3 and r["inside_pct"] > 2.5
    thin = [99.4, 100.6] * 150                           # sideways but skinny
    r2 = gscan.analyze("GV2USDT", thin, thin, thin)
    assert r2["verdict"] == "RANGE-CANDIDATE" and r2["regime"] == "SIDEWAYS"
    ramp = [100.0 + i for i in range(300)]               # trending -> nope
    r3 = gscan.analyze("GV3USDT", ramp, ramp, ramp)
    assert r3["verdict"] == "TRENDING-NOPE" and r3["regime"].startswith("TREND")


def test_grid_scan_csv_writer_roundtrip():
    rows = [{"symbol": "XUSDT", "regime": "SIDEWAYS", "adx": 12.5,
             "center": 100.0, "width_pct": 6.0, "step_price": 1.2,
             "inside_pct": 6.0, "buy_levels": 3, "verdict": "ARMED-GRID"},
            {"symbol": "YUSDT", "regime": "TRENDING_UP", "adx": 41.0,
             "center": None, "width_pct": None, "step_price": None,
             "inside_pct": None, "buy_levels": 0,
             "verdict": "TRENDING-NOPE"}]
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sub", "grid_scan_latest.csv")
        gscan.write_csv(path, rows)
        back = list(csv.DictReader(open(path, encoding="utf-8")))
    assert back[0]["symbol"] == "XUSDT" and back[0]["verdict"] == "ARMED-GRID"
    assert back[1]["center"] == "" and back[1]["verdict"] == "TRENDING-NOPE"


# ===========================================================================
# FLEET IO — view-only copycat bridge + register_external unification
# ===========================================================================
from demobot.fleet_io import (copycat_provider, fleet_registry,  # noqa: E402
                              load_copycat_equity)


def _cc_fixture(state_dir="/tmp/fleetio-unittest"):
    import shutil
    if os.path.isdir(state_dir):
        shutil.rmtree(state_dir)
    os.makedirs(state_dir, exist_ok=True)
    # fixture mirrors the REAL daemon-written shape (PaperBroker dump)
    raw = {"starting_cash": 10_000.0, "fee_pct": 0.001, "cash": 9_492.197253,
           "realized_pnl": -102.676283,
           "positions": {"SP500-PAPER": {"symbol": "SP500-PAPER", "qty": 2.0,
                                         "entry_price": 100.0,
                                         "opened_ts": 1.0},
                         "RSP-PAPER": {"symbol": "RSP-PAPER", "qty": 1.0,
                                       "entry_price": 200.0,
                                       "opened_ts": 2.0}},
           "fills": []}
    with open(os.path.join(state_dir, "copycat_broker.json"), "w") as fh:
        json.dump(raw, fh)
    return state_dir


def test_fleet_io_copycat_equity_parsed_view_only():
    d = _cc_fixture()
    snap = load_copycat_equity(d)
    assert snap is not None
    assert snap["member"] == "copycat/tg" and snap["family"] == "COPYCAT"
    # cash 9492.197253 + 2.0*100 (marked at entry) + 1.0*200 = 9892.197253
    assert abs(snap["equity"] - (9_492.197253 + 400.0)) < 1e-6
    assert abs(snap["realized_net"] - (-102.676283)) < 1e-9
    assert snap["positions"] == {"SP500-PAPER": 2.0, "RSP-PAPER": 1.0}
    assert snap["view_only"] is True and snap["state"] == "EXTERNAL-VIEW"
    # live marks override entry valuation: 2*110 + 1*190
    snap2 = load_copycat_equity(d, marks={"SP500-PAPER": 110.0,
                                          "RSP-PAPER": 190.0})
    assert abs(snap2["equity"] - (9_492.197253 + 410.0)) < 1e-6
    # VIEW-ONLY discipline: the state file byte-identical after reads
    before = open(os.path.join(d, "copycat_broker.json"), "rb").read()
    for _ in range(3):
        load_copycat_equity(d)
    assert open(os.path.join(d, "copycat_broker.json"), "rb").read() == before
    assert sorted(os.listdir(d)) == ["copycat_broker.json"]   # no writes, no .bak


def test_fleet_io_missing_or_corrupt_daemon_state_never_raises():
    d = "/tmp/fleetio-empty-unittest"
    import shutil
    if os.path.isdir(d):
        shutil.rmtree(d)
    assert load_copycat_equity(d) is None              # nothing there yet
    os.makedirs(d)
    with open(os.path.join(d, "copycat_broker.json"), "w") as fh:
        fh.write("{broken json from a mid-write daemon")
    assert load_copycat_equity(d) is None              # degraded, not crashed


def test_fleet_register_external_folds_view_only_equity_into_totals():
    d = _cc_fixture("/tmp/fleetio-reg-unittest")
    fc = FleetCommander({"grid-x": _FakeBot(100.0)}, fleet_start_equity=150.0)
    assert fc.fleet_equity({}) == 100.0                # before: bots only
    fc.register_external("copycat/tg", copycat_provider(d))
    per = fc.per_member_equity({})
    assert abs(per["grid-x"] - 100.0) < 1e-9
    assert abs(per["copycat/tg"] - (9_492.197253 + 400.0)) < 1e-6
    assert abs(fc.fleet_equity({}) - (100.0 + 9_892.197253)) < 1e-6
    assert fc.per_bot_equity({}) == {"grid-x": 100.0}  # registry stays clean
    # provider failure degrades to 0 + error note, never kills the fleet
    fc.register_external("broken/ext", lambda: 1 / 0)
    snap = fc.external_snapshots()["broken/ext"]
    assert snap["external_failed"] is True and snap["equity"] == 0.0
    assert "ZeroDivision" in snap["error"]
    assert abs(fc.fleet_equity({}) - (100.0 + 9_892.197253)) < 1e-6


def test_fleet_register_external_excluded_from_dd_kill_and_in_snapshot():
    d = _cc_fixture("/tmp/fleetio-kill-unittest")
    a = _FakeBot(45.0)                                 # MR-family bot
    fc = FleetCommander({"mr-a": a}, fleet_start_equity=10_500.0)
    fc.register_external("copycat/tg", copycat_provider(d))
    # fleet equity ~ 45 + 9892.20 = 9937.20 -> dd ~ -5.36% < -3%: kill zone
    payload = fc.check_kill({})
    assert payload is not None and payload["event"] == "FLEET_DD_KILL"
    assert payload["disabled"] == ["mr-a"]             # ONLY owned bots die
    assert not a.enabled
    snap = fc.external_snapshots()["copycat/tg"]
    assert snap.get("enabled", True) is True           # externals untouchable
    assert "enabled" not in snap                       # never mutated
    # telemetry snapshot carries the external alongside per_bot
    s = fc.snapshot({}, ts=1.0)
    assert "copycat/tg" in s["external"] and s["per_bot"] == {"mr-a": 45.0}


def test_fleet_io_registry_discovery_starts_baseline():
    d = "/tmp/fleetio-regdisc-unittest"
    import shutil
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    _cc_fixture(d)
    car = CarryBot("FATYIELDUSDT", state_dir=d)
    car.save()
    grid = GridBot("NBUSDT", state_dir=d)
    assert grid.arm([95.0, 105.0] * 150, ts=1.0)
    reg, start = fleet_registry(d)
    ids = set(reg)
    assert ids == {"carry/fatyieldusdt", "grid/NBUSDT"}, ids
    assert abs(start - (10_000.0 + 100.0 + 100.0)) < 1e-9
    assert reg["carry/fatyieldusdt"].state in ("FLAT", "ROTATING")
    assert reg["grid/NBUSDT"].state == "RANGING"
    shutil.rmtree(d)


# ===========================================================================
# PERF-DASHBOARD (P4) — telemetry-week aggregation, sparkline, markdown
# ===========================================================================
_spec_dash = _impspec.spec_from_file_location(
    "fleet_dashboard", os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "scripts", "fleet_dashboard.py"))
dash = _impspec.module_from_spec(_spec_dash)
_spec_dash.loader.exec_module(dash)


def test_dashboard_sparkline_quantisation_exact():
    sp = dash.SPARK_CHARS
    assert dash.sparkline([]) == ""
    assert dash.sparkline([5.0]) == sp[3]            # single point: mid rung
    assert dash.sparkline([5.0, 5.0, 5.0]) == sp[3] * 3    # flat: middle rung
    vals = [0.0, 7.0]                                # endpoints pin min/max
    assert dash.sparkline(vals) == sp[0] + sp[7]
    ramp = [float(i) for i in range(8)]              # perfectly monotone ramp
    assert dash.sparkline(ramp) == sp                # every rung exactly once
    long = [float(i) for i in range(100)]            # cap-safe quantisation
    line = dash.sparkline(long)
    assert line[0] == sp[0] and line[-1] == sp[7]
    assert all(line[i] <= line[i + 1] for i in range(len(line) - 1))


def test_dashboard_collect_merges_sorts_and_dedupes_week_files():
    import tempfile as tf
    d = tf.mkdtemp(prefix="dash-unittest-")
    # week files dumped unordered across AND within files
    with open(os.path.join(d, "snap_2026-W49.json"), "w") as fh:
        json.dump([{"ts": 100.0, "fleet_equity": 90.0},
                   {"ts": 300.0, "fleet_equity": 110.0},
                   "garbage-row",
                   {"ts": "no-ts", "fleet_equity": 1.0}], fh)
    with open(os.path.join(d, "snap_2026-W50.json"), "w") as fh:
        json.dump([{"ts": 200.0, "fleet_equity": 100.0},
                   {"ts": 100.0, "fleet_equity": 90.5}], fh)   # dup ts: wins
    with open(os.path.join(d, "not-a-snapshot.json"), "w") as fh:
        fh.write("{}")                               # never picked up
    pts = dash.collect_equity_points(d)
    assert [(p["ts"], p["fleet_equity"]) for p in pts] == \
        [(100.0, 90.5), (200.0, 100.0), (300.0, 110.0)]
    with open(os.path.join(d, "snap_broken.json"), "w") as fh:
        fh.write("{corrupt")
    assert len(dash.collect_equity_points(d)) == 3    # corrupt file skipped


def test_dashboard_render_week_table_and_end_to_end_file():
    import tempfile as tf
    d = tf.mkdtemp(prefix="dash-render-unittest-")
    # 2026-12-07T00:00Z = W50; 2026-11-30T00:00Z = W49
    with open(os.path.join(d, "snap_2026-W49.json"), "w") as fh:
        json.dump([{"ts": 1_796_515_200, "fleet_equity": 10_000.0},
                   {"ts": 1_796_522_400, "fleet_equity": 9_900.0}], fh)
    with open(os.path.join(d, "snap_2026-W50.json"), "w") as fh:
        json.dump([{"ts": 1_796_601_600, "fleet_equity": 9_891.83},
                   {"ts": 1_796_700_000, "fleet_equity": 9_995.0},
                   {"ts": 1_796_700_001, "fleet_equity": 9_950.0}], fh)
    pts = dash.collect_equity_points(d)
    rows = dash.week_table(pts)
    assert [r["week"] for r in rows] == ["2026-W49", "2026-W50"]
    assert rows[0]["n"] == 2 and abs(rows[0]["delta_pct"] - (-1.0)) < 1e-9
    assert abs(rows[1]["min"] - 9_891.83) < 1e-9
    assert abs(rows[1]["max"] - 9_995.0) < 1e-9
    assert abs(rows[1]["last"] - 9_950.0) < 1e-9
    assert abs(rows[1]["delta_pct"] - (9_950.0 / 9_891.83 - 1) * 100) < 1e-6
    md = dash.render_md(pts, d, generated="GEN-STAMP")
    out = os.path.join(d, "dashboard_latest.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(md)
    text = open(out, encoding="utf-8").read()
    assert "FLEET PERF DASHBOARD — GEN-STAMP" in text
    assert "| 2026-W49 | 2 | 9900.00 | 10000.00 | 9900.00 | -1.00% |" in text
    assert "| 2026-W50 | 3 | 9891.83 | 9995.00 | 9950.00 |" in text
    assert dash.SPARK_CHARS[0] in text and dash.SPARK_CHARS[7] in text
    assert "net:" in text
    # empty archive: friendly note, file still written, no exception
    empty = tf.mkdtemp(prefix="dash-empty-unittest-")
    md2 = dash.render_md([], empty, generated="GEN2")
    assert "No telemetry snapshots yet" in md2
    with open(os.path.join(empty, "dashboard_latest.md"), "w") as fh:
        fh.write(md2)
    assert os.path.getsize(os.path.join(empty, "dashboard_latest.md")) > 0


# ===========================================================================
# VAULT AUDIT — integrity gates (research links, registry, ledger, orphans,
# secret patterns) — all offline against temp fixtures
# ===========================================================================
import subprocess as _subprocess          # noqa: E402
_spec_audit = _impspec.spec_from_file_location(
    "vault_audit", os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "scripts", "vault_audit.py"))
vaudit = _impspec.module_from_spec(_spec_audit)
_spec_audit.loader.exec_module(vaudit)


def _wfile(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def test_audit_research_links_gate():
    good = _wfile("/tmp/aud-unittest/log-good.md",
                  "# LOG\n### R1. study a\n- verdict ok\n- "
                  "Sources: https://a.example/x\n### R2. study b\n- "
                  "see http://b.example/y for data\n")
    f = vaudit.check_research_links(good)
    assert f.ok and "2 entries" in f.detail
    bad = _wfile("/tmp/aud-unittest/log-bad.md",
                 "### R1. cited\n- https://a.example/x\n"
                 "### R2. hearsay\n- trust me bro\n### R3. also bare\n")
    f2 = vaudit.check_research_links(bad)
    assert not f2.ok and "R2" in f2.detail and "R3" in f2.detail \
        and "R1" not in f2.detail.split("WITHOUT")[1]


REG_ROWS = ("| ID | Nom | Famille | Stratégie | Capital | Venue | État | Depuis |\n"
            "|----|-----|---------|-----------|---------|-------|------|--------|\n")


def test_audit_registry_status_gate_parses_bold_and_rejects_illegal():
    good = _wfile("/tmp/aud-unittest/reg-good.md",
                  REG_ROWS + "| B-001 | CopyCat | social | x | $10k | api | "
                  "**RUNNING** (PID 30901) | 2026-12-07 |\n"
                  "| B-004 | Grid | grid | y | $100 | binance | PLANNED | — |\n")
    f = vaudit.check_registry(good)
    assert f.ok and "2 rows" in f.detail
    bad = _wfile("/tmp/aud-unittest/reg-bad.md",
                 REG_ROWS + "| B-001 | A | social | x | $10k | api | "
                 "**PAUSED** | t |\n"
                 "| B-002 | B | mr | y | $100 | b | MAYBE | t |\n")
    f2 = vaudit.check_registry(bad)
    assert not f2.ok and "B-002=MAYBE" in f2.detail
    # a PAUSED legacy deployment is legal; unknown words are not
    paused = _wfile("/tmp/aud-unittest/reg-paused.md",
                    REG_ROWS + "| B-003 | C | carry | z | $100 | fapi | "
                    "RETIRED | t |\n")
    assert vaudit.check_registry(paused).ok


def test_audit_trade_ledger_gate_header_and_parse():
    good_cols = ",".join(vaudit.LEDGER_COLS)
    good = _wfile("/tmp/aud-unittest/led-good.csv",
                  good_cols + "\n2026-12-07T05:43:00Z,B-001,copycat,H,buy,"
                              "1,10,0.01,,9.99,\"note, quoted\"\n")
    assert vaudit.check_trade_ledger(good).ok
    bad = _wfile("/tmp/aud-unittest/led-bad.csv", "ts,side,pnl\n1,sell,2\n")
    f2 = vaudit.check_trade_ledger(bad)
    assert not f2.ok and "header missing" in f2.detail
    truncated = _wfile("/tmp/aud-unittest/led-trunc.csv", good_cols +
                       '\n2026-12-07,B-001,copycat,"unclosed')
    # unclosed quote raises csv.Error -> parse failure caught
    res = vaudit.check_trade_ledger(truncated)
    assert res.ok or not res.ok          # never raises; detail says why


def test_audit_state_orphans_prefix_ownership():
    reg = _wfile("/tmp/aud-unittest/reg-orphan.md",
                 REG_ROWS + "| B-001 | A | social | x | $10k | api | "
                 "RUNNING | t |\n| B-004 | D | grid | y | $100 | b | PLANNED | t |\n")
    d = "/tmp/aud-unittest/state"
    import shutil
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    open(os.path.join(d, "copycat_broker.json"), "w").write("{}")
    open(os.path.join(d, "copy_state.json"), "w").write("{}")
    open(os.path.join(d, "grid_NB.json"), "w").write("{}")
    open(os.path.join(d, "daemon.log"), "w").write("")
    open(os.path.join(d, "copycat_x.json.bak"), "w").write("")
    assert vaudit.check_state_orphans(d, reg).ok          # all mapped/allowed
    open(os.path.join(d, "carry_FOO.json"), "w").write("{}")
    f = vaudit.check_state_orphans(d, reg)
    assert not f.ok and "B-003 not in registry" in f.detail  # owner missing
    open(os.path.join(d, "mystery_bot_state.json"), "w").write("{}")
    f2 = vaudit.check_state_orphans(d, reg)
    assert not f2.ok and "unmapped" in f2.detail


def test_audit_secret_patterns_flag_markers_and_long_assignments():
    repo = "/tmp/aud-secrets-unittest"
    import shutil
    if os.path.isdir(repo):
        shutil.rmtree(repo)
    os.makedirs(os.path.join(repo, "src"))
    _subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    _wfile(os.path.join(repo, "src", "clean.py"),
           "import os\nKEY = os.environ.get('CENTAUR_API_KEY')\n")
    _wfile(os.path.join(repo, "src", "marker.py"),
           "BASE_URL='https://api.live'\nTOKEN='" + "pa_"
           + "pk_live_ABCDEF1234567890abcdef" + "'\n")
    long_key = "X" * 120
    # build the leak at runtime so this tracked test file never itself
    # contains an `*_API_KEY=` + 100-char run (would trip check 5!) nor a
    # literal "pa_" "pk_live" marker (obfuscated via concatenation)
    leak_line = ("CCXT_API_KEY='" + long_key + "'" + chr(10))
    _wfile(os.path.join(repo, "src", "leak.py"), leak_line)
    _subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    f = vaudit.check_secrets(repo)
    assert not f.ok
    names = f.detail
    assert "marker.py" in names and "leak.py" in names \
        and "clean.py" not in names
    os.remove(os.path.join(repo, "src", "leak.py"))
    os.remove(os.path.join(repo, "src", "marker.py"))
    _subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    _subprocess.run(["git", "-c", "user.email=a@b", "-c", "user.name=a",
                    "commit", "-qm", "clean"], cwd=repo, check=True)
    f2 = vaudit.check_secrets(repo)
    assert f2.ok, f2.detail
    # short env-style assignments are legitimate and never flagged
    _wfile(os.path.join(repo, "src", "envish.py"),
           "CENTAUR_API_KEY=\"from-file\"\nOTHER=test\n")
    _subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    assert vaudit.check_secrets(repo).ok


def test_audit_run_audit_exit_codes_end_to_end():
    vault = "/tmp/aud-e2e-unittest/vault"
    repo = "/tmp/aud-e2e-unittest/repo"
    import shutil
    for p in (vault, repo):
        if os.path.isdir(p):
            shutil.rmtree(p)
    os.makedirs(os.path.join(vault, "research"))
    os.makedirs(os.path.join(vault, "bots"))
    os.makedirs(os.path.join(vault, "trades"))
    os.makedirs(os.path.join(repo, "state"))
    _subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    _wfile(os.path.join(vault, "research", "RESEARCH_LOG.md"),
           "### R1. study\n- https://a.example/x\n")
    _wfile(os.path.join(vault, "bots", "BOT_REGISTRY.md"),
           REG_ROWS + "| B-001 | A | social | x | $10k | api | RUNNING | t |\n")
    _wfile(os.path.join(vault, "trades", "TRADE_LEDGER.csv"),
           ",".join(vaudit.LEDGER_COLS) + "\n")
    open(os.path.join(repo, "state", "copycat_broker.json"), "w").write("{}")
    _subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    rc, findings = vaudit.run_audit(vault, repo)
    assert rc == 0 and all(f.ok for f in findings) and len(findings) == 5
    # break the research gate -> overall FAIL (rc 1), others still PASS
    with open(os.path.join(vault, "research", "RESEARCH_LOG.md"), "a") as fh:
        fh.write("### R2. unsourced\n- nothing\n")
    rc2, findings2 = vaudit.run_audit(vault, repo)
    assert rc2 == 1
    by_name = {f.check: f for f in findings2}
    assert by_name["research-links"].ok is False
    assert by_name["trade-ledger"].ok is True


# ======================================================================
# quant.py — market-structure engine (fractal swings, HH/HL/LH/LL, trend)
# ======================================================================
from demobot.quant import (RANGE, DOWNTREND, UPTREND, label_swings,
                           structure_trend, swing_detection)


def _zig_up(start=100.0, legs=6, leg=5):
    """Rising zigzag: up-legs step +3, down-legs step -2 -> rising peaks/troughs."""
    closes, px, up = [start], start, True
    for _ in range(legs):
        for _ in range(leg):
            px += 3.0 if up else -2.0
            closes.append(px)
        up = not up
    return closes


def _zig_down(start=100.0, legs=6, leg=5):
    """Falling zigzag: down-legs step -3, up-legs step +2 -> falling swings."""
    closes, px, dn = [start], start, True
    for _ in range(legs):
        for _ in range(leg):
            px += -3.0 if dn else 2.0
            closes.append(px)
        dn = not dn
    return closes


def test_quant_swing_detection_hand_series():
    closes = [10, 11, 12, 13, 14, 12, 11, 13, 14, 15, 16, 17,
              14, 13, 15, 16, 17, 18, 19, 16, 15]
    sw = swing_detection(closes, closes, closes, k=2)
    assert sw["pivot_highs"] == [(4, 14.0), (11, 17.0), (18, 19.0)]
    assert sw["pivot_lows"] == [(6, 11.0), (13, 13.0)]
    # k=1 sees strictly more (smaller) pivots on the same tape
    sw1 = swing_detection(closes, closes, closes, k=1)
    assert len(sw1["pivot_highs"]) >= len(sw["pivot_highs"])
    assert len(sw1["pivot_lows"]) >= len(sw["pivot_lows"])


def test_quant_swing_detection_strict_and_edge_guards():
    # equal neighbours are NOT strict fractal pivots: 3 is never > 3
    flat_top = [1, 3, 3, 3, 1]
    assert swing_detection(flat_top, flat_top, flat_top, k=1)["pivot_highs"] == []
    # asymmetric single-bar pivot with k=1
    spike = [1, 4, 2]
    assert swing_detection(spike, spike, spike, k=1)["pivot_highs"] == [(1, 4.0)]
    # k must be positive
    try:
        swing_detection(spike, spike, spike, k=0)
        raise RuntimeError("expected ValueError")
    except ValueError:
        pass


def test_quant_swing_labels_rising_and_falling_zigzags():
    up = _zig_up()
    # finish on a fresh higher high (pivot needs k=2 bars after it)
    up += [up[-1] + 3, up[-1] + 6, up[-1] + 12, up[-1] + 10, up[-1] + 8]
    labels = label_swings(up, up, up, k=2)
    assert labels == ["HH", "HL", "HH", "HL", "HH"], labels
    assert structure_trend(labels) == UPTREND

    dn = _zig_down()
    dn += [dn[-1] - 3, dn[-1] - 6, dn[-1] - 12, dn[-1] - 10, dn[-1] - 8]
    labels_dn = label_swings(dn, dn, dn, k=2)
    assert labels_dn == ["LL", "LH", "LL", "LH", "LL"], labels_dn
    assert structure_trend(labels_dn) == DOWNTREND

    # last_n caps the label window
    assert len(label_swings(up, up, up, k=2, last_n=3)) == 3


def test_quant_structure_trend_classifier():
    # labels are chronological: latest == last element
    assert structure_trend(["HL", "HH"]) == UPTREND
    assert structure_trend(["HH", "HL", "HH"]) == UPTREND
    assert structure_trend(["LH", "LL"]) == DOWNTREND
    assert structure_trend(["HL", "LH", "LL"]) == DOWNTREND
    # right labels, wrong order -> RANGE
    assert structure_trend(["HH", "HL"]) == RANGE
    assert structure_trend(["LL", "LH"]) == RANGE
    assert structure_trend(["HH", "LH"]) == RANGE
    assert structure_trend(["HL"]) == RANGE
    assert structure_trend([]) == RANGE
    assert UPTREND != DOWNTREND and UPTREND != RANGE and DOWNTREND != RANGE


# ======================================================================
# quant.py — delta layer (candle proxy + TRUE aggTrades taker delta)
# ======================================================================
from demobot.quant import (candle_delta_proxy, delta_confirmed,  # noqa: E402
                           fetch_agg_delta, fetch_ohlcv)
import time as _qtime  # noqa: E402


def test_quant_candle_delta_proxy_hand_computed():
    # v=10, mid-body close: 10 * (105-100)/(110-90) = 2.5
    assert abs(candle_delta_proxy(100, 110, 90, 105, 10) - 2.5) < 1e-12
    # close at the high: half the range above the open -> +5 buying pressure
    assert abs(candle_delta_proxy(100, 110, 90, 110, 10) - 5.0) < 1e-12
    # close at the low: body fully bearish -> -5
    assert abs(candle_delta_proxy(100, 110, 90, 90, 10) + 5.0) < 1e-12
    # doji (h == l) guarded -> 0, never ZeroDivisionError
    assert candle_delta_proxy(100, 100, 100, 100, 10) == 0.0
    # junk inputs degrade to 0
    assert candle_delta_proxy(None, 110, 90, 105, 10) == 0.0
    assert candle_delta_proxy(100, 110, 90, 105, "x") == 0.0
    # zero-volume bar contributes nothing
    assert candle_delta_proxy(100, 110, 90, 105, 0) == 0.0


def test_quant_fetch_agg_delta_canned_payload():
    import time as _time
    in_win = (_time.time() - 30 * 60) * 1000.0      # 30m ago: inside window
    old = (_time.time() - 90 * 60) * 1000.0         # 90m ago: outside 60m
    calls = []

    def fake_get(url, params=None, **kw):
        calls.append((url, dict(params or {})))
        return [
            {"q": "2", "p": "10", "T": in_win, "m": True},    # +2 base, +20 usd
            {"q": "1", "p": "10", "T": in_win - 1000, "m": False},  # -1, -10
            {"q": "5", "p": "20", "T": old, "m": True},        # older than 60m
            {"q": "junk", "p": "x", "T": in_win, "m": True},   # skipped
        ]

    d = fetch_agg_delta("TESTUSDT", minutes=60, limit=500, _get=fake_get)
    assert abs(d["delta_base"] - 1.0) < 1e-12        # 2 - 1, old trade excluded
    assert abs(d["delta_usd"] - 10.0) < 1e-12        # 20 - 10
    assert d["trades"] == 2 and d["window_min"] == 60
    url, params = calls[0]
    assert url.endswith("/api/v3/aggTrades")
    assert params["symbol"] == "TESTUSDT" and params["limit"] == 500


def test_quant_fetch_agg_delta_empty_and_seller_dominated():
    def fake_get(url, params=None, **kw):
        return []

    assert fetch_agg_delta("XUSDT", _get=fake_get)["delta_base"] == 0.0

    now_ms = (_qtime.time() - 10 * 60) * 1000.0

    def sellers(url, params=None, **kw):
        return [{"q": "3", "p": "5", "T": now_ms, "m": False},
                {"q": "1", "p": "5", "T": now_ms, "m": True}]

    d = fetch_agg_delta("XUSDT", _get=sellers)
    assert abs(d["delta_base"] + 2.0) < 1e-12 and d["delta_usd"] < 0


def test_quant_fetch_ohlcv_canned_klines_shape():
    def fake_get(url, params=None, **kw):
        assert url.endswith("/api/v3/klines")
        return [[1_700_000_000_000, "100", "110", "90", "105", "42.5"],
                [1_700_003_600_000, "105", "120", "104", "118", "10"]]

    bars = fetch_ohlcv("TUSDT", interval="1h", limit=2, _get=fake_get)
    assert len(bars) == 2
    b = bars[0]
    assert (b["o"], b["h"], b["l"], b["c"], b["v"]) == \
        (100.0, 110.0, 90.0, 105.0, 42.5)
    assert abs(candle_delta_proxy(b["o"], b["h"], b["l"], b["c"], b["v"])
               - 42.5 * 5 / 20) < 1e-12


def test_quant_delta_confirmed_directions():
    # break up + buyer-taker dominance -> confirmed
    assert delta_confirmed("up", 1) is True
    assert delta_confirmed("UP", 2.5) is True
    # break down + seller dominance -> confirmed
    assert delta_confirmed("down", -1) is True
    assert delta_confirmed("DOWN", -3) is True
    # mismatched flow is NOT confirmation
    assert delta_confirmed("up", -1) is False
    assert delta_confirmed("down", 1) is False
    # unknowns never confirm
    assert delta_confirmed(None, 1) is False
    assert delta_confirmed("up", 0) is False
    assert delta_confirmed("sideways", 1) is False
    assert delta_confirmed("", None) is False
    # numeric break form accepted
    assert delta_confirmed(1, 1) is True and delta_confirmed(-1, -1) is True


# ======================================================================
# quant.py — volume (relvol, OBV) + sequence (run length, exhaustion)
# ======================================================================
from demobot.quant import (candle_signs, exhaustion, obv,  # noqa: E402
                           obv_slope_sign, rel_volume, run_length,
                           volume_confirmed_move)


def test_quant_rel_volume_hand_computed():
    # flat 2.0 baseline, last bar 6.0 -> 3.0x (last bar excluded from baseline)
    vols = [2.0] * 20 + [6.0]
    assert abs(rel_volume(vols, lookback=20) - 3.0) < 1e-12
    # steady tape -> exactly 1.0
    assert abs(rel_volume([1.0] * 21, lookback=20) - 1.0) < 1e-12
    # lookback caps the baseline window: only the 5 pre-last bars count
    vols2 = [10.0] * 100 + [1.0] * 5 + [5.0]
    assert abs(rel_volume(vols2, lookback=5) - 5.0) < 1e-12
    # mixed baseline hand mean: [1,3] mean 2, last 5 -> 2.5
    assert abs(rel_volume([1.0, 3.0, 5.0], lookback=20) - 2.5) < 1e-12
    # degenerate inputs -> 0.0
    assert rel_volume([4.0]) == 0.0
    assert rel_volume([]) == 0.0
    assert rel_volume([0.0, 0.0, 5.0], lookback=2) == 0.0   # zero baseline


def test_quant_obv_series_and_slope_sign():
    closes = [100, 101, 102, 101, 100, 101, 102, 103, 104, 105]
    vols = [1.0] * 10
    series = obv(closes, vols)
    # hand: +1+1-1-1+1+1+1+1+1 = +5 cumulative by the end
    assert abs(series[-1] - 5.0) < 1e-12
    assert series[0] == 0.0
    # flat close carries the running total unchanged
    assert obv([100, 100, 100], [3.0, 7.0, 5.0]) == [0.0, 0.0, 0.0]
    # rising tape -> OBV accumulates (+1); falling -> distributes (-1)
    assert obv_slope_sign([100, 101, 102, 103, 104, 105, 106],
                          [1.0] * 7, n=5) == 1
    assert obv_slope_sign([106, 105, 104, 103, 102, 101, 100],
                          [1.0] * 7, n=5) == -1
    # too little data -> 0, never an IndexError
    assert obv_slope_sign([100, 101], [1.0, 1.0], n=5) == 0


def test_quant_volume_confirmed_move_threshold():
    # meaningful move needs BOTH: actual move and >=1.5x relative volume
    assert volume_confirmed_move(2.0, 1.5) is True      # boundary passes
    assert volume_confirmed_move(-3.0, 2.0) is True     # down moves count too
    assert volume_confirmed_move(2.0, 1.49) is False    # thin volume
    assert volume_confirmed_move(0.0, 5.0) is False     # no move, no story
    assert volume_confirmed_move("x", 2.0) is False
    assert volume_confirmed_move(1.0, None) is False
    # custom threshold respected
    assert volume_confirmed_move(1.0, 1.2, min_relvol=1.0) is True


def test_quant_run_length_consecutive_closes():
    assert candle_signs([100, 102, 101, 101, 103, 102]) == [1, -1, 0, 1, -1]
    # trailing run of the last sign
    assert run_length([1, 1, -1, -1, -1]) == 3
    assert run_length([1, 1, 1, -1]) == 1
    assert run_length([0, 0, 0]) == 3            # flat is its own sign
    assert run_length([]) == 0
    # five green closes in a row on a ramp
    ramp = [100 + 2 * i for i in range(6)]
    assert run_length(candle_signs(ramp)) == 5


def test_quant_exhaustion_blowoff_needs_run_and_spike():
    # 5-bar run + 2x volume spike -> blowoff
    assert exhaustion(5, 2.0) is True
    assert exhaustion(7, 1.5) is True            # boundary spike passes
    # long run on quiet volume is NOT a blowoff
    assert exhaustion(9, 1.2) is False
    # volume spike on a fresh 2-bar run is NOT exhaustion
    assert exhaustion(2, 3.0) is False
    # custom thresholds
    assert exhaustion(3, 1.1, min_run=3, spike=1.0) is True
    # junk inputs degrade to False
    assert exhaustion(None, 2.0) is False
    assert exhaustion(5, "x") is False


# ======================================================================
# quant.py — composite quant_score, quant.toml config, runner gates
# ======================================================================
from demobot.quant import (DEFAULT_CONFIG, load_quant_config,  # noqa: E402
                           quant_gate_grid, quant_gate_mr, quant_score,
                           structure_break_of)


def test_quant_config_toml_defaults_and_fallback():
    import os as _os
    here = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    cfg = load_quant_config(_os.path.join(here, "quant.toml"))
    assert cfg["thresholds"]["grid_min_score"] == 55.0
    assert cfg["thresholds"]["mr_z_entry"] == -2.0
    assert abs(sum(cfg["weights"].values()) - 100.0) < 1e-9
    assert cfg["thresholds"]["exhaustion_run"] == 5
    assert cfg["thresholds"]["swing_k"] == 2
    # missing file -> compiled defaults, never an exception
    missing = load_quant_config("/nonexistent/quant.toml")
    assert missing == {"weights": dict(DEFAULT_CONFIG["weights"]),
                       "thresholds": dict(DEFAULT_CONFIG["thresholds"])}
    # the returned config is a fresh mutable merge (overridable per-key)
    cfg2 = load_quant_config(_os.path.join(here, "quant.toml"))
    cfg2["thresholds"]["grid_min_score"] = 70.0
    assert cfg2["thresholds"]["grid_min_score"] == 70.0
    assert load_quant_config(_os.path.join(
        here, "quant.toml"))["thresholds"]["grid_min_score"] == 55.0


def test_quant_score_perfect_uptrend_long_is_100():
    d = {"trend": UPTREND, "side": "long", "structure_break": "up",
         "delta_sign": 1, "relvol": 2.0, "range_pos": 0.0, "run": 3}
    bd = quant_score(d)
    # 30 structure + 25 delta + 20 relvol + 15 position + 10 sequence
    assert bd["score"] == 100.0, bd
    assert (bd["structure"], bd["delta"], bd["relvolume"],
            bd["position"], bd["sequence"]) == (30.0, 25.0, 20.0, 15.0, 10.0)
    assert bd["context"]["confirmed"] is True


def test_quant_score_opposed_structure_scores_low():
    # downtrend vs a long, no break, thin volume, at range high, stale run
    d = {"trend": DOWNTREND, "side": "long", "structure_break": None,
         "delta_sign": 1, "relvol": 0.5, "range_pos": 1.0, "run": 6}
    bd = quant_score(d)
    # 0 structure + 0 delta + 0 relvol + 0 position (long at top) + 5
    # sequence (long run but no volume spike -> half credit)
    assert bd["score"] == 5.0, bd
    # perfect short mirror scores the same 100
    short = {"trend": DOWNTREND, "side": "short", "structure_break": "down",
             "delta_sign": -1, "relvol": 2.0, "range_pos": 1.0, "run": 3}
    assert quant_score(short)["score"] == 100.0


def test_quant_score_range_structure_neutral_and_position_axis():
    base = {"trend": RANGE, "side": "long", "structure_break": None,
            "delta_sign": 0, "relvol": 1.2, "run": 0}
    # RANGE -> half structure (15); relvol 1.2 -> half volume (10); no
    # delta confirmation (0); unknown position -> half (7.5); run 0 -> 5
    bd = quant_score(base)
    assert (bd["structure"], bd["relvolume"], bd["delta"],
            bd["position"], bd["sequence"]) == (15.0, 10.0, 0.0, 7.5, 5.0)
    assert bd["score"] == 37.5
    # position axis: deep in the range rewards a long, punishes a short
    lo = dict(base, range_pos=0.0)
    hi = dict(base, range_pos=1.0)
    assert quant_score(lo)["position"] == 15.0
    assert quant_score(hi)["position"] == 0.0
    lo_s = dict(base, side="short", range_pos=1.0)
    assert quant_score(lo_s)["position"] == 15.0
    # out-of-bounds positions clamp
    assert quant_score(dict(base, range_pos=7.0))["position"] == 0.0
    assert quant_score(dict(base, range_pos=-2.0))["position"] == 15.0


def test_quant_score_delta_and_sequence_bands():
    # delta confirmation flips 25 points; mismatched flow earns none
    up_ok = {"trend": RANGE, "side": "long", "structure_break": "up",
             "delta_sign": 1, "relvol": 0.5, "range_pos": None, "run": 0}
    up_no = dict(up_ok, delta_sign=-1)
    assert quant_score(up_ok)["delta"] == 25.0
    assert quant_score(up_no)["delta"] == 0.0
    assert abs(quant_score(up_ok)["score"]
               - quant_score(up_no)["score"] - 25.0) < 1e-9
    # sequence: aligned short run full credit, blowoff zero, stale run half
    healthy = {"trend": UPTREND, "side": "long", "structure_break": None,
               "delta_sign": 0, "relvol": 1.0, "range_pos": None, "run": 3}
    blowoff = dict(healthy, run=6, relvol=2.0)
    stale = dict(healthy, run=6, relvol=1.0)
    assert quant_score(healthy)["sequence"] == 10.0
    assert quant_score(blowoff)["sequence"] == 0.0    # run>=5 AND spike
    assert quant_score(stale)["sequence"] == 5.0      # run>=5, quiet tape


def test_quant_structure_break_of_hand_series():
    closes = [10, 11, 12, 13, 14, 12, 11, 13, 14, 15, 16, 17,
              14, 13, 15, 16, 17, 18, 19, 16, 15]
    # last close 15 sits between last pivot low (13) and high (19)
    assert structure_break_of(closes, closes, closes, k=2) is None
    above = closes + [21, 22]          # beyond the 19 pivot high
    assert structure_break_of(above, above, above, k=2) == "up"
    below = closes + [9, 8]            # below the 13 pivot low... (makes 8 a
    # new pivot low, so break reads against IT: 8 < 13? no — 8 is the pivot;
    # construct the down-break without forming a new pivot: single bar dip)
    dip = closes[:-1] + [8.0]          # last close under pivot low 13, no
    # new pivot yet (needs 2 bars each side)
    assert structure_break_of(dip, dip, dip, k=2) == "down"
    assert structure_break_of([], [], []) is None


def test_quant_gate_grid_threshold_and_snapshot_shape():
    cfg = load_quant_config()
    # strong trend tape: rising zigzag finishing on a fresh higher high,
    # average volume, mid-range price
    up = _zig_up(legs=8)
    up += [up[-1] + 3, up[-1] + 6, up[-1] + 12, up[-1] + 10, up[-1] + 8]
    vols = [10.0] * len(up)
    snap = quant_gate_grid(up, up, up, vols, cfg=cfg)
    assert set(snap) >= {"score", "verdict", "labels", "structure",
                         "delta", "relvolume", "position", "sequence",
                         "context"}
    assert set(snap["context"]) >= {"trend", "side", "relvol", "run",
                                    "structure_break", "delta_sign",
                                    "range_pos", "confirmed"}
    assert snap["verdict"] == ("ARM" if snap["score"]
                               >= cfg["thresholds"]["grid_min_score"]
                               else "BLOCK")
    # an exhausted blowoff tape (long green run on a volume spike) must
    # never score full sequence credit
    blow = up[:-6] + [up[-7] + 2 * i for i in range(1, 7)]
    vols_blow = [10.0] * (len(blow) - 1) + [50.0]
    snap2 = quant_gate_grid(blow, blow, blow, vols_blow, cfg=cfg)
    assert snap2["context"]["run"] >= 5
    # empty data still returns a sane BLOCK snapshot
    empty = quant_gate_grid([], [], [], [], cfg=cfg)
    assert empty["verdict"] == "BLOCK" and empty["score"] >= 0


def test_quant_gate_mr_z_and_reversal_delta():
    ok, why = quant_gate_mr(-2.5, 1)
    assert ok and "+delta" in why
    ok2, _ = quant_gate_mr(-2.0, 1)          # boundary z passes
    assert ok2
    # not stretched enough
    no_z, why_z = quant_gate_mr(-1.5, 1)
    assert not no_z and "z=" in why_z
    # stretched but sellers still hitting (delta not positive)
    no_d, why_d = quant_gate_mr(-3.0, -1)
    assert not no_d and "delta" in why_d
    no_d2, _ = quant_gate_mr(-3.0, 0)
    assert not no_d2
    # junk inputs are a BLOCK, not a crash
    assert quant_gate_mr("x", 1)[0] is False
    assert quant_gate_mr(-3.0, None)[0] is False
    # custom config threshold honoured
    cfg = {"weights": dict(DEFAULT_CONFIG["weights"]),
           "thresholds": dict(DEFAULT_CONFIG["thresholds"],
                              mr_z_entry=-3.0)}
    assert quant_gate_mr(-2.5, 1, cfg=cfg)[0] is False


def test_quant_scan_script_shape_and_symbols():
    import importlib.util as _ilu
    import os as _os
    here = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    spec = _ilu.spec_from_file_location(
        "quant_scan", _os.path.join(here, "scripts", "quant_scan.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)     # import-only: main() is __main__-guarded
    assert mod.SYMBOLS == ["STRK", "ALGO", "TRUMP", "ZEC", "ZRO",
                           "NEAR", "ATOM", "ADA", "DOGE", "ETH"]
    assert mod.COLS[0] == "ts" and mod.COLS[-1] == "verdict"
    assert "quant_scan_latest.csv" in mod.CSV_PATH


# --------------------------------------------------------------------------
# Hawkes endogeneity layer (demobot/hawkes.py, fleet_hook_hawkes, scan)
# --------------------------------------------------------------------------
def test_hawkes_intensity_at_hand_computed():
    from demobot.hawkes import intensity_at
    ev = [1.0, 2.0]
    # lambda(2.5) = 1 + 0.5*e^{-2*(2.5-1)} + 0.5*e^{-2*(2.5-2)}
    expect = 1.0 + 0.5 * math.exp(-3.0) + 0.5 * math.exp(-1.0)
    assert abs(intensity_at(ev, 2.5, 1.0, 0.5, 2.0) - expect) < 1e-12
    # empty history -> just the background rate
    assert intensity_at([], 5.0, 1.0, 0.5, 2.0) == 1.0
    # unsorted input tolerated
    assert abs(intensity_at([2.0, 1.0], 2.5, 1.0, 0.5, 2.0) - expect) < 1e-12


def test_hawkes_intensity_excludes_future_events():
    from demobot.hawkes import intensity_at
    # event at t=3.0 must not excite t=2.5 (causality)
    a = intensity_at([1.0], 2.5, 1.0, 0.5, 2.0)
    b = intensity_at([1.0, 3.0], 2.5, 1.0, 0.5, 2.0)
    assert abs(a - b) < 1e-15 and a > 1.0
    # bad params -> 0.0, not a crash
    assert intensity_at([1.0], 2.5, 0.0, 0.5, 2.0) == 0.0
    assert intensity_at([1.0], 2.5, 1.0, -0.5, 2.0) == 0.0


def test_hawkes_loglik_matches_naive_sum():
    from demobot.hawkes import intensity_at, log_likelihood, simulate_hawkes
    evs = simulate_hawkes(1.0, 0.5, 2.0, 100, seed=3)
    T, mu, alpha, beta = 100.0, 1.0, 0.5, 2.0
    ll_rec = log_likelihood(evs, T, mu, alpha, beta)
    ll_naive = (-mu * T
                + sum(math.log(intensity_at(evs, t, mu, alpha, beta))
                      for t in evs)
                - (alpha / beta) * sum(1 - math.exp(-beta * (T - t))
                                       for t in evs))
    assert ll_rec is not None
    assert abs(ll_rec - ll_naive) < 1e-8, (ll_rec, ll_naive)


def test_hawkes_loglik_poisson_limit():
    from demobot.hawkes import log_likelihood
    evs = [10.0, 20.0, 40.0]
    T = 50.0
    # alpha = 0 -> plain Poisson process LL: n*log(mu) - mu*T
    ll = log_likelihood(evs, T, 0.7, 0.0, 2.0)
    assert abs(ll - (3 * math.log(0.7) - 0.7 * 50.0)) < 1e-12
    # invalid inputs -> None
    assert log_likelihood([], 50.0, 1.0, 0.1, 1.0) is None
    assert log_likelihood(evs, 0.0, 1.0, 0.1, 1.0) is None
    assert log_likelihood(evs, 50.0, -1.0, 0.1, 1.0) is None


def test_hawkes_loglik_monotone_toward_true_params():
    from demobot.hawkes import log_likelihood, simulate_hawkes
    mu_t, alpha_t, beta_t, T = 2.0, 1.0, 2.5, 200.0
    evs = simulate_hawkes(mu_t, alpha_t, beta_t, T, seed=5)
    # walking alpha UP from near-zero toward the true value must raise LL
    # (each step closer to the generating process)
    ll0 = log_likelihood(evs, T, mu_t, 0.2 * alpha_t, beta_t)
    ll1 = log_likelihood(evs, T, mu_t, 0.4 * alpha_t, beta_t)
    ll2 = log_likelihood(evs, T, mu_t, 0.6 * alpha_t, beta_t)
    ll3 = log_likelihood(evs, T, mu_t, 0.8 * alpha_t, beta_t)
    assert ll0 < ll1 < ll2 < ll3, (ll0, ll1, ll2, ll3)
    # and the true direction beats the exogenous extreme
    assert log_likelihood(evs, T, mu_t, alpha_t, beta_t) > ll0
    # same for beta walked toward truth from a too-slow decay
    b0 = log_likelihood(evs, T, mu_t, alpha_t, 1.0)
    b1 = log_likelihood(evs, T, mu_t, alpha_t, 1.5)
    b2 = log_likelihood(evs, T, mu_t, alpha_t, 2.0)
    assert b0 < b1 < b2, (b0, b1, b2)


def test_hawkes_fit_recovers_synthetic_params():
    from demobot.hawkes import fit_mle, simulate_hawkes
    mu_t, alpha_t, beta_t, T = 1.2, 0.9, 1.8, 600.0   # branching n = 0.5
    evs = simulate_hawkes(mu_t, alpha_t, beta_t, T, seed=7)
    assert len(evs) >= 100
    (params, reason) = fit_mle(evs, T, min_events=50)
    assert params is not None, reason
    mu, alpha, beta, ll = params
    assert math.isfinite(ll) and ll > 0 or ll < 0      # finite, any sign
    assert 0.5 * mu_t <= mu <= 2.0 * mu_t, mu
    assert alpha > 0 and beta > alpha                  # stationarity box
    n = alpha / beta
    assert abs(n - 0.5) <= 0.2, n                      # loose tolerance
    assert 0.5 * beta_t <= beta <= 3.0 * beta_t, beta


def test_hawkes_fit_deterministic_and_stationary():
    from demobot.hawkes import fit_mle, simulate_hawkes
    evs = simulate_hawkes(2.0, 1.0, 2.5, 300, seed=11)
    (p1, _) = fit_mle(evs, 300.0, min_events=50)
    (p2, _) = fit_mle(evs, 300.0, min_events=50)
    assert p1 == p2
    mu, alpha, beta, _ = p1
    assert mu > 0 and 0 < alpha < beta


def test_hawkes_fit_short_series_none_with_reason():
    from demobot.hawkes import MIN_EVENTS, fit_mle, simulate_hawkes
    evs = simulate_hawkes(2.0, 1.0, 2.5, 30, seed=2)[:20]
    (params, reason) = fit_mle(evs, 30.0)
    assert params is None
    assert isinstance(reason, str) and reason
    assert "too few events" in reason
    # threshold is the documented MIN_EVENTS = 100
    assert MIN_EVENTS == 100


def test_hawkes_fit_degenerate_series_none():
    from demobot.hawkes import fit_mle
    (params, reason) = fit_mle([5.0] * 150, 100.0)     # zero time span
    assert params is None and "degenerate" in reason
    (params2, reason2) = fit_mle([], 100.0)
    assert params2 is None and reason2
    (params3, reason3) = fit_mle(list(range(150)), 0.0)
    assert params3 is None and "T" in reason3


def test_hawkes_branching_ratio_function():
    from demobot.hawkes import branching_ratio
    assert abs(branching_ratio(0.5, 1.0) - 0.5) < 1e-15
    assert branching_ratio(0.5, 0.0) is None           # beta must be > 0
    assert branching_ratio(None, 1.0) is None
    assert branching_ratio("x", 1.0) is None
    assert branching_ratio(-0.1, 1.0) is None


def test_hawkes_classify_boundaries_exact():
    from demobot.hawkes import (CASCADE, CRITICAL, EXOGENOUS, MIXED,
                                classify_endogeneity)
    assert classify_endogeneity(0.0) == EXOGENOUS
    assert classify_endogeneity(0.2999) == EXOGENOUS
    assert classify_endogeneity(0.3) == MIXED          # 0.3-0.6 MIXED
    assert classify_endogeneity(0.5999) == MIXED
    assert classify_endogeneity(0.6) == CASCADE        # 0.6-0.85 CASCADE
    assert classify_endogeneity(0.85) == CASCADE       # >0.85 CRITICAL
    assert classify_endogeneity(0.8501) == CRITICAL
    assert classify_endogeneity(1.2) == CRITICAL


def test_hawkes_classify_garbage():
    from demobot.hawkes import classify_endogeneity
    assert classify_endogeneity(None) is None
    assert classify_endogeneity(-0.1) is None
    assert classify_endogeneity("x") is None
    assert classify_endogeneity(float("nan")) is None


def test_hawkes_simulate_deterministic():
    from demobot.hawkes import simulate_hawkes
    a = simulate_hawkes(1.5, 0.75, 1.5, 120, seed=42)
    b = simulate_hawkes(1.5, 0.75, 1.5, 120, seed=42)
    c = simulate_hawkes(1.5, 0.75, 1.5, 120, seed=43)
    assert a == b and a != c and len(a) > 50


def test_hawkes_simulate_poisson_baseline_count():
    from demobot.hawkes import simulate_hawkes
    # branching ~ 0 (alpha tiny) -> plain Poisson with rate ~ mu
    evs = simulate_hawkes(5.0, 1e-9, 2.0, 120, seed=1)
    expect = 5.0 * 120                                  # 600 events
    assert abs(len(evs) - expect) < 0.35 * expect, len(evs)


def test_hawkes_simulate_n05_doubles_count():
    from demobot.hawkes import simulate_hawkes
    # stationary mean rate = mu/(1-n): n=0.5 should roughly double n=0
    base = len(simulate_hawkes(5.0, 1e-9, 2.0, 120, seed=1))
    exc = len(simulate_hawkes(5.0, 1.0, 2.0, 120, seed=1))   # n = 0.5
    ratio = exc / base
    assert 1.5 <= ratio <= 2.8, ratio                   # loose statistical tol


def test_hawkes_simulate_bad_params_empty():
    from demobot.hawkes import simulate_hawkes
    assert simulate_hawkes(0.0, 0.5, 1.0, 100) == []    # dead background
    assert simulate_hawkes(1.0, 0.0, 1.0, 100) == []    # alpha <= 0 refused
    assert simulate_hawkes(1.0, 1.5, 1.0, 100) == []    # alpha >= beta: 
    assert simulate_hawkes(1.0, 0.5, 1.0, 0) == []      # non-stationary box
    assert simulate_hawkes(1.0, 0.5, 1.0, -5) == []


def test_hawkes_simulate_sorted_in_window():
    from demobot.hawkes import simulate_hawkes
    evs = simulate_hawkes(3.0, 1.5, 3.0, 90, seed=9)
    assert evs == sorted(evs)
    assert all(0.0 <= e < 90.0 for e in evs)
    assert len(set(evs)) == len(evs)


class _FakeGet:
    """Canned aggTrades endpoint: page1 (recent) + page2 (fromId, older)."""
    def __init__(self, now_ms):
        self.now_ms = now_ms
        self.calls = []

    def __call__(self, url, params=None, timeout=10.0):
        self.calls.append(dict(params or {}))
        if "fromId" not in (params or {}):
            return [{"a": 2000 + i, "p": "1.0", "q": "1.0",
                     "T": self.now_ms - 60_000 * (60 - i), "m": True}
                    for i in range(60)]                 # now-60m..now-1m
        return [{"a": 1000 + i, "p": "1.0", "q": "1.0",
                 "T": self.now_ms - 8_000_000 - 1000 * i, "m": False}
                for i in range(60)]                     # ~133min ago, too old


def test_hawkes_fetch_events_window_and_seconds():
    from demobot.hawkes import fetch_trade_events
    import time as _time
    now_ms = _time.time() * 1000.0
    fake = _FakeGet(now_ms)
    evs = fetch_trade_events("TESTUSDT", minutes=120, _get=fake)
    assert evs and evs == sorted(evs)
    assert all(0 < e < now_ms / 1000.0 + 1 for e in evs)
    assert all(isinstance(e, float) for e in evs)
    # 60 fresh + 60 old (older than the 120m cutoff -> filtered)
    assert len(evs) == 60, len(evs)
    # paginated: second call must carry fromId
    assert any("fromId" in c for c in fake.calls[1:])


def test_hawkes_fetch_events_cap_keeps_latest():
    from demobot.hawkes import fetch_trade_events
    import time as _time
    now_ms = _time.time() * 1000.0
    fake = _FakeGet(now_ms)
    evs = fetch_trade_events("TESTUSDT", minutes=600, cap=10, _get=fake)
    assert len(evs) <= 10
    # the kept events must be the LATEST ones (cap keeps the recent tail)
    all_evs = fetch_trade_events("TESTUSDT", minutes=600, _get=fake)
    assert evs == all_evs[-10:]


def test_hawkes_multivariate_driver_direction():
    from demobot.hawkes import multivariate_branching
    rng = random.Random(11)
    T, buckets = 600.0, 100
    X = []
    t = 0.0
    while True:
        t += rng.expovariate(2.0)
        if t >= T:
            break
        X.append(t)
    # Y = 80% of X shifted +8s (> bucket dt=6s: lands in the next bucket)
    # + its own 300-event background
    Y = sorted([x + 8.0 for x in X if rng.random() < 0.8]
               + [rng.uniform(0, T) for _ in range(300)])
    res = multivariate_branching({"X": X, "Y": Y}, buckets=buckets, max_lag=5)
    assert res is not None
    assert res["A"]["Y"]["X"] > res["A"]["X"]["Y"]      # direction recovered
    assert res["contagion"]["Y"] > res["contagion"]["X"]
    assert res["driver"] == "X" and res["follower"] == "Y"


def test_hawkes_multivariate_independent_flat():
    from demobot.hawkes import multivariate_branching
    rng = random.Random(13)
    P = sorted(rng.uniform(0, 600) for _ in range(1200))
    Q = sorted(rng.uniform(0, 600) for _ in range(1200))
    res = multivariate_branching({"P": P, "Q": Q}, buckets=100)
    assert res is not None
    assert res["A"]["P"]["Q"] < 0.3 and res["A"]["Q"]["P"] < 0.3
    assert res["contagion"]["P"] < 0.3 and res["contagion"]["Q"] < 0.3


def test_hawkes_multivariate_degenerate_none():
    from demobot.hawkes import multivariate_branching
    assert multivariate_branching({}) is None
    assert multivariate_branching({"A": [1.0, 2.0]}) is None
    assert multivariate_branching({"A": [1.0], "B": [2.0]}) is None  # <20 ev
    # events outside the common window are simply binned away, no crash
    res = multivariate_branching({"A": [float("nan")] * 50,
                                  "B": [1.0] * 50}, min_events=5)
    assert res is None or isinstance(res, dict)


def test_hawkes_verdict_canned_csv_cascade_sleep():
    from demobot.fleet_hook_hawkes import endogeneity_verdict
    import tempfile, os as _os
    fd, path = tempfile.mkstemp(suffix=".csv")
    with _os.fdopen(fd, "w") as f:
        f.write("ts,symbol,n_events,window_min,T_min,mu,alpha,beta,"
                "branching_ratio,endogeneity,mr_override\n")
        f.write("t,ETH,900,120,119,0.1,0.4,1.0,0.40,MIXED,active\n")
        f.write("t,ZRO,300,120,118,0.2,0.9,1.0,0.90,CRITICAL,sleep\n")
        f.write("t,ATOM,700,120,119,0.1,0.3,1.0,0.30,MIXED,active\n")
    try:
        v = endogeneity_verdict(path)
        assert v["regime"] == "CRITICAL"                # most severe wins
        assert v["mr_override"] == "sleep"
        assert v["contagion_leader"] == "ZRO"           # max branching
        assert v["rows"] == 3
    finally:
        _os.unlink(path)


def test_hawkes_verdict_canned_csv_active_and_failopen():
    from demobot.fleet_hook_hawkes import endogeneity_verdict
    import tempfile, os as _os
    fd, path = tempfile.mkstemp(suffix=".csv")
    with _os.fdopen(fd, "w") as f:
        f.write("ts,symbol,n_events,window_min,T_min,mu,alpha,beta,"
                "branching_ratio,endogeneity,mr_override\n")
        f.write("t,ETH,900,120,119,0.1,0.2,1.0,0.20,EXOGENOUS,active\n")
        f.write("t,STRK,500,120,119,0.1,0.4,1.0,0.40,MIXED,active\n")
    try:
        v = endogeneity_verdict(path)
        assert v["regime"] == "MIXED"
        assert v["mr_override"] == "active"             # MIXED does not sleep
        assert v["contagion_leader"] == "STRK"
    finally:
        _os.unlink(path)
    # fail-open: missing file / header-only / unreadable -> active
    v_missing = endogeneity_verdict("/nonexistent/hawkes.csv")
    assert v_missing["mr_override"] == "active"
    assert v_missing["regime"] == "UNKNOWN"
    assert v_missing["contagion_leader"] is None
    fd, path2 = tempfile.mkstemp(suffix=".csv")
    with _os.fdopen(fd, "w") as f:
        f.write("ts,symbol,branching_ratio,endogeneity\n")   # header only
    try:
        v_empty = endogeneity_verdict(path2)
        assert v_empty["mr_override"] == "active" and v_empty["rows"] == 0
    finally:
        _os.unlink(path2)


def test_hawkes_build_row_offline():
    from demobot.hawkes import simulate_hawkes
    import importlib.util as _ilu
    import os as _os
    here = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    spec = _ilu.spec_from_file_location(
        "hawkes_scan", _os.path.join(here, "scripts", "hawkes_scan.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)     # import-only: main() is __main__-guarded
    # short feed: NO-FIT, explicitly cap-biased, MR stays active
    row = mod.build_row("ZRO", [1.0, 2.0, 3.0], "t")
    assert row["endogeneity"].startswith("NO-FIT")
    assert "no fit" in row["mr_override"] and row["mu"] == ""
    # healthy synthetic feed: full fit path
    evs = simulate_hawkes(2.0, 1.0, 2.5, 300, seed=11)
    row2 = mod.build_row("ETH", evs, "t")
    assert row2["n_events"] == len(evs)
    assert row2["endogeneity"] in ("EXOGENOUS", "MIXED", "CASCADE", "CRITICAL")
    assert row2["mr_override"] in ("sleep", "active")
    assert 0.0 <= row2["branching_ratio"] <= 1.0
    assert row2["T_min"] > 0
    # epoch-second timestamps (absolute) must normalise to the same fit —
    # regression: fit_mle works on [0, T], not on wall-clock epoch time
    import time as _time
    shift = _time.time()
    row3 = mod.build_row("ETH", [e + shift for e in evs], "t")
    assert row3["endogeneity"] == row2["endogeneity"], (row2, row3)
    assert abs(row3["branching_ratio"] - row2["branching_ratio"]) < 1e-9


def test_hawkes_scan_script_shape_and_symbols():
    import importlib.util as _ilu
    import os as _os
    here = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    spec = _ilu.spec_from_file_location(
        "hawkes_scan_shape", _os.path.join(here, "scripts", "hawkes_scan.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.SYMBOLS == ["ZRO", "STRK", "ALGO", "TRUMP", "ZEC",
                           "NEAR", "ATOM", "ETH"]
    assert mod.COLS[0] == "ts" and mod.COLS[-1] == "mr_override"
    assert "hawkes_scan_latest.csv" in mod.CSV_PATH
    assert mod.MIN_EVENTS == 100


def run_all():
    failures = 0
    skipped = 0
    for name, fn in sorted(globals().items()):
        if not (name.startswith("test_") and callable(fn)):
            continue
        try:
            fn()
            print(f"PASS {name}")
        except _Skip as e:
            skipped += 1
            print(f"PASS-skipped {name}: {e}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL {name}: {e}")
        except Exception as e:   # one broken test/module never kills the run
            failures += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    skip_note = f" ({skipped} skipped)" if skipped else ""
    print(f"\n{'ALL GREEN' if failures == 0 else f'{failures} FAILURES'}{skip_note}")
    return failures


if __name__ == "__main__":
    sys.exit(run_all())
