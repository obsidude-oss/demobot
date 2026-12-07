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
                             CopySignalStore, CopyAction)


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

    def handler(url, params, headers, n):
        seen.append((url, headers))
        if _path_of(url) == "health":
            return _FakeResp(200, {"success": True})
        if "leaders-book" in url:
            return _FakeResp(200, _CENT_FAKE_BOOK)
        return _FakeResp(200, _ASSETS_PAGE_1)

    c = _fake_client(handler)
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
    skip_note = f" ({skipped} skipped)" if skipped else ""
    print(f"\n{'ALL GREEN' if failures == 0 else f'{failures} FAILURES'}{skip_note}")
    return failures


if __name__ == "__main__":
    sys.exit(run_all())
