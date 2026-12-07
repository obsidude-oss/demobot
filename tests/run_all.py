"""Unit tests: indicators + paper broker + backtest + ccxt adapter logic.

Requirements:
    pip install ccxt   (optional; ccxt-dependent tests skip when absent)

Run: python -m tests.run_all
Skippable tests print PASS-skipped when their dependency is missing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demobot.indicators import ema_series, rsi, sma, atr
from demobot.paper import PaperBroker
from demobot.backtest import (ClosedTradeLog, ema_cross_strategy,
                              max_drawdown_pct, run_backtest)
from demobot.ccxt_broker import (HAS_CCXT, CcxtBroker, equity_from_balance,
                                 positions_from_balance, to_ccxt_symbol)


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
