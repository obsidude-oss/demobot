"""Unit tests: indicators + paper broker accounting. Run: python -m tests.run_all"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demobot.indicators import rsi, sma, atr
from demobot.paper import PaperBroker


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


def run_all():
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL {name}: {e}")
    print(f"\n{'ALL GREEN' if failures == 0 else f'{failures} FAILURES'}")
    return failures


if __name__ == "__main__":
    sys.exit(run_all())
