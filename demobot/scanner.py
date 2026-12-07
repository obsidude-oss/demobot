"""Signal scanner: watches symbols on an interval, fires alerts on RSI extremes.

Designed to run forever in production or once in CI (--once).
"""
import argparse
import itertools
import os
import time

from .market_data import klines, ticker_price
from .indicators import rsi
from .notifier import Notifier

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def scan_once(symbols: list[str], interval: str = "1h", period: int = 14,
              oversold: float = 30.0, overbought: float = 70.0) -> list[dict]:
    signals = []
    for sym in symbols:
        closes = klines(sym, interval=interval, limit=period * 3)
        r = rsi(closes, period)
        if r is None:
            continue
        sig = None
        if r <= oversold:
            sig = "OVERSOLD"
        elif r >= overbought:
            sig = "OVERBOUGHT"
        last = closes[-1]
        signals.append({"symbol": sym, "rsi": round(r, 2), "close": last,
                        "signal": sig})
    return signals


def run_loop(symbols, interval, period, oversold, overbought, sleep_s):
    notifier = Notifier(prefix="[scanner] ")
    seen: dict[tuple, bool] = {}
    for cycle in itertools.count():
        try:
            for s in scan_once(symbols, interval, period, oversold, overbought):
                if s["signal"]:
                    key = (s["symbol"], s["signal"])
                    fresh = not seen.get(key)
                    seen[key] = True
                    line = (f"{s['symbol']} {s['signal']} "
                            f"(RSI {s['rsi']}, last {s['close']:g})")
                    notifier.send(line)
                    print(("NEW " if fresh else "HOLD ") + line)
                else:
                    print(f".. {s['symbol']} RSI {s['rsi']} neutral")
        except Exception as exc:  # keep the loop alive on transient API errors
            print(f"!! scan error: {exc}")
        time.sleep(sleep_s)


def main():
    ap = argparse.ArgumentParser(description="RSI signal scanner")
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--period", type=int, default=14)
    ap.add_argument("--sleep", type=int, default=900)
    ap.add_argument("--once", action="store_true", help="single pass then exit")
    ap.add_argument("--rsi-low", type=float, default=30.0)
    ap.add_argument("--rsi-high", type=float, default=70.0)
    args = ap.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.once:
        for s in scan_once(syms, args.interval, args.period,
                           args.rsi_low, args.rsi_high):
            print(s)
    else:
        run_loop(syms, args.interval, args.period,
                 args.rsi_low, args.rsi_high, args.sleep)


if __name__ == "__main__":
    main()
