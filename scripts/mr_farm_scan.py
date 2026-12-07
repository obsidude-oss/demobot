#!/usr/bin/env python
"""MR-FARM watchlist scanner — where would the fleet deploy today?

Per symbol: fetch 300x1h public klines (no keys), classify the regime
(RegimeDetector: ADX(14) + hysteresis), score the Bollinger z against the
midband, run the fee-floor gate, and print one verdict line. Results are
archived to vault/trades/mr_scan_latest.csv for the ledger trail.

Usage:
    python scripts/mr_farm_scan.py                 # default 20-symbol watchlist
    python scripts/mr_farm_scan.py --symbols BTCUSDT,ETHUSDT --limit 300
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demobot.market_data import _get                        # noqa: E402
from demobot.mr_farm import MrFarmBot, fee_gate_ok          # noqa: E402
from demobot.regime import SIDEWAYS, RegimeDetector         # noqa: E402

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT",
    "LINKUSDT", "AVAXUSDT", "MATICUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT",
    "UNIUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "INJUSDT",
    "FILUSDT", "RNDRUSDT",
]

HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
CSV_PATH = "/root/trading-business/vault/trades/mr_scan_latest.csv"


def fetch_ohlc(symbol: str, interval: str = "1h", limit: int = 300):
    """Public klines via market_data._get retry; host fallback for geo-walls."""
    last_err = None
    for host in HOSTS:
        try:
            rows = _get(f"{host}/api/v3/klines",
                        {"symbol": symbol, "interval": interval,
                         "limit": limit})
            closes = [float(r[4]) for r in rows]
            highs = [float(r[2]) for r in rows]
            lows = [float(r[3]) for r in rows]
            return closes, highs, lows
        except Exception as e:                     # noqa: BLE001 — probe next host
            last_err = e
    raise last_err if last_err else RuntimeError(f"unreachable: {symbol}")


def analyze(symbol: str, closes, highs, lows) -> dict:
    """Regime + z + fee-gate -> verdict, shared by CLI and tests.

    The detector is warmed across the whole history bar-by-bar so the
    3-consecutive-reading hysteresis reflects the real tape, not a cold start.
    """
    det = RegimeDetector()
    regime = SIDEWAYS
    for i in range(len(closes) + 1):
        regime = det.update(closes[:i], highs[:i], lows[:i])
    bot = MrFarmBot(symbol)
    bands = bot._bands(closes)
    px = closes[-1]
    out = {"symbol": symbol, "regime": regime, "adx": det.last_adx,
           "z": None, "mid": None, "gate_ok": False, "verdict": "WAIT"}
    if bands is None:
        out["verdict"] = "NO-DATA"
        return out
    out["mid"] = bands["mid"]
    z = (px - bands["mid"]) / bands["sd"] if bands["sd"] > 0 else None
    out["z"] = z
    armed = regime == SIDEWAYS and z is not None and z <= bot.z_entry
    out["gate_ok"] = bool(armed and fee_gate_ok(
        px, bands["mid"] - px, bot.fee_bps, bot.slippage_bps))
    if out["gate_ok"]:
        out["verdict"] = "ARMED-LONG"
    elif armed:
        out["verdict"] = "GATE-BLOCKED"
    elif regime == SIDEWAYS:
        out["verdict"] = "WAIT"                    # sideways but not stretched
    else:
        out["verdict"] = "OFF"                     # trending: family asleep
    return out


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["symbol", "regime", "adx", "z", "mid", "gate_ok", "verdict"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--csv", default=CSV_PATH)
    args = ap.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    print(f"MR-FARM scan: {len(syms)} symbols, {args.interval} x {args.limit} "
          f"(ADX(14)<20 gate, BB z<=-2 arm, 4bps fee + 2bps slip)")
    results = []
    for sym in syms:
        try:
            closes, highs, lows = fetch_ohlc(sym, args.interval, args.limit)
            r = analyze(sym, closes, highs, lows)
            r["error"] = ""
        except Exception as e:                     # noqa: BLE001 — one bad feed must not kill the sweep
            r = {"symbol": sym, "regime": "-", "adx": None, "z": None,
                 "mid": None, "gate_ok": False, "verdict": "ERROR",
                 "error": f"{type(e).__name__}: {e}"}
        results.append(r)
        print(f"{r['symbol']:<10} regime={r['regime']:<13} "
              f"adx={fmt(r['adx'], 2):>7} z={fmt(r['z']):>8} "
              f"mid={fmt(r['mid'], 2):>10} gate={'Y' if r['gate_ok'] else '-'} "
              f"verdict={r['verdict']}" + (f" [{r['error']}]" if r["error"] else ""))
        time.sleep(0.15)                           # stay polite on public API
    write_csv(args.csv, results)
    armed = sum(1 for r in results if r["verdict"] == "ARMED-LONG")
    print(f"\n{len(results)} scanned -> CSV {args.csv}; ARMED-LONG: {armed}; "
          f"WAIT/OFF: {sum(1 for r in results if r['verdict'] in ('WAIT', 'OFF'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
