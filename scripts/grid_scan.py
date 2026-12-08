#!/usr/bin/env python
"""GRID-KEEPER range scanner — where would a grid farm earn today?

Pipeline (keyless, public Binance endpoints):
  1. universe: /api/v3/ticker/24hr -> liquid USDT spot pairs (leverage-token
     stems excluded), liquidity top slice;
  2. volatility rank: 168x1h klines per candidate -> realised vol of hourly
     returns over the last 7 days;
  3. finalists: the 10 most volatile get a full 300x1h corridor analysis
     (RegimeDetector ADX(14)+hysteresis + GridBot.plan_corridor);
  4. verdicts: ARMED-GRID (sideways + corridor hosts the lattice with room),
     RANGE-CANDIDATE (sideways but too narrow), TRENDING-NOPE (trending).

Results archived to vault/trades/grid_scan_latest.csv.

Usage:
    python scripts/grid_scan.py                # full pipeline
    python scripts/grid_scan.py --top 20 --finalists 10
"""
import argparse
import csv
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demobot.grid import GridBot, net_roundtrip_bps      # noqa: E402
from demobot.market_data import _get                     # noqa: E402
from demobot.regime import SIDEWAYS, RegimeDetector      # noqa: E402

HOSTS = ["https://api.binance.com", "https://data-api.binance.vision"]
CSV_PATH = "/root/trading-business/vault/trades/grid_scan_latest.csv"
MIN_CORRIDOR_PCT = 2.5          # corridor width must exceed 3 grid steps
LEV_STEMS = ("UPUSDT", "DOWNUSDT", "BULLUSDT", "BEARUSDT")
MIN_QUOTE_VOL = 5_000_000.0     # liquidity floor for the candidate pool


def fetch_ohlc(symbol: str, interval: str = "1h", limit: int = 300):
    """Public klines via market_data._get; host fallback for geo-walls."""
    last_err = None
    for host in HOSTS:
        try:
            rows = _get(f"{host}/api/v3/klines",
                        {"symbol": symbol, "interval": interval,
                         "limit": limit})
            return ([float(r[4]) for r in rows],
                    [float(r[2]) for r in rows],
                    [float(r[3]) for r in rows])
        except Exception as e:                     # noqa: BLE001 — probe next
            last_err = e
    raise last_err if last_err else RuntimeError(f"unreachable: {symbol}")


def liquid_usdt_pool() -> list[str]:
    """Liquid USDT spot pairs (leverage-token stems excluded), vol-sorted."""
    tickers = _get(f"{HOSTS[0]}/api/v3/ticker/24hr")
    pool = []
    for t in tickers:
        sym = t.get("symbol", "")
        if not sym.endswith("USDT") or sym.endswith(LEV_STEMS):
            continue
        try:
            if float(t.get("quoteVolume", 0.0)) < MIN_QUOTE_VOL:
                continue
        except (TypeError, ValueError):
            continue
        pool.append(sym)
    return pool


def vol7d_pct(closes: list[float]) -> float | None:
    """Annualisation-free realised vol (%/bar) over the last 7d of closes."""
    win = closes[-168:]
    if len(win) < 10:
        return None
    rets = [win[i] / win[i - 1] - 1.0 for i in range(1, len(win))]
    return statistics.pstdev(rets) * 100.0


def analyze(symbol: str, closes, highs, lows) -> dict:
    """Regime + corridor -> verdict, shared by CLI and tests."""
    det = RegimeDetector()
    regime = SIDEWAYS
    for i in range(len(closes) + 1):
        regime = det.update(closes[:i], highs[:i], lows[:i])
    g = GridBot(symbol)
    plan = g.plan_corridor(closes)
    out = {"symbol": symbol, "regime": regime, "adx": det.last_adx,
           "center": None, "width_pct": None, "step_price": None,
           "inside_pct": None, "buy_levels": 0,
           "verdict": "TRENDING-NOPE"}
    if plan is None:
        if regime == SIDEWAYS:
            out["verdict"] = "RANGE-CANDIDATE"     # sideways but too narrow
        return out
    width_pct = plan["width"] / plan["center"] * 100.0
    out.update({
        "center": plan["center"], "width_pct": width_pct,
        "step_price": plan["step_price"],
        "inside_pct": width_pct,                    # corridor width, % of mid
        "buy_levels": len(plan["buy_levels"]),
    })
    if regime != SIDEWAYS:
        out["verdict"] = "TRENDING-NOPE"           # breakout kill would bite
    elif width_pct < MIN_CORRIDOR_PCT:
        out["verdict"] = "RANGE-CANDIDATE"         # sideways, corridor skinny
    else:
        out["verdict"] = "ARMED-GRID"
    return out


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["symbol", "regime", "adx", "center", "width_pct", "step_price",
            "inside_pct", "buy_levels", "verdict"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=int, default=40,
                    help="liquidity-ranked candidate slice")
    ap.add_argument("--finalists", type=int, default=10)
    ap.add_argument("--csv", default=CSV_PATH)
    args = ap.parse_args()

    net_bps = net_roundtrip_bps(120.0, 4.0, 2.0)
    print(f"GRID scan: pool={args.pool} liquid USDT pairs -> vol7d rank -> "
          f"top {args.finalists} corridor analysis "
          f"(120bps step, net margin {net_bps:.0f}bps/trip)")
    try:
        pool = liquid_usdt_pool()[:args.pool]
    except Exception as e:                         # noqa: BLE001
        print(f"UNIVERSE BLOCKED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    ranked = []
    for sym in pool:
        try:
            closes, _, _ = fetch_ohlc(sym, "1h", 168)
            v = vol7d_pct(closes)
            if v is not None:
                ranked.append((v, sym))
        except Exception as e:                     # noqa: BLE001
            print(f"  skip {sym}: {e}")
        time.sleep(0.12)
    ranked.sort(reverse=True)
    finalists = [sym for _v, sym in ranked[:args.finalists]]
    print(f"candidates: {len(ranked)} rated; finalists (vol7d %/bar desc): "
          + ", ".join(f"{s}={v:.3f}" for v, s in ranked[:args.finalists]))

    results = []
    for sym in finalists:
        try:
            closes, highs, lows = fetch_ohlc(sym, "1h", 300)
            r = analyze(sym, closes, highs, lows)
            r["error"] = ""
        except Exception as e:                     # noqa: BLE001
            r = {"symbol": sym, "regime": "-", "adx": None, "center": None,
                 "width_pct": None, "step_price": None, "inside_pct": None,
                 "buy_levels": 0, "verdict": "ERROR",
                 "error": f"{type(e).__name__}: {e}"}
        results.append(r)
        print(f"{r['symbol']:<12} regime={r['regime']:<13} "
              f"adx={fmt(r['adx'], 2):>6} center={fmt(r['center'], 2):>12} "
              f"width%={fmt(r['width_pct'], 2):>6} "
              f"lvl={r['buy_levels']} verdict={r['verdict']}"
              + (f" [{r['error']}]" if r["error"] else ""))
        time.sleep(0.12)
    write_csv(args.csv, results)
    armed = sum(1 for r in results if r["verdict"] == "ARMED-GRID")
    cand = sum(1 for r in results if r["verdict"] == "RANGE-CANDIDATE")
    print(f"\n{len(results)} analysed -> CSV {args.csv}; ARMED-GRID: {armed}; "
          f"RANGE-CANDIDATE: {cand}; "
          f"TRENDING-NOPE: {sum(1 for r in results if r['verdict'] == 'TRENDING-NOPE')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
