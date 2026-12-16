#!/usr/bin/env python3
"""Quant scan — 10-symbol market-structure / delta / volume / sequence table.

For each symbol (STRK ALGO TRUMP ZEC ZRO NEAR ATOM ADA DOGE ETH, USDT pairs):
  * 1h OHLCV (Binance keyless /api/v3/klines) -> swings, trend, relvol, run
  * aggTrades (TRUE taker tape, keyless) -> 60m delta in base + USD
  * quant_score breakdown -> verdict ARM (>= grid_min_score) / BLOCK
Prints a table and saves vault/trades/quant_scan_latest.csv (ADDITIVE:
a pure read-only scan, never touches bot state or the copycat daemon).
"""
import csv
import datetime
import os
import sys

sys.path.insert(0, "/root/trading-business/demo-bot")
from demobot.quant import (candle_signs, fetch_agg_delta, fetch_ohlcv,
                           label_swings, load_quant_config, rel_volume,
                           run_length, structure_trend, quant_gate_grid)

SYMBOLS = ["STRK", "ALGO", "TRUMP", "ZEC", "ZRO",
           "NEAR", "ATOM", "ADA", "DOGE", "ETH"]
CSV_PATH = "/root/trading-business/vault/trades/quant_scan_latest.csv"
COLS = ["ts", "symbol", "structure", "swing_labels", "delta60m_base",
        "delta60m_usd", "relvol", "obv_run", "run", "score", "verdict"]


def scan_symbol(sym: str, cfg: dict) -> dict:
    bars = fetch_ohlcv(sym + "USDT", "1h", 120)
    closes = [b["c"] for b in bars]
    highs = [b["h"] for b in bars]
    lows = [b["l"] for b in bars]
    vols = [b["v"] for b in bars]
    labels = label_swings(closes, highs, lows, k=cfg["thresholds"]["swing_k"])
    trend = structure_trend(labels)
    rv = rel_volume(vols, lookback=cfg["thresholds"]["relvol_lookback"])
    run = run_length(candle_signs(closes))
    try:
        agg = fetch_agg_delta(sym + "USDT", minutes=60, limit=500)
        delta_sign = 1 if agg["delta_base"] > 0 else \
            (-1 if agg["delta_base"] < 0 else 0)
        delta_base, delta_usd = agg["delta_base"], agg["delta_usd"]
    except Exception as e:                     # tape unavailable: proxy only
        delta_sign, delta_base, delta_usd = None, float("nan"), float("nan")
        print(f"  ! {sym} aggTrades unavailable ({e!r}); proxy delta only")
    snap = quant_gate_grid(closes, highs, lows, vols, cfg=cfg,
                           delta_sign=delta_sign)
    return {"symbol": sym, "structure": trend,
            "swing_labels": "/".join(labels[-3:]) or "-",
            "delta60m_base": delta_base, "delta60m_usd": delta_usd,
            "relvol": rv, "run": run, "score": snap["score"],
            "verdict": snap["verdict"], "breakdown": snap}


def main() -> int:
    cfg = load_quant_config()
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")
    rows = []
    for sym in SYMBOLS:
        try:
            rows.append(scan_symbol(sym, cfg))
        except Exception as e:
            print(f"  ! {sym}: scan failed {e!r}")
    hdr = (f"{'SYM':<6}{'STRUCT':<10}{'LAST-3 SWINGS':<16}{'DELTA60M$':>13}"
           f"{'REL VOL':>9}{'RUN':>5}{'SCORE':>7}  VERDICT")
    print(f"\nQUANT SCAN {ts}  (grid_min_score="
          f"{cfg['thresholds']['grid_min_score']})\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['symbol']:<6}{r['structure']:<10}{r['swing_labels']:<16}"
              f"{r['delta60m_usd']:>13.0f}{r['relvol']:>9.2f}{r['run']:>5}"
              f"{r['score']:>7.1f}  {r['verdict']}")
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({"ts": ts, "symbol": r["symbol"],
                        "structure": r["structure"],
                        "swing_labels": r["swing_labels"],
                        "delta60m_base": f"{r['delta60m_base']:.6f}",
                        "delta60m_usd": f"{r['delta60m_usd']:.2f}",
                        "relvol": f"{r['relvol']:.3f}", "run": r["run"],
                        "score": f"{r['score']:.1f}",
                        "verdict": r["verdict"]})
    print(f"\nsaved {CSV_PATH} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
