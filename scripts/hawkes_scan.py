#!/usr/bin/env python3
"""Hawkes endogeneity scan — 8-symbol branching-ratio table.

For each symbol (ZRO STRK ALGO TRUMP ZEC NEAR ATOM ETH, USDT pairs):
  * aggTrades (keyless, paginated) -> trade-event timestamps, last 120m
  * univariate exponential-kernel Hawkes MLE -> mu, alpha, beta
  * branching ratio n = alpha/beta -> endogeneity label + MR verdict
Prints a table and saves vault/trades/hawkes_scan_latest.csv (ADDITIVE:
pure read-only scan, never touches bot state or the copycat daemon).

CAVEAT (see demobot/hawkes.py docstring): the event feed is capped at ~2000
trades, so on liquid symbols the fitted window is "most recent ~2000
trades", not 120 minutes — mu and the branching ratio are biased when the
true trade count exceeds the cap.  Fits run only when >= 100 events
(MIN_EVENTS); shorter feeds are reported, not fitted.
"""
import csv
import datetime
import os
import sys

sys.path.insert(0, "/root/trading-business/demo-bot")
from demobot.hawkes import (MIN_EVENTS, branching_ratio, classify_endogeneity,
                            fetch_trade_events, fit_mle, mr_override_for)

SYMBOLS = ["ZRO", "STRK", "ALGO", "TRUMP", "ZEC", "NEAR", "ATOM", "ETH"]
CSV_PATH = "/root/trading-business/vault/trades/hawkes_scan_latest.csv"
COLS = ["ts", "symbol", "n_events", "window_min", "T_min", "mu", "alpha",
        "beta", "branching_ratio", "endogeneity", "mr_override"]


def build_row(sym: str, events: list, ts: str, minutes: int = 120) -> dict:
    """Pure (offline-testable) row builder: events -> scan row dict."""
    row = {"ts": ts, "symbol": sym, "n_events": len(events),
           "window_min": minutes, "T_min": "", "mu": "", "alpha": "",
           "beta": "", "branching_ratio": "", "endogeneity": "NO-FIT",
           "mr_override": "active"}
    if len(events) < MIN_EVENTS:
        row["mr_override"] = "active (no fit: <100 events, cap-biased)"
        return row
    # normalise to [0, T]: fit_mle works on the event window, not epoch time
    t0 = events[0]
    rel = [e - t0 for e in events]
    T = rel[-1]                                   # last event time - first
    row["T_min"] = round(T / 60.0, 2)
    (params, reason) = fit_mle(rel, T)
    if params is None:
        row["endogeneity"] = f"NO-FIT ({reason})"
        return row
    mu, alpha, beta, _ll = params
    n = branching_ratio(alpha, beta)
    label = classify_endogeneity(n)
    row.update({"mu": round(mu, 5), "alpha": round(alpha, 5),
                "beta": round(beta, 4), "branching_ratio": round(n, 4),
                "endogeneity": label, "mr_override": mr_override_for(label)})
    return row


def main() -> int:
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")
    rows = []
    for sym in SYMBOLS:
        try:
            events = fetch_trade_events(sym + "USDT", minutes=120)
        except Exception as e:
            print(f"  ! {sym}: event feed failed {e!r}")
            events = []
        try:
            rows.append(build_row(sym, events, ts))
        except Exception as e:
            print(f"  ! {sym}: fit failed {e!r}")
    hdr = (f"{'SYM':<6}{'N-EV':>6}{'T-MIN':>8}{'MU':>9}{'ALPHA':>9}"
           f"{'BETA':>9}{'N=AL/B':>8}  {'REGIME':<11}MR OVERRIDE")
    print(f"\nHAWKES ENDOGENEITY SCAN {ts}  (exponential kernel, 120m "
          f"aggTrades, cap 2000; fits only >= {MIN_EVENTS} events)\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['symbol']:<6}{r['n_events']:>6}{str(r['T_min']):>8}"
              f"{str(r['mu']):>9}{str(r['alpha']):>9}{str(r['beta']):>9}"
              f"{str(r['branching_ratio']):>8}  {r['endogeneity']:<11}"
              f"{r['mr_override']}")
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLS})
    print(f"\nsaved {CSV_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
