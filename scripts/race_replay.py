"""Grade the race bot on any 24h window of REAL 1-minute bars.

Fetches 1m BTCUSDT klines from Binance's public REST (via
demobot.market_data), replays them through the race harness
(demobot.bot_race) with the make.fun kit fee model (4 bps fee + 2 bps
slippage, next-bar-open fills), and prints a backtester-style race report
with the kit's grading metrics: net PnL, return, max drawdown (25%
guardrail), trades (>=1 guardrail), fees, net PnL at 2x fees, per-bar Sharpe.

Usage:
    python3 scripts/race_replay.py                       # last 24 hours
    python3 scripts/race_replay.py --hours 24 --save docs/race_replay_last24h.txt
    python3 scripts/race_replay.py --start 2026-12-06T18:00Z
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demobot.bot_race import RaceConfig, format_race_report, run_race
from demobot.backtest import fetch_klines_range

MINUTE_MS = 60_000
WARMUP_BARS = 45          # indicator convergence before the graded window


def iso_ms(text: str) -> int:
    dt = datetime.strptime(text.replace("Z", "+0000"),
                           "%Y-%m-%dT%H:%M%z") if "T" in text else \
        datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc) \
        .strftime("%Y-%m-%d %H:%M UTC")


def fetch_bars(symbol: str, start_ms: int, end_ms: int) -> list[dict]:
    warm_start = start_ms - WARMUP_BARS * MINUTE_MS
    raw = fetch_klines_range(symbol, "1m", warm_start, end_ms)
    bars = [{"ts": k[0], "open": float(k[1]), "high": float(k[2]),
             "low": float(k[3]), "close": float(k[4]),
             "volume": float(k[5])} for k in raw]
    # flat-bodied race bars: decisions and fills key off open/close only
    return [{"ts": b["ts"], "o": b["open"], "h": b["high"], "l": b["low"],
             "c": b["close"]} for b in bars]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="race_replay",
        description="Grade the race bot on a window of real 1m bars.")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--hours", type=float, default=24.0,
                    help="graded window length in hours (default 24)")
    ap.add_argument("--start", default=None,
                    help="window start ISO UTC, e.g. 2026-12-06T18:00Z "
                         "(default: now-hours)")
    ap.add_argument("--end", default=None, help="window end ISO UTC "
                                                "(default: now)")
    ap.add_argument("--fee-bps", type=float, default=4.0)
    ap.add_argument("--slippage-bps", type=float, default=2.0)
    ap.add_argument("--capital", type=float, default=1000.0)
    ap.add_argument("--save", default=None, help="also write the report here")
    args = ap.parse_args(argv)

    end_ms = iso_ms(args.end) if args.end else int(time.time() * 1000)
    end_ms -= end_ms % MINUTE_MS
    start_ms = iso_ms(args.start) if args.start else \
        end_ms - int(args.hours * 3600 * 1000)

    print(f"fetching 1m klines for {args.symbol} "
          f"(warmup +{to_iso(start_ms - WARMUP_BARS * MINUTE_MS)})...")
    bars = fetch_bars(args.symbol, start_ms, end_ms)
    window = [b for b in bars if start_ms <= b["ts"] < end_ms]
    if len(window) < 100:
        print(f"ERROR: only {len(window)} bars in the window "
              f"[{to_iso(start_ms)} .. {to_iso(end_ms)}]; try an older "
              f"window or check connectivity.")
        return 1
    cfg = RaceConfig(capital=args.capital, fee_bps=args.fee_bps,
                     slippage_bps=args.slippage_bps,
                     warmup=len(bars) - len(window))
    broker, res = run_race(bars, cfg, symbol=args.symbol)

    first_close = window[0]["c"]
    last_close = window[-1]["c"]
    bh = (last_close / first_close - 1) * 100.0
    lines = [format_race_report(res, args.symbol, cfg,
                                window=f"{to_iso(start_ms)} -> {to_iso(end_ms)}")]
    lines.append("")
    lines.append("--- grading detail (make.fun race semantics) ---")
    lines.append(f"window bars           : {len(window)} (1m, BTCUSDT spot)")
    lines.append(f"fee model             : {cfg.fee_bps:.0f} bps fee + "
                 f"{cfg.slippage_bps:.0f} bps slippage, next-bar-open fills")
    lines.append(f"buy & hold (window)   : {bh:+.3f}%  "
                 f"({first_close:,.2f} -> {last_close:,.2f})")
    lines.append(f"alpha vs buy & hold   : "
                 f"{res.net_pnl / cfg.capital * 100 - bh:+.3f} pp")
    verdict = "PASS" if res.guardrails_met else "FAIL"
    lines.append(f"dev-gate proxy        : net PnL "
                 f"{'above' if res.net_pnl > 0 else 'NOT above'} 0 after fees"
                 f" -> races: {'YES' if res.net_pnl > 0 else 'NO'}")
    lines.append(f"guardrail verdict     : {verdict}")
    report = "\n".join(lines)
    print(report)
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
        print(f"\nreport saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
