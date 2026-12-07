#!/usr/bin/env python3
"""copycat_pnl.py — portfolio TRUTH for the CopyCat paper trader.

Prints, per open position: entry / current Centaur mark / unrealized $ and %
/ age / which exit brackets are armed, then totals and a realized win-rate
derived by FIFO-pairing the broker's own fill history (no estimates from
open positions rolled into closed stats).

Marks come live from Centaur /signals/leaders-book (matched via the enriched
symbol cache) and are trusted ONLY for priceStatus=available rows; stale
rows fall back to entry price and are flagged. Offline mode (--offline)
marks everything at entry price.

Usage:
    python scripts/copycat_pnl.py                 # live marks
    python scripts/copycat_pnl.py --offline       # no network
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demobot.centaur_client import CentaurClient, normalize_leaders_book
from demobot.copycat_alpha import AlphaConfig, load_config
from demobot.paper import PaperBroker

BROKER_PATH = REPO / "state" / "copycat_broker.json"
TRACKER_PATH = REPO / "state" / "copycat_alpha.json"
CONFIG_PATH = REPO / "copycat_alpha.toml"


def fifo_closed_trades(fills) -> list[dict]:
    """Pair a symbol's chronology of fills into completed round-trips."""
    lots: dict[str, list[dict]] = {}
    closed: list[dict] = []
    for f in sorted(fills, key=lambda x: x.ts):
        side_sign = 1 if f.side == "buy" else -1
        remaining = f.qty * side_sign
        bucket = lots.setdefault(f.symbol, [])
        # pair ONLY against opposing-direction lots (same-direction adds
        # just stack into the bucket — they are not closed trades)
        while remaining != 0 and bucket and \
                (remaining > 0) != (bucket[0]["qty"] > 0):
            lot = bucket[0]
            take = min(abs(lot["qty"]), abs(remaining))
            pnl = (f.price - lot["price"]) * take * (1 if lot["qty"] > 0
                                                     else -1)
            closed.append({"symbol": f.symbol, "pnl": pnl,
                           "opened_ts": lot["ts"], "closed_ts": f.ts,
                           "ret_pct": pnl / abs(lot["price"] * take) * 100.0
                           if lot["price"] and take else 0.0})
            lot["qty"] -= take * (1 if lot["qty"] > 0 else -1)
            remaining -= take * (1 if remaining > 0 else -1)
            if abs(lot["qty"]) < 1e-12:
                bucket.pop(0)
        if remaining != 0:
            bucket.append({"qty": remaining, "price": f.price, "ts": f.ts})
    return closed


def fetch_marks(client: CentaurClient | None) -> tuple[dict[str, float],
                                                       dict[str, str],
                                                       dict[int, int]]:
    """symbol -> (price, status) from the live leaders-book (+asset map)."""
    marks: dict[str, float] = {}
    status: dict[str, str] = {}
    asset_px: dict[int, int] = {}
    if client is None:
        return marks, status, asset_px
    book = client.leaders_book()
    positions = normalize_leaders_book(book)
    client.enrich_symbols(positions)
    for p in positions:
        if p.current_price is None:
            continue
        sym = p.symbol()
        prev = asset_px.get(p.asset_id or -1)
        fresher = True
        if sym in marks and prev is not None:
            fresher = (p.current_price or 0) != 0
        if fresher:
            marks[sym] = float(p.current_price)
            status[sym] = p.price_status or "unknown"
            asset_px[p.asset_id or -1] = int(p.asset_id or -1)
    return marks, status, asset_px


def fmt_age(ts: float, now: float) -> str:
    h = max(0.0, (now - ts) / 3600.0)
    return f"{h / 24:.1f}d" if h >= 24 else f"{h:.1f}h"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true",
                    help="mark at entry prices; skip Centaur fetch")
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON instead of a table")
    args = ap.parse_args(argv)

    broker = PaperBroker.load(str(BROKER_PATH))
    cfg = load_config(str(CONFIG_PATH))
    now = time.time()

    live_marks: dict[str, float] = {}
    status: dict[str, str] = {}
    if not args.offline:
        try:
            client = CentaurClient()
            live_marks, status, _ = fetch_marks(client)
        except RuntimeError as exc:
            print(f"# WARNING: live marks unavailable ({exc}); "
                  "falling back to entry prices", file=sys.stderr)
    tracker = json.loads(TRACKER_PATH.read_text())["positions"] \
        if TRACKER_PATH.exists() else {}

    rows = []
    total_mkt = 0.0
    total_unrl = 0.0
    open_winners = 0
    for pos in broker.positions.values():
        px = live_marks.get(pos.symbol)
        st = status.get(pos.symbol, "offline")
        live = px is not None and st == "available" and px > 0
        entry = float(pos.entry_price or 0.0)
        mark = float(px) if live else entry
        side = "long" if pos.qty > 0 else "short"
        sign = 1.0 if side == "long" else -1.0
        unrl = (mark - entry) * pos.qty * sign
        ret_pct = sign * (mark / entry - 1.0) * 100.0 if entry else 0.0
        brk = []
        if ret_pct <= -cfg.stop_loss_pct:
            brk.append("STOP-HIT")
        if ret_pct >= cfg.take_profit_pct:
            brk.append("TP-HIT")
        tst = tracker.get(pos.symbol, {})
        if tst.get("armed"):
            brk.append(f"TRAIL-ARMED hw={tst['hw']:g}")
        elif ret_pct >= cfg.trail_arm_pct:
            brk.append("TRAIL-WOULD-ARM")
        age_h = (now - pos.opened_ts) / 3600.0
        if age_h >= cfg.time_stop_hours and abs(ret_pct) <= cfg.flat_band_pct:
            brk.append("TIMESTOP-DUE")
        total_mkt += pos.qty * mark
        total_unrl += unrl
        open_winners += 1 if unrl >= 0 else 0
        rows.append({
            "symbol": pos.symbol, "qty": pos.qty, "entry": pos.entry_price,
            "mark": mark, "mark_status": "live" if live else f"fallback({st})",
            "unrealized": unrl, "ret_pct": ret_pct, "age": fmt_age(
                pos.opened_ts, now), "exits": ",".join(brk) or "-",
            "opened_ts": pos.opened_ts})

    closed = fifo_closed_trades(broker.fills)
    wins = [t for t in closed if t["pnl"] > 0]
    closed_pnl = sum(t["pnl"] for t in closed)
    equity = broker.cash + total_mkt
    win_rate = (len(wins) / len(closed)) if closed else None

    if args.json:
        print(json.dumps({"generated_at": now, "rows": rows, "cash":
                          broker.cash, "market_value": total_mkt,
                          "equity": equity, "unrealized": total_unrl,
                          "realized_pnl_broker": broker.realized_pnl,
                          "closed_fifo_pnl": closed_pnl,
                          "closed_trades": len(closed),
                          "win_rate": win_rate}, indent=1))
        return 0

    hdr = (f"{'SYMBOL':<16}{'QTY':>13}{'ENTRY':>13}{'MARK':>13}"
           f"{'UNRL$':>10}{'RET%':>8}{'AGE':>7}  EXITS")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: x["ret_pct"]):
        print(f"{r['symbol']:<16}{r['qty']:>13.6f}{r['entry']:>13.6g}"
              f"{r['mark']:>13.6g}{r['unrealized']:>+10.2f}"
              f"{r['ret_pct']:>+8.2f}{r['age']:>7}  {r['exits']}")
    print("-" * len(hdr))
    print(f"cash={broker.cash:.2f} market={total_mkt:.2f} "
          f"equity={equity:.2f} (start {broker.starting_cash:.2f}, "
          f"total {equity - broker.starting_cash:+.2f})")
    print(f"unrealized={total_unrl:+.2f} | open winners="
          f"{open_winners}/{len(rows)}")
    print(f"closed round-trips={len(closed)} fifo_pnl={closed_pnl:+.2f} "
          f"(broker realized={broker.realized_pnl:+.2f})")
    if win_rate is None:
        print("win-rate so far: n/a (no completed round-trip yet)")
    else:
        print(f"win-rate so far: {len(wins)}/{len(closed)} = {win_rate:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
