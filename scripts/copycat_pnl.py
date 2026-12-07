#!/usr/bin/env python3
"""copycat_pnl.py — portfolio TRUTH for the CopyCat paper trader (v2).

v1 printed per-position marks and a FIFO realized win-rate.  v2 adds the
performance-analytics layer demanded for the challenge demo:

  * realized PnL CURVE since inception (chronological FIFO round-trips);
  * avg win / avg loss / EXPECTANCY per trade;
  * FEE RATIO (total fees paid vs gross winning-trade pnl) — the fee-drag
    meter that motivated the quality gates;
  * STOP-EFFECTIVENESS (from the alpha tracker's exit audit trail): of the
    hard/trailing stops already realized, how many exited ABOVE the current
    mark (long book) i.e. avoided a further decline, plus the average stop
    loss taken;
  * SHADOW NOTE: every fill in this paper book is ASSUMED at Centaur's
    currentPrice (a mid-ish quote) with no queue/slip modeling, so ALL
    numbers here are optimistic by up to the spread — stated on every
    report instead of buried.

Marks come live from Centaur /signals/leaders-book (matched via the enriched
symbol cache) and are trusted ONLY for priceStatus=available rows; stale
rows fall back to entry price and are flagged. Offline mode (--offline)
marks everything at entry price.

Usage:
    python scripts/copycat_pnl.py                 # live marks
    python scripts/copycat_pnl.py --offline       # no network
    python scripts/copycat_pnl.py --save-docs     # also write docs/ snapshots
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demobot.centaur_client import CentaurClient, normalize_leaders_book
from demobot.copycat_alpha import AlphaConfig, load_config
from demobot.paper import PaperBroker

BROKER_PATH = REPO / "state" / "copycat_broker.json"
TRACKER_PATH = REPO / "state" / "copycat_alpha.json"
CONFIG_PATH = REPO / "copycat_alpha.toml"
DOCS_DIR = REPO / "docs"

SHADOW_NOTE = ("SHADOW: every fill ASSUMED @ Centaur currentPrice "
               "(mid-ish, no bid/ask or queue modeling) -> all figures "
               "optimistic by up to the effective spread; realized slippage "
               "cannot be measured on paper fills")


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


# --------------------------------------------------------------------------
# v2 analytics (pure — unit-tested offline)
# --------------------------------------------------------------------------
def summarize_trades(closed: list[dict]) -> dict:
    """Avg win / avg loss / expectancy / hit-rate over FIFO round-trips."""
    if not closed:
        return {"trades": 0, "wins": 0, "losses": 0, "win_rate": None,
                "avg_win": None, "avg_loss": None, "expectancy": None,
                "gross_win": 0.0, "gross_loss": 0.0}
    pnls = [float(t["pnl"]) for t in closed]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    return {
        "trades": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": len(wins) / len(closed),
        "avg_win": (sum(wins) / len(wins)) if wins else None,
        "avg_loss": (sum(losses) / len(losses)) if losses else None,
        "expectancy": sum(pnls) / len(pnls),
        "gross_win": sum(wins),
        "gross_loss": sum(losses),
    }


def realized_curve(closed: list[dict], starting_cash: float) -> list[dict]:
    """Cumulative realized PnL since inception (chronological), with an
    equity approximation starting_cash + cum_pnl (fees aside)."""
    out: list[dict] = []
    cum = 0.0
    for t in sorted(closed, key=lambda x: x["closed_ts"]):
        cum += float(t["pnl"])
        out.append({"closed_ts": float(t["closed_ts"]),
                    "symbol": t.get("symbol"),
                    "trade_pnl": float(t["pnl"]),
                    "cum_realized": cum,
                    "equity_approx": starting_cash + cum})
    return out


def fee_stats(fills, gross_win: float | None) -> dict:
    """Total fees paid + fee ratio vs gross winning pnl (fee-drag meter)."""
    fees = sum(float(getattr(f, "fee", 0.0) or 0.0) for f in fills)
    ratio = (fees / gross_win) if (gross_win and gross_win > 0) else None
    return {"fills": len(fills), "fees_total": fees,
            "fee_ratio_vs_gross_win": ratio}


def stop_effectiveness(exit_records: list[dict],
                       latest_marks: dict[str, float]) -> dict:
    """Did the realized stops actually protect us?

    A stop is 'effective' when the asset's CURRENT mark is below the exit
    price (long book): the exit avoided a further decline.  Stops whose
    symbol has no live mark are counted but not evaluated.
    """
    stops = [e for e in exit_records
             if isinstance(e, dict) and
             str(e.get("reason", "")).startswith(("STOP-LOSS", "TRAIL-STOP"))]
    evaluated, avoided = [], 0
    for e in stops:
        mark = latest_marks.get(str(e.get("symbol")))
        if mark is None or mark <= 0:
            continue
        evaluated.append(e)
        avoided += 1 if mark < float(e.get("price") or 0) else 0
    return {
        "stops_taken": len(stops),
        "evaluable": len(evaluated),
        "avoided_further_decline": avoided,
        "effectiveness": (avoided / len(evaluated)) if evaluated else None,
        "avg_stop_ret_pct": (statistics.mean(
            [float(e.get("ret_pct") or 0.0) for e in stops])
            if stops else None),
    }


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


def build_report(broker: PaperBroker, cfg: AlphaConfig, tracker: dict,
                 exit_records: list[dict], live_marks: dict[str, float],
                 status: dict[str, str], now: float) -> dict:
    """Assemble the ENTIRE v2 report as one JSON-able dict (render + dump
    share this; guarantees the two never disagree)."""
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
            "opened_ts": pos.opened_ts,
            "shadow_fill": True})     # ALL fills assumed @ currentPrice

    closed = fifo_closed_trades(broker.fills)
    summary = summarize_trades(closed)
    curve = realized_curve(closed, broker.starting_cash)
    fees = fee_stats(broker.fills, summary["gross_win"])
    stops = stop_effectiveness(exit_records, live_marks)
    equity = broker.cash + total_mkt
    return {
        "generated_at": now,
        "shadow_note": SHADOW_NOTE,
        "rows": rows,
        "cash": broker.cash,
        "market_value": total_mkt,
        "equity": equity,
        "starting_cash": broker.starting_cash,
        "unrealized": total_unrl,
        "realized_pnl_broker": broker.realized_pnl,
        "closed_fifo_pnl": sum(t["pnl"] for t in closed),
        "summary": summary,
        "pnl_curve": curve,
        "fees": fees,
        "stop_effectiveness": stops,
    }


def render_report(rep: dict, win_rate: float | None) -> str:
    lines = []
    hdr = (f"{'SYMBOL':<16}{'QTY':>13}{'ENTRY':>13}{'MARK':>13}"
           f"{'UNRL$':>10}{'RET%':>8}{'AGE':>7}  EXITS")
    lines += [hdr, "-" * len(hdr)]
    for r in sorted(rep["rows"], key=lambda x: x["ret_pct"]):
        lines.append(
            f"{r['symbol']:<16}{r['qty']:>13.6f}{r['entry']:>13.6g}"
            f"{r['mark']:>13.6g}{r['unrealized']:>+10.2f}"
            f"{r['ret_pct']:>+8.2f}{r['age']:>7}  {r['exits']}")
    lines.append("-" * len(hdr))
    lines.append(
        f"cash={rep['cash']:.2f} market={rep['market_value']:.2f} "
        f"equity={rep['equity']:.2f} (start {rep['starting_cash']:.2f}, "
        f"total {rep['equity'] - rep['starting_cash']:+.2f})")
    lines.append(f"unrealized={rep['unrealized']:+.2f} | open winners="
                 f"{sum(1 for r in rep['rows'] if r['unrealized'] >= 0)}"
                 f"/{len(rep['rows'])}")
    lines.append(
        f"closed round-trips={rep['summary']['trades']} "
        f"fifo_pnl={rep['closed_fifo_pnl']:+.2f} "
        f"(broker realized={rep['realized_pnl_broker']:+.2f})")
    s = rep["summary"]
    if s["trades"]:
        lines.append(
            f"avg win={s['avg_win'] if s['avg_win'] is not None else 0:+.2f} "
            f"avg loss={s['avg_loss'] if s['avg_loss'] is not None else 0:+.2f} "
            f"expectancy/trade={s['expectancy']:+.2f}")
        lines.append(f"realized PnL curve since inception: "
                     f"{rep['curve_first']:s} -> {rep['curve_last']:s} "
                     f"({len(rep['pnl_curve'])} closed legs)")
    else:
        lines.append("expectancy: n/a (no completed round-trip yet)")
    fe = rep["fees"]
    fr = fe["fee_ratio_vs_gross_win"]
    lines.append(f"fees paid={fe['fees_total']:.2f} over {fe['fills']} fills"
                 + (f" | fee ratio={fr:.1%} of gross win" if fr is not None
                    else " | fee ratio n/a (no gross win yet)"))
    se = rep["stop_effectiveness"]
    eff = se["effectiveness"]
    lines.append(f"stop-effectiveness: {se['stops_taken']} stops taken"
                 + (f", {se['avoided_further_decline']}/{se['evaluable']} "
                    f"avoided further decline ({eff:.0%})"
                    if eff is not None else ", none evaluable vs live marks")
                 + (f", avg stop ret {se['avg_stop_ret_pct']:+.2f}%"
                    if se["avg_stop_ret_pct"] is not None else ""))
    if win_rate is None:
        lines.append("win-rate so far: n/a (no completed round-trip yet)")
    else:
        lines.append(f"win-rate so far: {s['wins']}/{s['trades']} = "
                     f"{win_rate:.1%}")
    lines.append(f"# {rep['shadow_note']}")
    return "\n".join(lines)


def save_docs(rep: dict, rendered: str) -> list[str]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    written = []
    txt_main = DOCS_DIR / "copycat_pnl_latest.txt"
    txt_stamp = DOCS_DIR / f"copycat_pnl_{stamp}.txt"
    json_stamp = DOCS_DIR / f"copycat_pnl_{stamp}.json"
    for path, payload in ((txt_main, rendered),
                          (txt_stamp, rendered),
                          (json_stamp, json.dumps(rep, indent=1))):
        path.write_text(payload if isinstance(payload, str) else payload)
        written.append(str(path))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true",
                    help="mark at entry prices; skip Centaur fetch")
    ap.add_argument("--json", action="store_true",
                    help="emit machine-readable JSON instead of a table")
    ap.add_argument("--save-docs", action="store_true",
                    help="persist the report under docs/ (challenge demo)")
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
    tracker_raw = json.loads(TRACKER_PATH.read_text()) \
        if TRACKER_PATH.exists() else {}
    tracker = tracker_raw.get("positions") or {}
    exit_records = tracker_raw.get("exits") or []

    rep = build_report(broker, cfg, tracker, exit_records, live_marks,
                       status, now)
    curve = rep["pnl_curve"]

    def iso(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M")

    rep["curve_first"] = (f"{iso(curve[0]['closed_ts'])} "
                          f"({curve[0]['cum_realized']:+.2f})") if curve \
        else "n/a"
    rep["curve_last"] = (f"{iso(curve[-1]['closed_ts'])} "
                         f"({curve[-1]['cum_realized']:+.2f})") if curve \
        else "n/a"
    win_rate = rep["summary"]["win_rate"]

    if args.json:
        print(json.dumps(rep, indent=1))
        if args.save_docs:
            print("\n".join(save_docs(rep, render_report(rep, win_rate))))
        return 0

    out = render_report(rep, win_rate)
    print(out)
    if args.save_docs:
        written = save_docs(rep, out)
        print(f"\n[saved] " + " | ".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
