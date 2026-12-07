#!/usr/bin/env python3
"""CopyCat TG poll loop — Telegram-social-copy paper trading on Centaur data.

Examples:
    python run_copycat.py --once                 # single poll cycle (cron-able)
    python run_copycat.py --interval 300         # every 5 minutes, forever
    python run_copycat.py --once --top-n 50 --verbose

Dry-run guarantee: without TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID in env the
Notifier prints alerts to stdout instead of sending.  Paper orders land in
state/copycat_broker.json, dedup state in state/copy_state.json.
The Centaur key comes from $CENTAUR_API_KEY or ../secrets/centaur.env
(outside this repo) and is never printed.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from demobot.centaur_client import CentaurClient
from demobot.copycat import (CopyRuleEngine, CopyRules,
                             TraderCopiesLedger, extract_close_events)
from demobot import copycat_alpha
from demobot.notifier import Notifier
from demobot.paper import PaperBroker
from demobot.resilience import CircuitBreaker

REPO = Path(__file__).resolve().parent
STATE_DIR = REPO / "state"
BROKER_PATH = STATE_DIR / "copycat_broker.json"
STORE_PATH = STATE_DIR / "copy_state.json"
FEED_LIMIT = 50          # /feed rows scanned per cycle for close events

_running = {"flag": True}


def _sigint(_sig, _frm):
    _running["flag"] = False


def run_cycle(client: CentaurClient, engine: CopyRuleEngine,
              broker: PaperBroker, notifier: Notifier,
              verbose: bool = False) -> dict:
    t0 = time.perf_counter()
    hb = client.health()
    positions = client.leader_positions()
    book_changed = client.last_book_changed
    if not book_changed and positions:
        # byte-identical book: cached positions already carry enriched
        # symbols from the cycle that first saw this payload
        enriched, enriched_txt = None, "delta-skip"
    else:
        enriched = client.enrich_symbols(positions)
        enriched_txt = f"{enriched}"

    if hb.get("ok"):
        print(f"[poll] Centaur healthy via {hb['endpoint']} | "
              f"leaders={len(set(p.trader_id for p in positions))} "
              f"| open positions={len(positions)} "
              f"| symbols known={enriched_txt}/{len(positions)}")
    else:
        print("[poll] WARN Centaur health check degraded; continuing with "
              f"leaders-book fetch ({len(positions)} positions)")

    # ---- exit copying: consume /feed close events for our paper copies ----
    closed = []
    if broker.positions:
        try:
            feed_payload, feed_fetched = client.feed_cached(limit=FEED_LIMIT)
            close_syms = {p.asset_id: p.symbol() for p in positions
                          if p.asset_id is not None and p.asset_symbol}
            closes = engine.process_exits(
                extract_close_events(feed_payload),
                broker, notifier=notifier, symbol_by_asset=close_syms)
            closed = [c.telegram_line() for c in closes]
        except RuntimeError as exc:
            print(f"[poll] WARN feed close-consume failed: {exc}")

    raw_book = copycat_alpha.raw_book_of(client)   # confluence + exit marks
    observer = getattr(engine, "observe_book", None)
    if raw_book is not None and callable(observer):
        observer(raw_book, positions)
    # feed the anti-cluster gate the /assets coarse class map (assetId ->
    # resolvedAssetClass|assetClass); additive: older engines without the
    # setter simply skip it
    meta_inj = getattr(engine, "set_asset_meta", None)
    if callable(meta_inj):
        meta_inj({aid: m.cluster_label() for aid, m in
                  getattr(client, "_symbols", {}).items()})

    actions = engine.process(positions, broker, notifier=notifier,
                             confluence_idx=engine.parse_confluence(
                                 client.last_raw_book()))
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    broker.save(str(BROKER_PATH))
    engine.store.purge_expired()
    engine.store.save()
    ledger = getattr(engine, "ledger", None)
    if ledger is not None:
        ledger.save()

    longs = sum(1 for p in positions if p.side == "long")
    eq = broker.equity({})
    cycle_ms = (time.perf_counter() - t0) * 1000
    assets_src = getattr(client, "last_assets_source", None)
    print(f"[poll] filterable longs={longs} shorts="
          f"{len(positions) - longs} | copies fired={len(actions)} "
          f"| paper equity={eq:.2f} cash={broker.cash:.2f} "
          f"open positions={len(broker.positions)} | "
          f"cycle={cycle_ms:.0f}ms book="
          f"{'fresh' if book_changed else 'cached'}"
          f"{' assets=' + assets_src if assets_src else ''}")
    if verbose:
        for a in actions:
            print("   ", a.telegram_line())
    return {"healthy": bool(hb.get("ok")), "positions": len(positions),
            "copies": len(actions), "equity": eq,
            "cycle_ms": round(cycle_ms, 1),
            "book_changed": bool(book_changed)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", type=float, default=300,
                    help="seconds between polls (default 300)")
    ap.add_argument("--once", action="store_true",
                    help="run one poll cycle and exit")
    ap.add_argument("--cycle-limit", type=int, default=0,
                    help="stop after N cycles (loop mode convenience)")
    ap.add_argument("--min-win-rate", type=float, default=0.55)
    ap.add_argument("--max-position-pct", type=float, default=2.0)
    ap.add_argument("--dedup-ttl-hours", type=float, default=168.0)
    ap.add_argument("--start-capital", type=float, default=10_000.0,
                    help="paper capital when no broker state exists")
    ap.add_argument("--dry-run-equity-marking", action="store_true",
                    help="alias kept for clarity; orders are always paper")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    signal.signal(signal.SIGINT, _sigint)

    rules = CopyRules(longs_only=True,
                      min_win_rate=args.min_win_rate,
                      max_position_pct=args.max_position_pct,
                      dedup_ttl_sec=args.dedup_ttl_hours * 3600)
    if os.path.exists(BROKER_PATH):
        broker = PaperBroker.load(str(BROKER_PATH))
    else:
        broker = PaperBroker(starting_cash=args.start_capital)
    engine = copycat_alpha.make_engine(rules, store_path=str(STORE_PATH),
                                       state_dir=str(STATE_DIR))
    assert engine.store is not None
    engine.ledger = TraderCopiesLedger(
        str(STATE_DIR / "copycat_trader_copies.json"))
    notifier = Notifier(prefix="[CopyCat TG]\n")
    client = CentaurClient()

    print(f"[copycat] start: paper start-cash {broker.cash:.2f} | "
          f"rules longs_only={rules.longs_only} "
          f"min_win_rate={rules.min_win_rate} "
          f"max_position_pct={rules.max_position_pct}% "
          f"dedup_ttl={args.dedup_ttl_hours}h | "
          f"telegram={'LIVE' if not notifier.dry_run else 'DRY-RUN (console)'}")
    cycle = 0
    breaker = CircuitBreaker()
    while _running["flag"]:
        # circuit breaker: 5 consecutive cycle failures -> 10min silent
        # pause; one-time alert on the trip, half-open probe afterwards
        waited = 0.0
        while not breaker.can_run() and _running["flag"]:
            if waited == 0.0:
                print(f"[copycat] circuit OPEN; cooling down "
                      f"{breaker.cooldown_sec:.0f}s (no polling)")
            time.sleep(min(5.0, breaker.cooldown_sec - waited))
            waited += 5.0
            if waited >= breaker.cooldown_sec:
                break
        if not breaker.can_run():
            break
        try:
            run_cycle(client, engine, broker, notifier, verbose=args.verbose)
            breaker.record_success()
        except (RuntimeError, OSError) as exc:
            tripped = breaker.record_failure()
            print(f"[poll] ERROR: {exc} "
                  f"(streak {breaker.consecutive_failures}"
                  f"/{breaker.threshold})")
            if tripped:
                print(f"[copycat] ALERT circuit OPEN: pausing polls for "
                      f"{breaker.cooldown_sec:.0f}s after "
                      f"{breaker.threshold} consecutive failures")
                try:
                    notifier.send(f"[CopyCat TG]\n[ALERT] circuit OPEN: "
                                  f"{breaker.threshold} consecutive poll "
                                  f"failures; paused "
                                  f"{breaker.cooldown_sec / 60:.0f}min. Last: "
                                  f"{exc}")
                except Exception:
                    pass                    # alert channel is best-effort
        cycle += 1
        if args.once or (args.cycle_limit and cycle >= args.cycle_limit):
            break
        slept = 0.0
        while slept < args.interval and _running["flag"]:
            time.sleep(min(5.0, args.interval - slept))
            slept += 5.0
    print(f"[copycat] done after {cycle} cycle(s); state in {STATE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
