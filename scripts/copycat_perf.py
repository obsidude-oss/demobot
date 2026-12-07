#!/usr/bin/env python3
"""CopyCat TG poll-cycle benchmark: real HTTP, phased latency breakdown.

Measures exactly what the daemon's run_cycle does — Centaur health probe,
leaders-book fetch + normalize, symbol enrichment, decide (rule engine), and
state persistence — against LIVE state-free copies of the broker/dedup stores
(the production state/ files are never touched, so the running daemon and the
benchmark cannot corrupt each other).

Usage:
    python scripts/copycat_perf.py --cycles 3 --label baseline \
        --out docs/copycat_perf_baseline.json

Output: per-cycle table (phase ms + total), medians saved to --out JSON with
git rev + timestamp so docs/ baselines are reproducible and comparable.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demobot.centaur_client import CentaurClient, normalize_leaders_book  # noqa: E402
from demobot.copycat import CopyRuleEngine, CopyRules, CopySignalStore    # noqa: E402
from demobot.notifier import Notifier                                     # noqa: E402
from demobot.paper import PaperBroker                                     # noqa: E402

PHASES = ["health", "book_fetch", "normalize", "enrich", "decide", "persist"]


def _git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except Exception:
        return "unknown"


def bench_one_cycle(client: CentaurClient, engine: CopyRuleEngine,
                    broker: PaperBroker, store: CopySignalStore,
                    broker_path: str, store_path: str) -> dict:
    """One instrumented poll cycle; returns phase timings in ms."""
    ph: dict[str, float] = {}

    t0 = time.perf_counter()
    hb = client.health()
    ph["health"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    raw = client.leaders_book()
    ph["book_fetch"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    positions = normalize_leaders_book(raw)
    ph["normalize"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    enriched = client.enrich_symbols(positions)
    ph["enrich"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    actions = engine.process(positions, broker, notifier=None)
    ph["decide"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    broker.save(broker_path)
    store.purge_expired()
    store.save()
    ph["persist"] = (time.perf_counter() - t0) * 1000

    changed = getattr(client, "last_book_changed", None)
    pages = getattr(client, "_symbols_pages_fetch", None)
    return {"total_ms": round(sum(ph.values()), 1),
            "phases_ms": {k: round(v, 1) for k, v in ph.items()},
            "positions": len(positions),
            "actions": len(actions),
            "healthy": bool(hb.get("ok")),
            "enriched_known": enriched,
            "book_changed": changed,
            "symbols_pages_fetch": pages}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="", help="write results JSON here")
    ap.add_argument("--min-win-rate", type=float, default=0.55)
    args = ap.parse_args(argv)

    broker_path = tempfile.mktemp(suffix="-perf-broker.json")
    store_path = tempfile.mktemp(suffix="-perf-store.json")

    rules = CopyRules(longs_only=True, min_win_rate=args.min_win_rate)
    broker = PaperBroker(starting_cash=10_000.0)
    engine = CopyRuleEngine(rules, store=(store := CopySignalStore(
        store_path, rules.dedup_ttl_sec)))
    client = CentaurClient()

    print(f"[perf] label={args.label} rev={_git_rev()} "
          f"cycles={args.cycles}")
    hdr = "  cyc | " + " | ".join(f"{p:>9}" for p in PHASES) + " |   total"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    rows = []
    for i in range(args.cycles):
        r = bench_one_cycle(client, engine, broker, store,
                            broker_path, store_path)
        rows.append(r)
        cells = " | ".join(f"{r['phases_ms'][p]:>8.1f}ms" for p in PHASES)
        print(f"  {i + 1:>3} | {cells} | {r['total_ms']:>7.1f}ms")
        time.sleep(0.5)

    med = {p: round(statistics.median(r["phases_ms"][p] for r in rows), 1)
           for p in PHASES}
    med_total = round(statistics.median(r["total_ms"] for r in rows), 1)
    print("-" * (len(hdr)))
    print(f"  MED | " + " | ".join(f"{med[p]:>8.1f}ms" for p in PHASES) +
          f" | {med_total:>7.1f}ms")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"label": args.label, "git_rev": _git_rev(),
                   "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                 time.gmtime()),
                   "cycles": args.cycles,
                   "medians_ms": {**med, "total": med_total},
                   "runs": rows}
        out_path.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"[perf] saved -> {out_path}")

    for tmp in (broker_path, store_path):
        Path(tmp).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
