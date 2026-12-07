#!/usr/bin/env python3
"""REAL funding-carry sweep (keyless): rank Binance USD-M perpetuals by
annualized funding, print the top table, archive the run JSON.

    python scripts/carry_scan.py [--min-yield 8] [--limit 10]

Output JSON: /root/trading-business/vault/research/carry_scan_<date>.json
(valley archive, deliberately OUTSIDE the repo per ARCHITECTURE.md).
Paper-only: rates are instantaneous prints — see README Carry section for
why 30-60% paper annualizations compress to 5-12%/yr net of compression,
flips, basis and round-trip costs.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from demobot.carry_scanner import (CarryScanError, fetch_premium_index,  # noqa
                                   fetch_universe, scan_top)

VAULT_RESEARCH = Path("/root/trading-business/vault/research")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-yield", type=float, default=8.0)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--all-count", action="store_true",
                    help="print universe stats even when yields are thin")
    args = ap.parse_args(argv)

    t0 = time.time()
    try:
        universe = fetch_universe()
        top = scan_top(min_yield_pct=args.min_yield, limit=args.limit)
    except CarryScanError as e:
        print(f"SCAN BLOCKED: {e}", file=sys.stderr)
        return 2
    except Exception as e:                     # noqa: BLE001
        print(f"SCAN FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    dt = datetime.now(timezone.utc)
    header = (f"carry scan {dt.isoformat(timespec='seconds')} | "
              f"universe={len(universe)} tradable perps | "
              f"cleared {args.min_yield:g}%/yr: "
              f"{len(top)} (showing up to {args.limit})")
    print(header)
    cols = (f"{'pair':<16}{'ann.%/yr':>9}{'8h.%':>9}{'mark':>14}"
            f"{'basis%':>8}  note")
    print(cols)
    print("-" * len(cols))
    rows = []
    for o in top:
        print(f"{o.pair:<16}{o.funding_8h_annualized_pct:>9.2f}"
              f"{o.rate_8h_pct:>9.4f}{o.mark:>14.6g}"
              f"{o.basis_pct:>8.3f}  {o.capacity_note}")
        rows.append(o.as_dict())
    if not top:
        print("(nothing cleared the yield floor — compression cycle)")

    payload = {
        "generated_utc": dt.isoformat(timespec="seconds"),
        "source": "fapi.binance.com/fapi/v1/premiumIndex (+exchangeInfo)",
        "runtime_sec": round(time.time() - t0, 2),
        "universe_count": len(universe),
        "min_yield_pct": args.min_yield,
        "paper_disclaimer": ("instantaneous funding prints; historical "
                             "expectation 5-12%/yr net of compression, "
                             "flips, basis and 4-leg round-trip costs"),
        "opportunities": rows,
    }
    VAULT_RESEARCH.mkdir(parents=True, exist_ok=True)
    out = VAULT_RESEARCH / f"carry_scan_{dt.date().isoformat()}.json"
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\nsaved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
