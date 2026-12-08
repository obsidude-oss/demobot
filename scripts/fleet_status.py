#!/usr/bin/env python
"""Fleet status board — every member in one table, one truth.

Unifies into a single FleetCommander view:
  * registered bots rebuilt from demo-bot/state (carry_*.json, grid_*.json),
  * the COPYCAT daemon's paper broker as a VIEW-ONLY external member
    (parsed via demobot.fleet_io.load_copycat_equity — never written),

and prints: per-member table (equity, realized, positions, state), fleet
totals (equity / start / drawdown vs the -3% FLEET_DD_KILL ceiling) and a
one-line dashboard summary.

Telemetry: `--once` writes ONE snapshot to vault/perf_snapshots via
demobot.telemetry and exits.  `--loop` would run the hourly daemon — that
is an OPERATOR decision and is intentionally NOT started by this run.
"""
import argparse
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from demobot.fleet import FLEET_DD_KILL_PCT, FleetCommander   # noqa: E402
from demobot.fleet_io import (copycat_provider, fleet_registry,  # noqa: E402
                              load_copycat_equity)
from demobot.telemetry import write_snapshot                  # noqa: E402

STATE_DIR = os.path.join(REPO, "state")
VAULT_PERF = "/root/trading-business/vault/perf_snapshots"


def member_rows(fc: FleetCommander, marks: dict[str, float]) -> list[dict]:
    rows = []
    per_bot = fc.per_bot_equity(marks)
    for bid, bot in fc.registry.items():
        state = getattr(bot, "state", "-")
        fam = getattr(bot, "family", None) or bid.split("/")[0].upper()
        broker = getattr(bot, "broker", None)
        if broker is not None:
            realized = broker.realized_pnl
            npos = len(broker.positions)
        else:                                   # carry-ledger style bots
            realized = getattr(bot, "realized_net_total", 0.0)
            npos = 1 if state in ("OPEN", "ROTATING") else 0
        rows.append({"id": bid, "family": fam, "state": state,
                     "equity": per_bot.get(bid, 0.0), "realized": realized,
                     "positions": npos, "kind": "bot"})
    for mid, snap in fc.external_snapshots().items():
        if snap.get("external_failed"):
            rows.append({"id": mid, "family": snap.get("family", "?"),
                         "state": "UNREADABLE", "equity": 0.0, "realized": 0.0,
                         "positions": 0, "kind": "external",
                         "note": snap.get("error", "")})
            continue
        rows.append({"id": mid, "family": snap.get("family", "?"),
                     "state": snap.get("state", "-"),
                     "equity": float(snap.get("equity", 0.0)),
                     "realized": float(snap.get("realized_net", 0.0)),
                     "positions": len(snap.get("positions") or {}),
                     "kind": "external"})
    return rows


def render(fc: FleetCommander, marks: dict[str, float]) -> tuple[str, str]:
    rows = member_rows(fc, marks)
    eq = fc.fleet_equity(marks)
    dd = fc.drawdown_pct(marks)
    hdr = (f"{'MEMBER':<20}{'FAM':<9}{'STATE':<14}{'EQUITY':>12}"
           f"{'REALIZED':>11}{'POS':>5}  KIND")
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        lines.append(f"{r['id']:<20}{r['family']:<9}{str(r['state']):<14}"
                     f"{r['equity']:>12.2f}{r['realized']:>11.2f}"
                     f"{r['positions']:>5}  {r['kind']}"
                     + (f"  [{r['note']}]" if r.get("note") else ""))
    lines.append("-" * len(hdr))
    lines.append(f"{'FLEET TOTAL':<20}{'':<9}{'':<14}{eq:>12.2f}"
                 f"{sum(r['realized'] for r in rows):>11.2f}"
                 f"{sum(r['positions'] for r in rows):>5}")
    lines.append(f"start=${fc.start_equity:.2f}  drawdown={dd:+.2f}%  "
                 f"FLEET_DD_KILL at {fc.dd_kill_pct:.0f}% "
                 f"(kill floor ${fc.start_equity * (1 - fc.dd_kill_pct / 100.0):.2f})"
                 f"  latched={fc._kill_latched}")
    banner = (f"FLEET | eq=${eq:.2f}/{fc.start_equity:.0f}$ | dd={dd:+.2f}% "
              f"| members={len(rows)} "
              f"({sum(1 for r in rows if r['kind'] == 'external')} view-only)"
              f" | dd-kill@-{fc.dd_kill_pct:g}%")
    return "\n".join(lines), banner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--once", action="store_true",
                    help="single pass AND write one telemetry snapshot")
    ap.add_argument("--loop", action="store_true",
                    help="(operator daemon) hourly pass + snapshot; "
                         "NOT started implicitly")
    ap.add_argument("--state-dir", default=STATE_DIR)
    ap.add_argument("--perf-dir", default=VAULT_PERF)
    args = ap.parse_args(argv)

    registry, start = fleet_registry(args.state_dir)
    cc = load_copycat_equity(args.state_dir)
    if start <= 0:
        print("no fleet state found; nothing to command")
        return 1
    fc = FleetCommander(registry, fleet_start_equity=start)
    fc.register_external("copycat/tg", copycat_provider(args.state_dir))
    marks: dict[str, float] = {}          # paper marks default to entry price

    write = args.once or args.loop
    while True:
        table, banner = render(fc, marks)
        print(table)
        print(f"\n{banner}")
        if write:
            path = write_snapshot(args.perf_dir, fc.snapshot(marks))
            print(f"telemetry snapshot -> {path}")
        if not args.loop:
            break
        time.sleep(3600.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
