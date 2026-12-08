#!/usr/bin/env python
"""PERF-DASHBOARD (P4) — fleet performance rendered from telemetry archives.

Reads every vault/perf_snapshots/snap_YYYY-Www.json week file (written by
demobot.telemetry / `fleet_status.py --once`), rebuilds the fleet-equity
timeline and renders vault/perf_snapshots/dashboard_latest.md:

  * a per-ISO-week markdown table (samples, min/max/last equity, week delta),
  * an overall unicode sparkline of the full equity timeline,

and prints the same markdown to the console (console-friendly).  Pure
presentation: it NEVER writes telemetry, only the dashboard markdown.

Usage:
    python scripts/fleet_dashboard.py                # default vault paths
    python scripts/fleet_dashboard.py --perf-dir DIR --out FILE
"""
import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

VAULT_PERF = "/root/trading-business/vault/perf_snapshots"
SPARK_CHARS = "▁▂▃▄▅▆▇█"


def collect_equity_points(perf_dir: str) -> list[dict]:
    """Flatten every week file into [{'ts', 'fleet_equity'}] sorted by ts.

    Duplicate timestamps keep the LAST occurrence (fresher corrections
    win); unreadable or non-array week files are skipped, never fatal.
    """
    pts: dict[float, dict] = {}
    for path in sorted(glob.glob(os.path.join(perf_dir, "snap_*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                arr = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(arr, list):
            continue
        for p in arr:
            if not isinstance(p, dict):
                continue
            ts = p.get("ts")
            eq = p.get("fleet_equity")
            if not isinstance(ts, (int, float)) or \
                    not isinstance(eq, (int, float)):
                continue
            pts[float(ts)] = {"ts": float(ts), "fleet_equity": float(eq)}
    return [pts[k] for k in sorted(pts)]


def week_of(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    iso = dt.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def week_table(points: list[dict]) -> list[dict]:
    """One row per ISO week: samples, min, max, last, delta vs week open."""
    rows: dict[str, dict] = {}
    for p in points:
        wk = week_of(p["ts"])
        r = rows.setdefault(wk, {"week": wk, "n": 0, "min": None,
                                 "max": None, "last": None, "delta_pct": None})
        eq = p["fleet_equity"]
        if r["last"] is None:
            r["open_eq"] = eq
        r["n"] += 1
        r["min"] = eq if r["min"] is None else min(r["min"], eq)
        r["max"] = eq if r["max"] is None else max(r["max"], eq)
        r["last"] = eq
        r["delta_pct"] = (eq / r["open_eq"] - 1.0) * 100.0 \
            if r["open_eq"] else None
    return list(rows.values())


def sparkline(values: list[float]) -> str:
    """Unicode sparkline: min->▁, max->█, 8 quantisation levels."""
    if not values:
        return ""
    lo, hi = min(values), max(values)
    if hi <= lo:
        return SPARK_CHARS[3] * len(values)      # flat: middle rung
    n = len(SPARK_CHARS)
    return "".join(SPARK_CHARS[min(n - 1, int((v - lo) / (hi - lo) * (n - 1)))]
                   for v in values)


def render_md(points: list[dict], perf_dir: str,
              generated: str | None = None) -> str:
    generated = generated or datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    lines = [f"# FLEET PERF DASHBOARD — {generated}",
             "",
             f"_source: `{perf_dir}/snap_*.json` (telemetry week archives)_",
             ""]
    if not points:
        lines += ["No telemetry snapshots yet — run `scripts/fleet_status.py "
                  "--once` to seed the archive.", ""]
        return "\n".join(lines) + "\n"
    eqs = [p["fleet_equity"] for p in points]
    lines += ["## Equity timeline", "",
              f"```text",
              f"{sparkline(eqs)}",
              f"```",
              "",
              f"- samples: {len(eqs)}   first: {eqs[0]:.2f}   "
              f"last: {eqs[-1]:.2f}   "
              f"net: {(eqs[-1] / eqs[0] - 1) * 100:+.2f}%",
              "",
              "| Week | Samples | Min | Max | Last | Week Δ% |",
              "|------|--------:|----:|----:|-----:|--------:|"]
    for r in week_table(points):
        delta = f"{r['delta_pct']:+.2f}%" if r["delta_pct"] is not None else "-"
        lines.append(f"| {r['week']} | {r['n']} | {r['min']:.2f} | "
                     f"{r['max']:.2f} | {r['last']:.2f} | {delta} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--perf-dir", default=VAULT_PERF)
    ap.add_argument("--out", default=None,
                    help="default <perf-dir>/dashboard_latest.md")
    args = ap.parse_args(argv)
    out = args.out or os.path.join(args.perf_dir, "dashboard_latest.md")

    points = collect_equity_points(args.perf_dir)
    md = render_md(points, args.perf_dir)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md, end="")
    print(f"dashboard -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
