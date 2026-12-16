"""Fleet hook — endogeneity verdict for the MR fleet (ADDITIVE, read-only).

Reads the latest hawkes_scan CSV (written by scripts/hawkes_scan.py) and
returns a fleet-level verdict dict:

    {"regime": EXOGENOUS|MIXED|CASCADE|CRITICAL|UNKNOWN,
     "mr_override": "sleep"|"active",
     "contagion_leader": symbol-or-None,
     "rows": <number of scan rows read>}

Semantics:
  * regime  = the MOST SEVERE label across scanned symbols (one symbol in
    CASCADE means the tape is cascading somewhere we trade).
  * mr_override = "sleep" iff regime is CASCADE or CRITICAL — grid_mr_runner
    skips MR entries that cycle and logs [HAWKES-OVERRIDE].
  * contagion_leader = the scanned symbol with the highest fitted branching
    ratio (the most self-exciting tape we measure).  This is a univariate
    proxy; demobot.hawkes.multivariate_branching is the (approximate)
    directional layer when a full cross-symbol fit is run.
Fail-open: unreadable/empty CSV -> {"mr_override": "active", ...} so the
runner never stalls because the scan layer is missing.
"""
import csv
import math

CSV_PATH = "/root/trading-business/vault/trades/hawkes_scan_latest.csv"
_SEVERITY = {"EXOGENOUS": 0, "MIXED": 1, "CASCADE": 2, "CRITICAL": 3}


def endogeneity_verdict(csv_path: str = CSV_PATH) -> dict:
    """Scan the latest Hawkes CSV -> fleet regime verdict (fail-open)."""
    try:
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return {"regime": "UNKNOWN", "mr_override": "active",
                "contagion_leader": None, "rows": 0}
    if not rows:
        return {"regime": "UNKNOWN", "mr_override": "active",
                "contagion_leader": None, "rows": 0}
    regime, leader, leader_n = "UNKNOWN", None, -1.0
    for r in rows:
        label = (r.get("endogeneity") or "").strip()
        if label in _SEVERITY and _SEVERITY[label] > _SEVERITY.get(regime, -1):
            regime = label
        try:
            n = float(r.get("branching_ratio", ""))
        except (TypeError, ValueError):
            continue
        if math.isfinite(n) and n > leader_n:
            leader_n, leader = n, (r.get("symbol") or "").strip()
    mr = "sleep" if regime in ("CASCADE", "CRITICAL") else "active"
    return {"regime": regime, "mr_override": mr, "contagion_leader": leader,
            "rows": len(rows)}
