#!/usr/bin/env python3
"""Fleet loop daemon: cycles MR-FARM scan, GRID corridors, CARRY accrual hourly."""
import subprocess, sys, time, json, glob, os, datetime

REPO = "/root/trading-business/demo-bot"
VAULT = "/root/trading-business/vault"

def log(msg):
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(os.path.join(VAULT, "bots", "fleet_loop.log"), "a") as f:
        f.write(line + "\n")

def cycle_carry():
    """Accrue all live carry positions (8h intervals elapsed)."""
    for path in glob.glob(os.path.join(REPO, "state", "carry_*.json")):
        st = json.load(open(path))
        entered = datetime.datetime.fromisoformat(st["entered_at"].replace("Z","+00:00"))
        now = datetime.datetime.now(datetime.timezone.utc)
        iv = int((now-entered).total_seconds()//28800)
        already = int((now-entered).total_seconds()//28800)  # naive; accrue delta only
        prev = st.get("intervals_credited", 0)
        delta = max(0, iv - prev)
        if delta:
            st["accrued_usd"] = round(st.get("accrued_usd",0)+st["expected_usd_per_8h"]*delta, 8)
            st["intervals_credited"] = iv
            st["last_accrual"] = now.isoformat(timespec="seconds")
            json.dump(st, open(path,"w"), indent=1)
            log(f"CARRY {st['pair']}: +${st['expected_usd_per_8h']*delta:.6f} ({delta} iv) total ${st['accrued_usd']}")
        else:
            log(f"CARRY {st['pair']}: no new interval (total ${st.get('accrued_usd',0)})")

def cycle_mr_grid():
    r = subprocess.run([sys.executable, "scripts/mr_farm_scan.py"], cwd=REPO,
                       capture_output=True, text=True, timeout=600)
    armed = [l for l in r.stdout.splitlines() if "ARMED-LONG" in l]
    log(f"MR-FARM: {len(armed)} armed of 20; waits={sum('WAIT' in l for l in r.stdout.splitlines())}")

log("fleet-loop started")
while True:
    try:
        cycle_carry()
        cycle_mr_grid()
    except Exception as e:
        log(f"ERR {e!r}")
    time.sleep(3600)
