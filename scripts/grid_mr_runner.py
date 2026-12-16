#!/usr/bin/env python3
"""Grid+MR live paper runner: cycles ARMED corridors & MR bots against real closes."""
import sys, time, json, glob, os, datetime
sys.path.insert(0, "/root/trading-business/demo-bot")
from demobot.market_data import klines
from demobot.grid import GridBot
from demobot.regime import RegimeDetector
from demobot.indicators import sma
import demobot.quant as quant  # ADDITIVE quant signal layer (no signature changes)

REPO="/root/trading-business/demo-bot"
LEDGER="/root/trading-business/vault/trades/TRADE_LEDGER.csv"
QCFG=quant.load_quant_config()

def log(m):
    line=f"[{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}] {m}"
    print(line, flush=True)
    open("/root/trading-business/vault/bots/fleet_loop.log","a").write(line+"\n")

def ledger(bot_id, rows):
    if not rows: return
    with open(LEDGER,"a") as f:
        for r in rows: f.write(",".join(str(x) for x in r)+"\n")

def quant_grid_snapshot(sym):
    """Quant admission snapshot for GRID longs (1h OHLCV, proxy delta)."""
    bars=quant.fetch_ohlcv(sym,"1h",max(60,QCFG["thresholds"]["range_lookback"]))
    closes=[b["c"] for b in bars]; highs=[b["h"] for b in bars]
    lows=[b["l"] for b in bars]; vols=[b["v"] for b in bars]
    return quant.quant_gate_grid(closes,highs,lows,vols,cfg=QCFG)

def run_grid():
    csv=glob.glob("/root/trading-business/vault/trades/grid_scan_latest.csv")[0]
    import csv as _csv
    armed=[r for r in _csv.DictReader(open(csv)) if r["verdict"]=="ARMED-GRID"][:5]
    for r in armed:
        sym=r["symbol"]
        sp=os.path.join(REPO,"state",f"grid_{sym}.json")
        g=GridBot.from_state(sp) if os.path.exists(sp) and hasattr(GridBot,"from_state") else GridBot(symbol=sym)
        # arm from 300 closes if needed
        closes=klines(sym,"1h",300)
        if hasattr(g,"state") and getattr(g,"state","IDLE")=="IDLE":
            try: g.arm(closes)
            except Exception as e: log(f"GRID {sym} arm err {e!r}"); continue
        px=closes[-1]
        # ADDITIVE quant gate: GRID long fills inside the corridor require
        # quant_score >= grid_min_score (quant.toml).  Fail-CLOSED on a low
        # score (skip the cycle), fail-OPEN on data errors (the live cycle
        # itself must never be broken by the new layer).
        try:
            snap=quant_grid_snapshot(sym)
            ctx=snap["context"]
            if snap["verdict"]!="ARM":
                log(f"QUANT BLOCK GRID {sym}: score={snap['score']} < {QCFG['thresholds']['grid_min_score']} (trend={ctx['trend']} relvol={ctx['relvol']} run={ctx['run']} brk={ctx['structure_break']})")
                continue
            log(f"QUANT ARM GRID {sym}: score={snap['score']} (struct={snap['structure']} delta={snap['delta']} relvol={snap['relvolume']} pos={snap['position']} seq={snap['sequence']})")
        except Exception as e:
            log(f"QUANT gate unavailable {sym}: {e!r}; proceeding fail-open")
        fills=g.cycle(px)
        if fills:
            log(f"GRID {sym}: {len(fills)} fills @ {px}")
            ledger("B-004",[[datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),"B-004","grid",sym,f.get("side","?"),f.get("qty",""),px,"", "", "", "grid live cycle"] for f in fills])
        try: g.save()
        except Exception as e: log(f"GRID {sym} save err {e!r}")

def run_mr():
    csv="/root/trading-business/vault/trades/mr_scan_latest.csv"
    import csv as _csv
    rows=list(_csv.DictReader(open(csv)))
    armed=[r for r in rows if r["verdict"]=="ARMED-LONG"][:5]
    # ADDITIVE hawkes gate: CASCADE/CRITICAL endogeneity on any scanned
    # symbol -> MR entries sleep this cycle.  Fail-OPEN (scan missing or
    # unreadable -> active); never blocks the runner itself.
    try:
        import demobot.fleet_hook_hawkes as hawkes_hook
        hv=hawkes_hook.endogeneity_verdict()
        if hv["mr_override"]=="sleep":
            log(f"[HAWKES-OVERRIDE] MR entries skipped this cycle: regime={hv['regime']} contagion_leader={hv['contagion_leader']} rows={hv['rows']}")
            return
        if hv["regime"]!="UNKNOWN":
            log(f"[HAWKES] endogeneity regime={hv['regime']} leader={hv['contagion_leader']}: MR entries active")
    except Exception as e:
        log(f"[HAWKES-OVERRIDE] unavailable ({e!r}); proceeding fail-open")
    for r in armed:
        sym=r["symbol"]
        try: z=float(r["z"])
        except (KeyError,TypeError,ValueError): z=None
        # ADDITIVE quant gate: MR entries at z<=-2 additionally require the
        # reversal candle's delta to be POSITIVE (buyers absorbing the dip).
        quant_note=""
        if z is not None:
            try:
                bars=quant.fetch_ohlcv(sym,"1h",30)
                b=bars[-1]
                dl=quant.candle_delta_proxy(b["o"],b["h"],b["l"],b["c"],b["v"])
                sign=1 if dl>0 else (-1 if dl<0 else 0)
                ok,why=quant.quant_gate_mr(z,sign,cfg=QCFG)
                quant_note=f"; QUANT {'PASS' if ok else 'BLOCK'} ({why}; candle_delta_proxy={dl:.3f})"
            except Exception as e:
                quant_note=f"; QUANT unavailable ({e!r})"
        log(f"MR {sym}: armed per scan; live exec wired at next z<=-2 close (z={r['z'][:5]}){quant_note}")

log("grid+mr runner started")
while True:
    try:
        run_grid(); run_mr()
    except Exception as e:
        log(f"ERR {e!r}")
    time.sleep(900)
