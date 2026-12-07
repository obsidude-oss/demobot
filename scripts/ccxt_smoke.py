#!/usr/bin/env python3
"""Keyless connectivity probe: proves ccxt reaches Binance from this box.

Hits only PUBLIC endpoints (no API keys involved, safe anywhere):
  ping, fetch_time, fetch_ticker(BTC/USDT)

Usage: python scripts/ccxt_smoke.py
Exit code 0 = plumbing OK, 1 = unreachable/error.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demobot.ccxt_broker import HAS_CCXT  # noqa: E402


def main() -> int:
    if not HAS_CCXT:
        print("SKIP: ccxt not installed (pip install ccxt)")
        return 2
    import ccxt

    ex = ccxt.binance({"enableRateLimit": True})
    t0 = time.time()
    # /api/v3/ping via ccxt's implicit-method bridge (unified ping() is JS-only)
    pong = getattr(ex, "publicGetPing", lambda: {"pong": False})()
    server_ms = ex.fetch_time() or 0
    skew_ms = server_ms - int(time.time() * 1000)
    ticker = ex.fetch_ticker("BTC/USDT")
    dt = time.time() - t0

    out = {
        "exchange": ex.id,
        "ping": pong if isinstance(pong, (dict, str)) else repr(pong),
        "server_time_utc": time.strftime("%Y-%m-%d %H:%M:%S",
                                         time.gmtime(server_ms / 1000)),
        "clock_skew_ms": skew_ms,
        "btc_usdt_last": ticker.get("last"),
        "rtt_seconds": round(dt, 3),
    }
    print(json.dumps(out, indent=2))
    assert server_ms > 0, "fetch_time returned non-positive epoch ms"
    assert ticker.get("last"), "ticker returned no last price"
    print("SMOKE OK: ccxt -> binance public endpoints reachable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
