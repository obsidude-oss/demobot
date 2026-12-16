"""Quant engine — market-structure / delta / volume / sequence signal layer.

Owner directive: integrate quantitative analysis as a REAL signal layer that
feeds the existing bots (grid, MR).  This module is additive: it never
touches bot state, signatures, or the copycat daemon.  Consumers:

  * scripts/grid_mr_runner.py — GRID long fills inside a corridor require
    quant_score >= grid_min_score (55); MR entries at z <= -2 require a
    positive reversal-candle delta.
  * scripts/quant_scan.py — 10-symbol live scan table + CSV snapshot.

Honesty notes (kept true everywhere):
  * candle_delta_proxy() is a PROXY: volume distributed across the bar by
    where it closed.  The TRUE aggressor-side delta is fetch_agg_delta()
    from Binance /api/v3/aggTrades (m=True == buyer is the taker).
  * There is NO order-book depth anywhere in this layer — spoofing and
    iceberg games are invisible to it.  Structure/volume/delta only.
"""
import math
import os
import time

from demobot.market_data import BINANCE, _get

UPTREND = "UPTREND"
DOWNTREND = "DOWNTREND"
RANGE = "RANGE"

# --------------------------------------------------------------------------
# 1) STRUCTURE — fractal pivots, swing labels, trend classification
# --------------------------------------------------------------------------
def swing_detection(closes: list[float], highs: list[float],
                    lows: list[float], k: int = 2) -> dict:
    """Fractal pivots: index i is a pivot HIGH when highs[i] is strictly
    greater than the k bars on EACH side (pivot LOW: strictly lower).
    Returns {"pivot_highs": [(i, price)], "pivot_lows": [(i, price)]} —
    chronologically ordered, only fully-formed pivots (i-k >= 0, i+k < n).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    n = min(len(closes), len(highs), len(lows))
    ph, pl = [], []
    for i in range(k, n - k):
        if all(highs[i] > highs[i - j] and highs[i] > highs[i + j]
               for j in range(1, k + 1)):
            ph.append((i, float(highs[i])))
        if all(lows[i] < lows[i - j] and lows[i] < lows[i + j]
               for j in range(1, k + 1)):
            pl.append((i, float(lows[i])))
    return {"pivot_highs": ph, "pivot_lows": pl}


def label_swings(closes: list[float], highs: list[float],
                 lows: list[float], k: int = 2,
                 last_n: int = 6) -> list[str]:
    """Label the last `last_n` swings HH/HL/LH/LL.

    Each pivot is compared to the previous pivot OF THE SAME TYPE:
    pivot high > previous pivot high -> "HH", else "LH";
    pivot low  < previous pivot low  -> "LL", else "HL".
    The very first high/low has no predecessor and is unlabeled (skipped).
    """
    sw = swing_detection(closes, highs, lows, k=k)
    seq = sorted([(i, "H", p) for i, p in sw["pivot_highs"]]
                 + [(i, "L", p) for i, p in sw["pivot_lows"]])
    labels: list[str] = []
    prev_h = prev_l = None
    for _i, kind, px in seq:
        if kind == "H":
            if prev_h is not None:
                labels.append("HH" if px > prev_h else "LH")
            prev_h = px
        else:
            if prev_l is not None:
                labels.append("HL" if px > prev_l else "LL")
            prev_l = px
    return labels[-last_n:]


def structure_trend(swing_labels: list[str]) -> str:
    """UPTREND when the latest swing is HH right after an HL; DOWNTREND when
    LL right after an LH; RANGE otherwise (including <2 labels)."""
    if len(swing_labels) >= 2:
        latest, prior = swing_labels[-1], swing_labels[-2]
        if latest == "HH" and prior == "HL":
            return UPTREND
        if latest == "LL" and prior == "LH":
            return DOWNTREND
    return RANGE


# --------------------------------------------------------------------------
# 2) DELTA — candle proxy (approximation) + TRUE taker delta (aggTrades)
# --------------------------------------------------------------------------
def candle_delta_proxy(o: float, h: float, l: float, c: float,
                       v: float) -> float:
    """PROXY delta: volume * (close-open)/(high-low) — where in the bar the
    volume probably sat.  Degenerate bar (h == l) or junk inputs -> 0.0.
    This is NOT the true aggressor delta; use fetch_agg_delta() for that."""
    try:
        o, h, l, c, v = float(o), float(h), float(l), float(c), float(v)
    except (TypeError, ValueError):
        return 0.0
    if h <= l or v <= 0:
        return 0.0
    return v * (c - o) / (h - l)


def fetch_agg_delta(symbol: str, minutes: int = 60, limit: int = 500,
                    _get=_get) -> dict:
    """TRUE aggressor-side delta from Binance /api/v3/aggTrades (keyless).

    m=True  -> buyer is the taker  -> +qty (aggressive buying)
    m=False -> seller is the taker -> -qty
    Only trades inside the last `minutes` window (exchange ts T, ms) count.
    Returns {"delta_base": qty_buys-qty_sells, "delta_usd": signed notional,
    "trades": trades counted, "window_min": minutes}.
    """
    data = _get(f"{BINANCE}/api/v3/aggTrades",
                {"symbol": symbol, "limit": limit})
    cutoff_ms = (time.time() - minutes * 60.0) * 1000.0
    base = usd = 0.0
    n = 0
    for t in data or []:
        try:
            ts = float(t.get("T", 0))
            if ts < cutoff_ms:
                continue
            q, p = float(t["q"]), float(t["p"])
        except (TypeError, ValueError, KeyError):
            continue
        signed = q if t.get("m") else -q
        base += signed
        usd += signed * p
        n += 1
    return {"delta_base": base, "delta_usd": usd, "trades": n,
            "window_min": int(minutes)}


def fetch_ohlcv(symbol: str, interval: str = "1h", limit: int = 100,
                _get=_get) -> list[dict]:
    """Full OHLCV bars from Binance klines as dicts (t,o,h,l,c,v floats)."""
    data = _get(f"{BINANCE}/api/v3/klines",
                {"symbol": symbol, "interval": interval, "limit": limit})
    return [{"t": float(k[0]), "o": float(k[1]), "h": float(k[2]),
             "l": float(k[3]), "c": float(k[4]), "v": float(k[5])}
            for k in data]


def delta_confirmed(structure_break, delta_sign) -> bool:
    """A structure break is CONFIRMED when the taker flow agrees:
    break up   (+1) with positive delta, or
    break down (-1) with negative delta.  Anything else (incl. unknowns)
    is not confirmation."""
    sign = delta_sign if isinstance(delta_sign, (int, float)) else 0
    brk = (structure_break or "").strip().lower() \
        if isinstance(structure_break, str) else structure_break
    if brk in ("up", "+1", 1):
        return sign > 0
    if brk in ("down", "-1", -1):
        return sign < 0
    return False
