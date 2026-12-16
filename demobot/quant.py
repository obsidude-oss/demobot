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
