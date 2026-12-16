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


# --------------------------------------------------------------------------
# 3) VOLUME — relative volume, OBV slope, volume-confirmed moves
# --------------------------------------------------------------------------
def rel_volume(vols: list[float], lookback: int = 20) -> float:
    """Last bar's volume vs the MEAN of the `lookback` bars BEFORE it (the
    last bar is excluded from its own baseline so a spike can't dilute
    itself).  Returns 0.0 for thin/degenerate input."""
    if len(vols) < 2:
        return 0.0
    baseline = vols[max(0, len(vols) - 1 - lookback):-1]
    try:
        mean = sum(float(x) for x in baseline) / len(baseline)
    except (TypeError, ValueError):
        return 0.0
    if mean <= 0:
        return 0.0
    try:
        return float(vols[-1]) / mean
    except (TypeError, ValueError):
        return 0.0


def obv(closes: list[float], vols: list[float]) -> list[float]:
    """On-balance volume: add the bar's volume on an up close, subtract on a
    down close, carry on a flat close.  Starts at 0."""
    out = [0.0]
    for i in range(1, min(len(closes), len(vols)) ):
        prev, cur = float(closes[i - 1]), float(closes[i])
        v = float(vols[i])
        if cur > prev:
            out.append(out[-1] + v)
        elif cur < prev:
            out.append(out[-1] - v)
        else:
            out.append(out[-1])
    return out


def obv_slope_sign(closes: list[float], vols: list[float],
                   n: int = 5) -> int:
    """Sign of the OBV move over the last n bars: +1 accumulating,
    -1 distributing, 0 flat/undetermined (too little data)."""
    series = obv(closes, vols)
    if len(series) < n + 1:
        return 0
    delta = series[-1] - series[-1 - n]
    return 1 if delta > 0 else (-1 if delta < 0 else 0)


def volume_confirmed_move(move_pct: float, relvol: float,
                          min_relvol: float = 1.5) -> bool:
    """A price move is meaningful only when it happens on elevated volume:
    relvol >= min_relvol (1.5x baseline) AND the move is non-zero."""
    try:
        moved = float(move_pct) != 0.0
        rv = float(relvol)
    except (TypeError, ValueError):
        return False
    return moved and rv >= min_relvol


# --------------------------------------------------------------------------
# 4) SEQUENCE — consecutive-close runs and blowoff exhaustion
# --------------------------------------------------------------------------
def candle_signs(closes: list[float]) -> list[int]:
    """Sign of each close-to-close change: +1 / -1 / 0 (flat)."""
    out = []
    for prev, cur in zip(closes, closes[1:]):
        try:
            d = float(cur) - float(prev)
        except (TypeError, ValueError):
            out.append(0)
            continue
        out.append(1 if d > 0 else (-1 if d < 0 else 0))
    return out


def run_length(signs: list[int]) -> int:
    """Consecutive same-sign closes ending at the latest bar (trailing run;
    0 for an empty tape)."""
    if not signs:
        return 0
    last = signs[-1]
    n = 0
    for s in reversed(signs):
        if s == last:
            n += 1
        else:
            break
    return n


def exhaustion(run_len: int, relvol: float, min_run: int = 5,
               spike: float = 1.5) -> bool:
    """Blowoff exhaustion: a long one-directional close run (>= min_run
    bars) AND a volume spike (relvol >= spike) — the crowd is chasing."""
    try:
        return run_len >= min_run and float(relvol) >= spike
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------
# 5) QUANT SCORE — 0-100 composite; every sub-score is documented below
# --------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "weights": {              # max points per component (sum = 100)
        "structure": 30.0,    # market-structure alignment with the side
        "delta": 25.0,        # taker delta confirms the structure break
        "relvolume": 20.0,    # last bar traded >= 1.5x its baseline
        "position": 15.0,     # vol-normalized position-in-range edge
        "sequence": 10.0,     # healthy (non-exhausted) close-run alignment
    },
    "thresholds": {
        "grid_min_score": 55.0,   # GRID long fills inside corridor need >= this
        "mr_z_entry": -2.0,       # MR stretch threshold (z <= -2)
        "relvol_confirmed": 1.5,  # full relvolume points at >= 1.5x
        "relvol_half": 1.0,       # half points at >= 1.0x (average tape)
        "exhaustion_run": 5,      # close-run length that risks exhaustion
        "vol_spike": 1.5,         # relvol that turns a run into a blowoff
        "swing_k": 2,             # fractal bars each side for pivots
        "relvol_lookback": 20,    # baseline bars for rel_volume
        "range_lookback": 120,    # window for position-in-range
    },
}


def load_quant_config(path: str | None = None) -> dict:
    """Merge quant.toml over DEFAULT_CONFIG (missing file / bad TOML /
    missing keys all fall back to the compiled defaults)."""
    import tomllib

    cfg = {"weights": dict(DEFAULT_CONFIG["weights"]),
           "thresholds": dict(DEFAULT_CONFIG["thresholds"])}
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "quant.toml")
    if not os.path.exists(path):
        return cfg
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return cfg
    for section in ("weights", "thresholds"):
        for key, val in (raw.get(section) or {}).items():
            if key in cfg[section] and isinstance(val, (int, float)) \
                    and not isinstance(val, bool):
                cfg[section][key] = val
    return cfg


def structure_break_of(closes: list[float], highs: list[float],
                       lows: list[float], k: int = 2) -> str | None:
    """'up' when the latest close stands ABOVE the last pivot high,
    'down' when BELOW the last pivot low, else None (inside structure)."""
    if not closes:
        return None
    sw = swing_detection(closes, highs, lows, k=k)
    px = float(closes[-1])
    if sw["pivot_highs"] and px > sw["pivot_highs"][-1][1]:
        return "up"
    if sw["pivot_lows"] and px < sw["pivot_lows"][-1][1]:
        return "down"
    return None


def quant_score(d: dict, cfg: dict | None = None) -> dict:
    """Composite 0-100 confluence score.  `d` (symbol dict) fields:

      trend           UPTREND / DOWNTREND / RANGE   (structure_trend)
      side            "long" or "short"             (what we want to do)
      structure_break "up" / "down" / None          (structure_break_of)
      delta_sign      +1 / -1 / 0                   (agg delta or proxy)
      relvol          last-bar relative volume      (rel_volume)
      range_pos       0..1 position in the range    (0 = range low)
      run             trailing same-sign close run  (run_length)

    Sub-scores (weights from quant.toml [weights], thresholds [thresholds]):
      structure 30: 30 trend aligns with side; 15 RANGE (neutral for
                    corridor trading); 0 trend opposes the side.
      delta     25: 25 when delta_confirmed(break, sign), else 0.
      relvolume 20: 20 at relvol >= 1.5; 10 at >= 1.0; else 0.
      position  15: long -> 15*(1-range_pos) (lower in the range is better
                    for a long); short -> 15*range_pos; unknown -> 7.5.
      sequence  10: run==0 -> 5 (no information); 0<run<5 aligned -> 10;
                    run>=5 WITH volume spike (blowoff) -> 0; run>=5
                    without spike -> 5.
    Returns the full breakdown dict (score + each component + context)
    for logging.
    """
    cfg = cfg or load_quant_config()
    w, th = cfg["weights"], cfg["thresholds"]
    side = str(d.get("side") or "long").strip().lower()
    trend = d.get("trend") or RANGE

    aligned = ((trend == UPTREND and side == "long")
               or (trend == DOWNTREND and side == "short"))
    s_structure = w["structure"] * (1.0 if aligned
                                    else 0.5 if trend == RANGE else 0.0)

    confirmed = delta_confirmed(d.get("structure_break"), d.get("delta_sign"))
    s_delta = w["delta"] if confirmed else 0.0

    try:
        rv = float(d.get("relvol") or 0.0)
    except (TypeError, ValueError):
        rv = 0.0
    if rv >= th["relvol_confirmed"]:
        s_relvol = w["relvolume"]
    elif rv >= th["relvol_half"]:
        s_relvol = w["relvolume"] / 2.0
    else:
        s_relvol = 0.0

    pos = d.get("range_pos")
    if pos is None:
        s_pos = w["position"] / 2.0
        pos_f = None
    else:
        try:
            pos_f = max(0.0, min(1.0, float(pos)))
        except (TypeError, ValueError):
            pos_f = None
            s_pos = w["position"] / 2.0
        else:
            s_pos = w["position"] * ((1.0 - pos_f) if side == "long"
                                     else pos_f)

    try:
        run = int(d.get("run") or 0)
    except (TypeError, ValueError):
        run = 0
    if run <= 0:
        s_seq = w["sequence"] / 2.0
    elif run < th["exhaustion_run"]:
        s_seq = w["sequence"]
    elif exhaustion(run, rv, th["exhaustion_run"], th["vol_spike"]):
        s_seq = 0.0
    else:
        s_seq = w["sequence"] / 2.0

    return {
        "score": round(s_structure + s_delta + s_relvol + s_pos + s_seq, 1),
        "structure": round(s_structure, 1),
        "delta": round(s_delta, 1),
        "relvolume": round(s_relvol, 1),
        "position": round(s_pos, 1),
        "sequence": round(s_seq, 1),
        "context": {"trend": trend, "side": side, "relvol": round(rv, 3),
                    "run": run, "structure_break": d.get("structure_break"),
                    "delta_sign": d.get("delta_sign"),
                    "range_pos": pos_f,
                    "confirmed": confirmed},
    }


# --------------------------------------------------------------------------
# 5b) BOT GATES — the hooks the runner wraps its cycle calls with
# --------------------------------------------------------------------------
def quant_gate_grid(closes: list[float], highs: list[float],
                    lows: list[float], vols: list[float],
                    cfg: dict | None = None, delta_sign: int | None = None,
                    side: str = "long") -> dict:
    """GRID admission snapshot: ARM only when quant_score >= grid_min_score
    (default 55).  delta_sign falls back to the last candle's PROXY delta
    when no aggTrades delta is supplied.  ADDITIVE: callers wrap their
    existing cycle() call with this — signatures and state are untouched."""
    cfg = cfg or load_quant_config()
    th = cfg["thresholds"]
    k = int(th["swing_k"])
    labels = label_swings(closes, highs, lows, k=k)
    trend = structure_trend(labels)
    rv = rel_volume(vols, lookback=int(th["relvol_lookback"]))
    run = run_length(candle_signs(closes))
    brk = structure_break_of(closes, highs, lows, k=k)
    if delta_sign is None and closes and vols:
        o = float(closes[-2]) if len(closes) > 1 else float(closes[-1])
        proxy = candle_delta_proxy(o, highs[-1], lows[-1], closes[-1],
                                   vols[-1])
        delta_sign = 1 if proxy > 0 else (-1 if proxy < 0 else 0)
    win = closes[-int(th["range_lookback"]):]
    lo, hi = (min(win), max(win)) if win else (0.0, 0.0)
    pos = ((float(closes[-1]) - lo) / (hi - lo)) if hi > lo else None
    bd = quant_score({"trend": trend, "side": side,
                      "structure_break": brk, "delta_sign": delta_sign,
                      "relvol": rv, "range_pos": pos, "run": run}, cfg)
    bd["verdict"] = "ARM" if bd["score"] >= th["grid_min_score"] else "BLOCK"
    bd["labels"] = labels
    return bd


def quant_gate_mr(z: float, delta_sign, cfg: dict | None = None
                  ) -> tuple[bool, str]:
    """MR admission at a stretched tape: z <= mr_z_entry (-2) AND the
    reversal candle's delta is POSITIVE (buyers absorbing the dip — the
    MR mirror of delta_confirmed).  Returns (allowed, reason)."""
    cfg = cfg or load_quant_config()
    th = cfg["thresholds"]
    try:
        zf = float(z)
    except (TypeError, ValueError):
        return False, "z unreadable"
    if zf > th["mr_z_entry"]:
        return False, f"z={zf:.2f} > {th['mr_z_entry']}"
    try:
        sign = int(delta_sign)
    except (TypeError, ValueError):
        return False, "delta unreadable"
    if sign <= 0:
        return False, "reversal candle delta not positive"
    return True, f"z={zf:.2f} <= {th['mr_z_entry']} with +delta"
