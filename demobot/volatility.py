"""Volatility toolkit for CopyCat — per-asset realized vol + adaptive exits.

Fixes two diagnosed weaknesses of the fixed-percentage alpha ladder:

  * FIXED -3%/+6% brackets ignore that a meme stock and a blue chip need
    different room: volatile assets got meaningless stop-outs, calm assets
    gave profits back waiting for +6%.  This module derives a per-asset
    "ATR proxy" (mean absolute return between successive observed Centaur
    currentPrices, accumulated in state/copycat_vol.json) and maps it to
    an exit bracket:

        stop_distance_pct = clamp(1.5 * ATRproxy, floor 1%, cap 8%)
                              (literal form of "stop = max(-1.5*ATR, -8%)")
        tp_distance_pct   = 2.0 * stop_distance_pct
        trail arm         = 1.0 * stop_distance_pct
        trail width       = 0.5 * stop_distance_pct

  * NO price history existed anywhere, so nothing could adapt.  The
    VolRegistry accumulates, per Centaur assetId:
      - "moves": |currentPrice/openPrice - 1| snapshots (holding-period
        dispersion, fallback vol source),
      - "prices": (ts, currentPrice) points actually observed by the poll
        loop (per-interval realized vol, PRIMARY source).

State file is NEW (state/copycat_vol.json) — existing broker / copy_state /
alpha schemas are untouched (rolling-restart safe: the running daemon keeps
its fixed brackets until restarted; both behaviors coexist).

Pure helpers (mean_abs_return_pct, vol_brackets, pearson, returns_of) are
unit-tested with hand-computed numbers; the registry degrades gracefully
(insufficient data -> None -> caller falls back to fixed brackets).
"""
from __future__ import annotations

import json
import os
import time

DEFAULT_STOP_CAP_PCT = 8.0      # "-8%" leg of max(-1.5*ATR, -8%)
DEFAULT_STOP_FLOOR_PCT = 1.0    # never tighter than 1% (noise guard)
DEFAULT_ATR_MULTIPLE = 1.5
DEFAULT_TP_MULTIPLE = 2.0
DEFAULT_ARM_MULTIPLE = 1.0
DEFAULT_TRAIL_MULTIPLE = 0.5


# --------------------------------------------------------------------------
# pure math
# --------------------------------------------------------------------------
def returns_of(prices: list) -> list[float]:
    """Simple per-step percent returns; drops non-positive/degenerate rows."""
    rets: list[float] = []
    for prev, cur in zip(prices, prices[1:]):
        try:
            prev_f, cur_f = float(prev), float(cur)
        except (TypeError, ValueError):
            continue
        if prev_f > 0 and cur_f > 0:
            rets.append(cur_f / prev_f - 1.0)
    return rets


def mean_abs_return_pct(prices: list) -> float | None:
    """Mean absolute step return (%) — the ATR proxy.

    Hand example: prices [100, 110, 90, 100] ->
      returns .10, -.181818..., +.111111...  mean-abs = .130970... -> 13.097%
    Returns None when fewer than 2 valid prices (no interval to measure).
    """
    rets = returns_of(prices)
    if len(rets) < 1:
        return None
    return sum(abs(r) for r in rets) / len(rets) * 100.0


def vol_brackets(atr_pct: float | None,
                 stop_cap_pct: float = DEFAULT_STOP_CAP_PCT,
                 stop_floor_pct: float = DEFAULT_STOP_FLOOR_PCT,
                 atr_multiple: float = DEFAULT_ATR_MULTIPLE,
                 tp_multiple: float = DEFAULT_TP_MULTIPLE,
                 arm_multiple: float = DEFAULT_ARM_MULTIPLE,
                 trail_multiple: float = DEFAULT_TRAIL_MULTIPLE
                 ) -> dict | None:
    """ATR proxy % -> full exit bracket (all values in PERCENT distances).

    stop = max(-atr_multiple*ATR, -cap) taken as a positive distance =
    clamp(atr_multiple*atr, floor, cap).  Degenerate inputs -> None so the
    caller falls back to the fixed ladder.
    """
    try:
        atr = float(atr_pct)
    except (TypeError, ValueError):
        return None
    if atr <= 0 or atr_multiple <= 0:
        return None
    floor = max(0.0, float(stop_floor_pct))
    cap = max(floor, float(stop_cap_pct))
    stop = max(floor, min(atr_multiple * atr, cap))
    return {
        "stop_pct": stop,
        "tp_pct": max(0.0, tp_multiple) * stop,
        "arm_pct": max(0.0, arm_multiple) * stop,
        "trail_pct": max(0.0, trail_multiple) * stop,
        "atr_pct": atr,
    }


def pearson(xs: list, ys: list) -> float | None:
    """Pearson correlation; None when degenerate (n<2 or zero variance)."""
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
    n = len(pts)
    if n < 2:
        return None
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    cov = sum((x - mx) * (y - my) for x, y in pts)
    vx = sum((x - mx) ** 2 for x, _ in pts)
    vy = sum((y - my) ** 2 for _, y in pts)
    if vx <= 0 or vy <= 0:
        return None
    import math
    return cov / math.sqrt(vx * vy)


def are_correlated(hist_a: list, hist_b: list, threshold: float = 0.85,
                   min_points: int = 8) -> bool:
    """True when the two price histories' returns correlate >= threshold.

    Used by the anti-cluster gate to merge assets whose return series move
    together (proxy for same-sector exposure) even when Centaur's asset
    class label is too coarse or missing.  Short/noisy histories -> False
    (fail open: only correlation EVIDENCE restricts entries).
    """
    ra, rb = returns_of(hist_a), returns_of(hist_b)
    n = min(len(ra), len(rb))
    if n < min_points:
        return False
    r = pearson(ra[-n:], rb[-n:])
    return r is not None and r >= threshold


# --------------------------------------------------------------------------
# registry (persisted per-asset history)
# --------------------------------------------------------------------------
class VolRegistry:
    """Per-assetId moving window of observed Centaur prices/moves.

    path=None -> in-memory only (tests / stateless deployments).  The JSON
    schema is own-file and versioned; corrupt files reset to empty (the
    registry is a derived statistic, never worth blocking a cycle over).
    """

    def __init__(self, path: str | None = None,
                 max_points: int = 240):
        self.path = path
        self.max_points = max(int(max_points), 8)
        self.assets: dict[str, dict] = {}
        self._load()

    # ------------------------------ ingestion -------------------------
    def observe(self, asset_id, entry_price, current_price, ts: float,
                price_status: str | None = "available") -> None:
        """Record one book sighting: |cur/open-1| snapshot + price point.

        Only priceStatus=='available' sightings are recorded — stale quotes
        would poison the vol estimate with frozen prices.
        """
        try:
            aid = int(asset_id)
            cur = float(current_price)
            opn = float(entry_price)
            t = float(ts)
        except (TypeError, ValueError):
            return
        if cur <= 0 or opn <= 0 or t <= 0:
            return
        if (price_status or "").strip().lower() != "available":
            return
        rec = self.assets.setdefault(str(aid), {"moves": [], "prices": [],
                                                "updated_at": t})
        rec["moves"].append(abs(cur / opn - 1.0))
        del rec["moves"][:-self.max_points]
        prices = rec["prices"]
        if prices and abs(prices[-1][0] - t) < 1e-6:
            prices[-1][1] = cur            # same tick: overwrite
        else:
            prices.append([t, cur])
        del prices[:-self.max_points]
        rec["updated_at"] = t

    # ------------------------------ queries ---------------------------
    def price_history(self, asset_id) -> list[float]:
        rec = self.assets.get(str(int(asset_id))) \
            if self._aid_ok(asset_id) else None
        return [p[1] for p in (rec or {}).get("prices", [])]

    @staticmethod
    def _aid_ok(asset_id) -> bool:
        try:
            int(asset_id)
            return True
        except (TypeError, ValueError):
            return False

    def atr_proxy_pct(self, asset_id,
                      min_points: int = 4) -> tuple[float, str] | None:
        """(ATRproxy %, source) for one asset; None when data is thin.

        Primary source: mean absolute return between successive observed
        prices (per-interval realized vol).  Fallback: mean |cur/open-1|
        dispersion (holding-period horizon — coarser, labeled as such).
        """
        if not self._aid_ok(asset_id):
            return None
        rec = self.assets.get(str(int(asset_id)))
        if not rec:
            return None
        prices = [p[1] for p in rec.get("prices", []) if len(p) == 2]
        if len(prices) >= max(2, min_points):
            val = mean_abs_return_pct(prices)
            if val is not None and val > 0:
                return val, "price_history"
        moves = [m for m in rec.get("moves", [])
                 if isinstance(m, (int, float))]
        if len(moves) >= max(2, min_points):
            return (sum(moves) / len(moves) * 100.0), "open_moves"
        return None

    def reference_vol_pct(self, min_points: int = 4) -> float | None:
        """Median ATR proxy across ALL known assets (inverse-vol anchor
        for sizing: an asset at reference vol gets a neutral multiplier)."""
        vals = []
        for aid in self.assets:
            got = self.atr_proxy_pct(aid, min_points=min_points)
            if got and got[1] == "price_history":
                vals.append(got[0])
        if not vals:
            return None
        vals.sort()
        n = len(vals)
        mid = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        return mid

    # ------------------------------ persistence -----------------------
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                raw = json.load(f)
            assets = raw.get("assets")
            if not isinstance(assets, dict):
                return
            for aid, rec in assets.items():
                if not isinstance(rec, dict):
                    continue
                moves = [float(m) for m in rec.get("moves", [])
                         if isinstance(m, (int, float))]
                prices = [[float(t), float(p)] for t, p in
                          rec.get("prices", [])
                          if isinstance(t, (int, float))
                          and isinstance(p, (int, float))]
                self.assets[str(aid)] = {"moves": moves, "prices": prices,
                                         "updated_at":
                                             float(rec.get("updated_at")
                                                   or 0.0)}
        except (OSError, ValueError, TypeError, IndexError):
            self.assets = {}

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": 1, "saved_at": time.time(),
                       "max_points": self.max_points,
                       "assets": self.assets}, f)
        os.replace(tmp, self.path)
