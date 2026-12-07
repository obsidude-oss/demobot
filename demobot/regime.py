"""RegimeDetector — ADX(14)-based market-regime classifier with hysteresis.

Doctrine (vault/ARCHITECTURE.md princ. 3 + RESEARCH_LOG R2): mean-reversion
bots are only allowed to trade sideways tape.  Classification rules:

  raw regime:
    ADX(14) < 20                -> SIDEWAYS
    ADX(14) >= 20, DI+ >= DI-   -> TRENDING_UP
    ADX(14) >= 20, DI+ <  DI-   -> TRENDING_DOWN

  hysteresis (kill-switch stability):
    entering SIDEWAYS is immediate (conservative for a MR farm);
    LEAVING SIDEWAYS requires `exit_confirm` (default 3) consecutive
    raw non-SIDEWAYS readings of the SAME direction — a whipsaw ADX
    blip must not strand open mean-reversion positions.

Insufficient history (fewer bars than needed for the first smoothed ADX
value, i.e. < 2*period) classifies as SIDEWAYS: the farm simply refuses
entries until tape history accumulates; stops/kill-switch protect live
positions in that window.
"""
import math

SIDEWAYS = "SIDEWAYS"
TRENDING_UP = "TRENDING_UP"
TRENDING_DOWN = "TRENDING_DOWN"


def adx_di_series(closes: list[float], highs: list[float],
                  lows: list[float], period: int = 14):
    """Wilder ADX / +DI / -DI, per-bar aligned.

    Returns (adx, plus_di, minus_di) lists of the same length as `closes`;
    entries are None until enough bars exist (first DX at index `period`,
    first smoothed ADX at index 2*period - 1).
    """
    n = len(closes)
    adx = [None] * n
    pdi = [None] * n
    mdi = [None] * n
    if n < period + 1 or period < 1:
        return adx, pdi, mdi
    trs, pms, mms = [], [], []
    for i in range(1, n):
        h, l, cp = highs[i], lows[i], closes[i - 1]
        trs.append(max(h - l, abs(h - cp), abs(l - cp)))
        up = highs[i] - highs[i - 1]
        dn = lows[i - 1] - lows[i]
        pms.append(up if (up > dn and up > 0) else 0.0)
        mms.append(dn if (dn > up and dn > 0) else 0.0)
    if len(trs) < period:
        return adx, pdi, mdi
    str_ = sum(trs[:period])          # smoothed True Range (Wilder seed = sum)
    spm = sum(pms[:period])
    smm = sum(mms[:period])
    dxs: list[float] = []
    for i in range(period, n):
        j = i - 1                     # index into tr/pdm/mdm arrays
        if j > period - 1:            # Wilder recursion after the seed window
            str_ = str_ - str_ / period + trs[j]
            spm = spm - spm / period + pms[j]
            smm = smm - smm / period + mms[j]
        dp = 100.0 * spm / str_ if str_ > 0 else 0.0
        dm = 100.0 * smm / str_ if str_ > 0 else 0.0
        pdi[i] = dp
        mdi[i] = dm
        denom = dp + dm
        dxs.append(100.0 * abs(dp - dm) / denom if denom > 0 else 0.0)
        if len(dxs) == period:
            adx[i] = sum(dxs) / period
        elif len(dxs) > period:
            adx[i] = (adx[i - 1] * (period - 1) + dxs[-1]) / period
    return adx, pdi, mdi


def raw_regime(adx_val: float | None, plus_di: float | None,
               minus_di: float | None, adx_floor: float = 20.0) -> str:
    """Classify one (ADX, DI+, DI-) reading."""
    if adx_val is None:
        return SIDEWAYS               # warm-up: unknown tape behaves as range
    if adx_val < adx_floor:
        return SIDEWAYS
    return TRENDING_UP if plus_di >= minus_di else TRENDING_DOWN


class RegimeDetector:
    """Stateful wrapper applying leave-sideways hysteresis over raw readings."""

    def __init__(self, adx_period: int = 14, adx_floor: float = 20.0,
                 exit_confirm: int = 3):
        assert exit_confirm >= 1
        self.adx_period = adx_period
        self.adx_floor = adx_floor
        self.exit_confirm = exit_confirm
        self._state = SIDEWAYS
        self._streak_raw: str | None = None
        self._streak_len = 0
        self.last_adx: float | None = None
        self.last_di_plus: float | None = None
        self.last_di_minus: float | None = None

    # ---- state machine -------------------------------------------------
    def observe_raw(self, raw: str) -> str:
        """Feed one raw reading; returns the (possibly hysteresis-held) state."""
        if raw == SIDEWAYS:
            self._streak_raw, self._streak_len = None, 0
            self._state = SIDEWAYS          # entering sideways is immediate
            return self._state
        # raw is trending
        if self._state == SIDEWAYS:
            if self._streak_raw == raw:
                self._streak_len += 1
            else:
                self._streak_raw, self._streak_len = raw, 1
            if self._streak_len >= self.exit_confirm:
                self._state = raw           # confirmed break-out of the range
                self._streak_raw, self._streak_len = None, 0
        else:
            self._state = raw               # trending -> trending flips freely
            self._streak_raw, self._streak_len = None, 0
        return self._state

    # ---- main entry point ----------------------------------------------
    def update(self, closes: list[float], highs: list[float] | None = None,
               lows: list[float] | None = None) -> str:
        """Recompute the regime from the full OHLC history (call per cycle)."""
        highs = highs if highs is not None else closes
        lows = lows if lows is not None else closes
        adx_s, pdi_s, mdi_s = adx_di_series(
            closes, highs, lows, period=self.adx_period)
        self.last_adx = adx_s[-1] if adx_s else None
        self.last_di_plus = pdi_s[-1] if pdi_s and pdi_s[-1] is not None else None
        self.last_di_minus = mdi_s[-1] if mdi_s and mdi_s[-1] is not None else None
        return self.observe_raw(raw_regime(self.last_adx, self.last_di_plus,
                                           self.last_di_minus,
                                           adx_floor=self.adx_floor))

    @property
    def state(self) -> str:
        return self._state

    def replay(self, closes: list[float], highs: list[float] | None = None,
               lows: list[float] | None = None) -> list[str]:
        """Per-bar state sequence (used by tests / offline analysis)."""
        highs = highs if highs is not None else closes
        lows = lows if lows is not None else closes
        saved = (self._state, self._streak_raw, self._streak_len)
        out = []
        for i in range(1, len(closes) + 1):
            out.append(self.update(closes[:i], highs[:i], lows[:i]))
        self._state, self._streak_raw, self._streak_len = saved
        return out
