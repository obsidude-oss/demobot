"""MrFarmBot — regime-filtered Bollinger mean-reversion paper bot (P1).

Research mandate (vault/research/RESEARCH_LOG.md R2, vault/ARCHITECTURE.md
P1 + princ. 1/2/3):

  * Entries: LONG only, ONLY while RegimeDetector says SIDEWAYS, only on a
    stretched tape:  z = (close - mid) / sd <= -2.0  vs BB(bb_period, bb_k).
  * Exits: TP at midband cross (close >= mid), stop-loss at
    entry_fill - 1.5 * bandwidth-at-entry  ("stop = 1.5x bande").
  * Fee gate (princ. 2): estimated round-trip friction — 2 commissions +
    2 slippage legs (fees 4bps + slippage 2bps by default) — must stay
    below 40% of the distance to the midband (our TP distance), else the
    trade is economically dead and is skipped.
  * Kill-switch (princ. 3, "le régime change -> MR s'arrête"): the moment
    the regime leaves SIDEWAYS while a position is held, the bot flattens
    immediately with a [MRFLIP-CLOSE] order.
  * Capital-per-bot capped (princ. 1): own PaperBroker seeded with
    `capital` (default $100); one position max per symbol.
"""
import math
import time

from demobot.paper import PaperBroker
from demobot.regime import SIDEWAYS, RegimeDetector

POSITION_FRACTION = 0.95        # of free cash per entry (keeps fees funded)


def fee_gate_ok(price: float, dist_to_tp: float, fee_bps: float = 4,
                slippage_bps: float = 2, max_frac: float = 0.40) -> bool:
    """Round-trip friction (2 fees + 2 slip legs) vs 40% of TP distance.

    Rejects when cost STRICTLY exceeds the allowance; the exact-equality
    boundary passes (fee discipline: demonstrated margin, not razor edge).
    """
    rt_cost = (2 * fee_bps + 2 * slippage_bps) / 10_000.0 * price
    return rt_cost <= max_frac * dist_to_tp


class MrFarmBot:
    """One mean-reversion worker: $100 envelope, BB dip-buy behind ADX gate."""

    strategy = "MR-FARM"
    family = "MR"

    def __init__(self, symbol: str, capital: float = 100.0,
                 bb_period: int = 20, bb_k: float = 2.0, tf: str = "1h",
                 fee_bps: float = 4, slippage_bps: float = 2,
                 z_entry: float = -2.0, stop_bw_mult: float = 1.5):
        self.id = f"MR-{symbol}"
        self.symbol = symbol
        self.capital = capital
        self.bb_period = bb_period
        self.bb_k = bb_k
        self.tf = tf
        self.fee_bps = fee_bps
        self.slippage_bps = slippage_bps
        self.z_entry = z_entry
        self.stop_bw_mult = stop_bw_mult
        self.fee_pct = fee_bps / 10_000.0
        self.slip_pct = slippage_bps / 10_000.0
        self.broker = PaperBroker(starting_cash=capital, fee_pct=self.fee_pct)
        self.detector = RegimeDetector()
        self.enabled = True
        self.last_z: float | None = None
        self.last_bands: dict | None = None
        self.stop_price: float | None = None
        self.entry_bw: float | None = None

    # ---- analytics ------------------------------------------------------
    def _bands(self, closes: list[float]):
        win = closes[-self.bb_period:]
        if len(win) < self.bb_period:
            return None
        mid = sum(win) / self.bb_period
        var = sum((c - mid) ** 2 for c in win) / self.bb_period   # population
        sd = math.sqrt(var)
        upper, lower = mid + self.bb_k * sd, mid - self.bb_k * sd
        return {"mid": mid, "sd": sd, "upper": upper, "lower": lower,
                "bw": upper - lower}

    def _fill_buy(self, px: float) -> float:
        return px * (1 + self.slip_pct)

    def _fill_sell(self, px: float) -> float:
        return px * (1 - self.slip_pct)

    def equity(self, mark_prices: dict[str, float]) -> float:
        return self.broker.equity(mark_prices)

    # ---- lifecycle -------------------------------------------------------
    def cycle(self, closes: list[float], highs: list[float] | None = None,
              lows: list[float] | None = None) -> list[dict]:
        """One hourly tick: returns the orders EXECUTED this cycle."""
        highs = highs if highs is not None else closes
        lows = lows if lows is not None else closes
        regime = self.detector.update(closes, highs, lows)
        bands = self._bands(closes)
        self.last_bands = bands
        px = closes[-1]
        orders: list[dict] = []
        if bands is None or px <= 0:
            return orders
        mid, bw = bands["mid"], bands["bw"]
        sd = bands["sd"]
        self.last_z = (px - mid) / sd if sd > 0 else None

        pos = self.broker.positions.get(self.symbol)
        if pos is not None and pos.qty > 0:
            # --- kill-switch first: regime gone while holding ---------
            if regime != SIDEWAYS:
                orders.append(self._flatten(px, "MRFLIP-CLOSE"))
                return orders
            # --- TP: midband cross ------------------------------------
            if px >= mid:
                orders.append(self._flatten(px, "TP-MIDBAND"))
                return orders
            # --- stop: 1.5x entry-time bandwidth ----------------------
            if self.stop_price is not None and px <= self.stop_price:
                orders.append(self._flatten(px, "MR-STOP"))
                return orders
            return orders                                  # hold

        # --- flat: consider entry -------------------------------------
        if not self.enabled or regime != SIDEWAYS:
            return orders
        if self.last_z is None or self.last_z > self.z_entry:
            return orders
        dist = mid - px                                    # TP distance
        if not fee_gate_ok(px, dist, self.fee_bps, self.slippage_bps):
            return orders                                  # [FEE-GATE] skip
        fill_px = self._fill_buy(px)
        qty = round(self.broker.cash * POSITION_FRACTION / fill_px, 8)
        if qty <= 0:
            return orders
        self.broker.order(self.symbol, "buy", qty, fill_px)
        self.entry_bw = bw
        self.stop_price = fill_px - self.stop_bw_mult * bw
        orders.append({"tag": "MR-ENTRY", "symbol": self.symbol,
                       "side": "buy", "qty": qty, "price": fill_px,
                       "z": self.last_z, "mid": mid, "bw": bw,
                       "regime": regime, "ts": time.time()})
        return orders

    def _flatten(self, px: float, tag: str) -> dict:
        pos = self.broker.positions[self.symbol]
        fill_px = self._fill_sell(px)
        self.broker.order(self.symbol, "sell", pos.qty, fill_px)
        o = {"tag": tag, "symbol": self.symbol, "side": "sell",
             "qty": pos.qty, "price": fill_px, "entry_price": pos.entry_price,
             "realized_pnl": self.broker.realized_pnl, "ts": time.time()}
        self.stop_price = None
        self.entry_bw = None
        return o
