"""GridBot — range-gridding paper bot with breakout kill-switch (P3).

Research mandate (vault/research/RESEARCH_LOG.md R4, vault/ARCHITECTURE.md
P3 + princ. 3): grid farming earns small repeated profits ONLY inside a
range; the danger is the trend breakout.  Doctrine adopted:

  * Arm gate: RegimeDetector (ADX14 + leave-sideways hysteresis) must say
    SIDEWAYS for 3 CONSECUTIVE sweeps before a corridor is armed.
  * Corridor: centre = mean of the last `history` (300x1h) closes; width =
    max-min of the same window; corridor = centre +/- width/2; kill bounds
    sit a further width/2 BEYOND each corridor edge (centre +/- width).
  * Grid lattice: layered buy rests at centre - i*step (i = 1..K),
    K = grid_levels//2; every level must lie STRICTLY INSIDE the corridor
    (outside levels are dropped — intents inside the corridor only).
    Per-level notional = capital / grid_levels.
  * Fill model (simulated, layered): a buy level fills when the price
    CROSSES DOWN through it (prev_px > level >= px); each filled lot then
    exits at the NEXT grid step up (level + step) when the price crosses
    back up through it.  Every completed round trip therefore nets the
    designed margin  step_bps - 2*(fee_bps + slippage_bps)  (= 108 bps at
    defaults) minus float cross-term dust — see net_roundtrip_bps().
  * BREAKOUT kill (princ. 3, "break-out pour grid"): a close strictly
    BEYOND the kill bound while any level is unfilled or lots are held
    flattens everything with a [GRIDBREAK-CLOSE] order and disarms.
    Exactly ON the bound survives (strict beyond, like the fleet -3%).
  * Re-arm cooldown: after a breakout kill the symbol is disarmed for
    `rearm_hours` (6h) — re-arming additionally needs 3 fresh SIDEWAYS
    sweeps after the cooldown elapses.
  * Capital-per-bot capped (princ. 1): own PaperBroker envelope seeded
    with `capital` (default $100).

Persistence is ADDITIVE: state/grid_<SYMBOL>.json (atomic write + .bak
generation via demobot.resilience) — never touches copycat_* files.
"""
import time

from demobot.paper import PaperBroker
from demobot.regime import SIDEWAYS, RegimeDetector
from demobot.resilience import load_state_file, save_state_file

IDLE = "IDLE"
RANGING = "RANGING"
EXITED = "EXITED"

BREAK_TAG = "[GRIDBREAK-CLOSE]"
FILL_TAG = "GRID-FILL"
TP_TAG = "GRID-TP"


def net_roundtrip_bps(step_bps: float, fee_bps: float,
                      slippage_bps: float) -> float:
    """Designed per-roundtrip margin in bps of traded notional."""
    return step_bps - 2.0 * (fee_bps + slippage_bps)


class GridBot:
    """One range-keeper worker: $100 envelope, layered grid + breakout kill."""

    strategy = "GRID-KEEPER"
    family = "GRID"

    def __init__(self, symbol: str, capital: float = 100.0,
                 grid_levels: int = 6, grid_step_bps: float = 120.0,
                 fee_bps: float = 4.0, slippage_bps: float = 2.0,
                 history: int = 300, arm_sweeps: int = 3,
                 rearm_hours: float = 6.0, state_dir: str = "state"):
        assert capital > 0, "capital must be positive"
        assert grid_levels >= 2, "need at least a buy and a sell level"
        self.id = f"GRID-{symbol}"
        self.symbol = symbol
        self.capital = float(capital)
        self.grid_levels = grid_levels
        self.grid_step_bps = float(grid_step_bps)
        self.fee_bps = float(fee_bps)
        self.slippage_bps = float(slippage_bps)
        self.history = history
        self.arm_sweeps = arm_sweeps
        self.rearm_hours = rearm_hours
        self.state_dir = state_dir
        self.step_pct = self.grid_step_bps / 10_000.0
        self.fee_pct = self.fee_bps / 10_000.0
        self.slip_pct = self.slippage_bps / 10_000.0
        self.broker = PaperBroker(starting_cash=self.capital,
                                  fee_pct=self.fee_pct)
        self.detector = RegimeDetector()
        self.enabled = True
        # corridor / lattice
        self.center: float | None = None
        self.width: float | None = None
        self.corridor_low: float | None = None
        self.corridor_high: float | None = None
        self.step_price: float | None = None
        self.buy_levels: list[float] = []
        self.sell_levels: list[float] = []     # planned exits per buy level
        self.filled: set[float] = set()
        self.lots: list[dict] = []             # {level, qty, fill, tp}
        self.karma = {                         # lifetime scoreboard
            "roundtrips": 0,
            "breakouts": 0,
            "realized_net_total": 0.0,
        }
        # state machine
        self.state = IDLE
        self.sideways_streak = 0
        self.re_arm_ts = 0.0                   # earliest re-arm instant
        self.last_event: str | None = None
        self._prev_px: float | None = None     # crossing-reference price

    # ------------------------------------------------------------------
    # corridor geometry (pure, exactly testable)
    # ------------------------------------------------------------------
    def plan_corridor(self, closes: list[float]) -> dict | None:
        """Corridor + lattice from the last `history` closes; None = refuse.

        Refusal cases: insufficient history, zero range (degenerate tape),
        or fewer than one buy level and one sell level surviving the
        strictly-inside-corridor filter (corridor narrower than one step).
        """
        win = closes[-self.history:]
        if len(win) < 2:
            return None
        center = sum(win) / len(win)
        width = max(win) - min(win)
        if width <= 0 or center <= 0:
            return None
        step = center * self.step_pct
        k = self.grid_levels // 2
        lo, hi = center - width / 2.0, center + width / 2.0
        buys = []
        for i in range(1, k + 1):
            lv = center - i * step
            if lo < lv < hi:                   # INSIDE the corridor only
                buys.append(round(lv, 12))
        if not buys:
            return None                        # corridor narrower than a step
        sells = [round(center + i * step, 12)  # mirrored lattice, same filter
                 for i in range(1, k + 1) if lo < center + i * step < hi]
        return {
            "center": center, "width": width, "corridor_low": lo,
            "corridor_high": hi, "step_price": step,
            "buy_levels": buys, "sell_levels": sells,
            "kill_down": center - width, "kill_up": center + width,
        }

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def arm(self, closes: list[float], ts: float | None = None) -> bool:
        """Operator/manual arm (bypasses the regime gate, honours nothing)."""
        plan = self.plan_corridor(closes)
        if plan is None:
            return False
        self.center = plan["center"]
        self.width = plan["width"]
        self.corridor_low = plan["corridor_low"]
        self.corridor_high = plan["corridor_high"]
        self.step_price = plan["step_price"]
        self.buy_levels = plan["buy_levels"]
        self.sell_levels = plan["sell_levels"]
        self.filled = set()
        self.lots = []
        self.state = RANGING
        self.last_event = "ARMED"
        self._prev_px = closes[-1] if closes else None
        self.save()
        return True

    def consider_arm(self, closes: list[float],
                     ts: float | None = None) -> bool:
        """Regime-gated arm: 3 consecutive SIDEWAYS sweeps + cooldown passed."""
        if self.state == RANGING:
            return False
        now = ts if ts is not None else time.time()
        if now < self.re_arm_ts:
            return False
        if self.sideways_streak < self.arm_sweeps:
            return False
        return self.arm(closes, ts=now)

    def observe(self, closes: list[float], highs: list[float] | None = None,
                lows: list[float] | None = None,
                ts: float | None = None) -> list[dict]:
        """One sweep: update the regime, maybe (re)arm, else run a cycle."""
        highs = highs if highs is not None else closes
        lows = lows if lows is not None else closes
        regime = self.detector.update(closes, highs, lows)
        if regime == SIDEWAYS:
            self.sideways_streak += 1
        else:
            self.sideways_streak = 0
        if self.state != RANGING:
            self.consider_arm(closes, ts=ts)
            if self.state != RANGING:
                return []
        return self.cycle(closes[-1], ts=ts)

    # ------------------------------------------------------------------
    # trading cycle
    # ------------------------------------------------------------------
    def cycle(self, px: float, ts: float | None = None) -> list[dict]:
        """One price tick: layered cross-fills + lot exits + breakout kill."""
        orders: list[dict] = []
        if self.state != RANGING or px <= 0:
            return orders
        now = ts if ts is not None else time.time()
        prev = self._prev_px if self._prev_px is not None else px

        # ---- BREAKOUT kill first: a breach must not also fill the grid ---
        kill_dn = self.center - self.width
        kill_up = self.center + self.width
        risk = (len(self.filled) < len(self.buy_levels)) or bool(self.lots)
        if (px > kill_up or px < kill_dn) and risk:
            orders.extend(self.flatten(px, now, tag=BREAK_TAG))
            self.state = EXITED
            self.karma["breakouts"] += 1
            self.last_event = BREAK_TAG
            self.re_arm_ts = now + self.rearm_hours * 3600.0
            self._prev_px = px
            self.save()
            return orders

        # ---- layered BUY fills on downward crossings ---------------------
        for lv in self.buy_levels:
            if lv in self.filled:
                continue
            if prev > lv >= px:                # crossed DOWN through level
                o = self._fill_buy(lv, now)
                if o:
                    orders.append(o)

        # ---- lot exits on upward crossings through the take-profit -------
        for lot in list(self.lots):
            tp = lot["tp"]
            if prev < tp <= px:
                orders.append(self._fill_sell(lot, now))

        self._prev_px = px
        if orders:
            self.save()
        return orders

    def _level_notional(self) -> float:
        return self.capital / self.grid_levels

    def _fill_buy(self, lv: float, now: float) -> dict | None:
        fill = lv * (1 + self.slip_pct)
        qty = round(self._level_notional() / fill, 8)
        if qty <= 0 or fill * qty * (1 + self.fee_pct) > self.broker.cash:
            return None                        # envelope exhausted: skip
        self.broker.order(self.symbol, "buy", qty, fill, ts=now)
        self.filled.add(lv)
        lot = {"level": lv, "qty": qty, "fill": fill, "tp": lv + self.step_price,
               "opened_ts": now}
        self.lots.append(lot)
        return {"tag": FILL_TAG, "symbol": self.symbol, "side": "buy",
                "level": lv, "qty": qty, "price": fill,
                "tp": lot["tp"], "ts": now}

    def _fill_sell(self, lot: dict, now: float) -> dict:
        fill = lot["tp"] * (1 - self.slip_pct)
        self.broker.order(self.symbol, "sell", lot["qty"], fill, ts=now)
        self.lots.remove(lot)
        self.filled.discard(lot["level"])      # grid level recycled for reuse
        self._sweep_dust()                     # float residue -> flat book
        fee_bill = (lot["fill"] + fill) * lot["qty"] * self.fee_pct
        pnl = (fill - lot["fill"]) * lot["qty"] - fee_bill
        self.karma["roundtrips"] += 1
        self.karma["realized_net_total"] += pnl
        return {"tag": TP_TAG, "symbol": self.symbol, "side": "sell",
                "level": lot["level"], "qty": lot["qty"], "price": fill,
                "entry_fill": lot["fill"],
                "roundtrip_net": pnl, "ts": now}

    def _sweep_dust(self) -> None:
        """Clear sub-1e-9 float residue so 'flat' means flat on the book."""
        pos = self.broker.positions.get(self.symbol)
        if pos is not None and abs(pos.qty) < 1e-9:
            del self.broker.positions[self.symbol]

    def flatten(self, px: float, now: float | None = None,
                tag: str = BREAK_TAG) -> list[dict]:
        """Market-flatten every open lot at `px` (slippage applied)."""
        now = now if now is not None else time.time()
        orders = []
        for lot in list(self.lots):
            fill = px * (1 - self.slip_pct)
            self.broker.order(self.symbol, "sell", lot["qty"], fill, ts=now)
            self.lots.remove(lot)
            self.filled.discard(lot["level"])
            fee_bill = (lot["fill"] + fill) * lot["qty"] * self.fee_pct
            pnl = (fill - lot["fill"]) * lot["qty"] - fee_bill
            self.karma["roundtrips"] += 1
            self.karma["realized_net_total"] += pnl
            orders.append({"tag": tag, "symbol": self.symbol, "side": "sell",
                           "level": lot["level"], "qty": lot["qty"],
                           "price": fill, "entry_fill": lot["fill"],
                           "roundtrip_net": pnl, "ts": now})
        self._sweep_dust()
        return orders

    # ------------------------------------------------------------------
    # fleet interface + persistence
    # ------------------------------------------------------------------
    def equity(self, mark_prices: dict[str, float]) -> float:
        return self.broker.equity(mark_prices)

    def equity_snapshot(self) -> dict:
        eq = self.broker.equity({})
        return {"member": f"grid/{self.symbol}", "family": self.family,
                "equity": eq, "realized_net": self.karma["realized_net_total"],
                "state": self.state,
                "positions": {self.symbol: sum(l["qty"] for l in self.lots)},
                "open_lots": len(self.lots)}

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "symbol": self.symbol,
            "kind": "grid_state",
            "state": self.state,
            "capital": self.capital,
            "corridor": {"center": self.center, "width": self.width,
                         "low": self.corridor_low, "high": self.corridor_high,
                         "step_price": self.step_price},
            "buy_levels": self.buy_levels,
            "sell_levels": self.sell_levels,
            "filled": sorted(self.filled),
            "lots": self.lots,
            "karma": self.karma,
            "sideways_streak": self.sideways_streak,
            "re_arm_ts": self.re_arm_ts,
            "last_event": self.last_event,
            "prev_px": self._prev_px,
            "broker": self.broker.to_dict(),
        }

    def save(self) -> str:
        path = f"{self.state_dir}/grid_{self.symbol}.json"
        save_state_file(self.to_dict(), path)
        return path

    @classmethod
    def load(cls, symbol: str, state_dir: str = "state",
             **ctor_kw) -> "GridBot":
        raw = load_state_file(f"{state_dir}/grid_{symbol}.json")
        if not raw or raw.get("kind") != "grid_state":
            return cls(symbol, state_dir=state_dir, **ctor_kw)
        bot = cls(symbol, capital=raw.get("capital", 100.0),
                  state_dir=state_dir, **ctor_kw)
        cor = raw.get("corridor", {})
        bot.center = cor.get("center")
        bot.width = cor.get("width")
        bot.corridor_low = cor.get("low")
        bot.corridor_high = cor.get("high")
        bot.step_price = cor.get("step_price")
        bot.buy_levels = raw.get("buy_levels", [])
        bot.sell_levels = raw.get("sell_levels", [])
        bot.filled = set(raw.get("filled", []))
        bot.lots = raw.get("lots", [])
        bot.karma = raw.get("karma", bot.karma)
        bot.sideways_streak = raw.get("sideways_streak", 0)
        bot.re_arm_ts = raw.get("re_arm_ts", 0.0)
        bot.last_event = raw.get("last_event")
        bot._prev_px = raw.get("prev_px")
        bs = raw.get("broker", {})
        bot.broker.cash = bs.get("cash", bot.broker.cash)
        bot.broker.realized_pnl = bs.get("realized_pnl", 0.0)
        bot.state = raw.get("state", IDLE)
        from demobot.paper import Fill, Position
        bot.broker.positions = {
            s: Position(**pd) for s, pd in bs.get("positions", {}).items()}
        bot.broker.fills = [Fill(**fd) for fd in bs.get("fills", [])]
        if bot.state == RANGING and bot._prev_px is None:
            bot._prev_px = bot.center          # sane crossing reference
        return bot
