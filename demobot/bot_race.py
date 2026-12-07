"""Race harness for make.fun "Race a BTC trading bot" bounties.

Implements the semantics of the kit's agent-fun/bars-replay/v1 protocol in a
plain-Python simulator so the same strategy can be graded locally on any
window (kit dev window, real Binance 1m data, synthetic series):

  * decisions are taken on a bar's close,
  * orders fill at the NEXT bar's open (latency 1 bar),
  * a buy pays open*(1 + slippage), a sell receives open*(1 - slippage),
  * every fill pays a proportional fee (PaperBroker accounting, reused),
  * whatever is still held at the end of the window is force-flattened at
    the last close (the harness does the same with its _flatten_ fills),
  * strict drawdown control: crossing ``drawdown_stop`` of peak equity
    flattens the position and imposes a re-entry cooldown.

Determinism contract: no wall clock, no environment reads, no randomness —
given the same bar sequence the engine emits the same decisions and fills
byte for byte (tests assert this). The default strategy is a conservative
momentum + mean-revert hybrid tuned for 1-minute bars and ~26 bps round-trip
friction, sized to stay well inside the bounty's 25% max-drawdown guardrail.

Standalone race mode (speaks the kit protocol on stdin/stdout, so a thin
``main.py`` wrapper is enough to enter):

    python3 -P -s main.py            # in the make.fun kit sandbox
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field

from demobot.paper import PaperBroker
from demobot.backtest import max_drawdown_pct

PROTOCOL = "agent-fun/bars-replay/v1"


# ---------------------------------------------------------------- config -----
@dataclass
class RaceConfig:
    """All knobs of the race simulation + default strategy. Immutable-ish:
    nothing here mutates during a run, so runs are reproducible."""

    capital: float = 1000.0            # USDC sim capital (kit: 1,000)
    bar_seconds: int = 60              # 1-minute bars (kit: 1m)
    fee_bps: float = 4.0               # kit fee model: 4 bps per fill
    slippage_bps: float = 2.0          # kit slippage model: 2 bps
    min_notional: float = 1.0          # kit: 1 USDC minimum order
    max_open_positions: int = 1        # kit cap: single long position
    max_orders_per_reply: int = 16     # kit cap (never approached here)
    max_weight_bps: float = 10_000.0   # kit cap: up to 100% of equity
    drawdown_stop: float = 0.20        # flatten + cool down (guardrail 25%)
    cooldown_bars: int = 45            # stay flat this long after a stop-out
    warmup: int = 45                   # bars before the first decision
    seed: int = 0                      # parity with hello.seed; unused (pure)

    # --- default hybrid strategy (tuned for 1m bars, ~26 bps friction) ---
    ema_fast: int = 15
    ema_slow: int = 60
    ema_regime: int = 240              # slow regime filter for the trend arm
    z_window: int = 90
    z_entry: float = -2.0              # mean-revert buy trigger (deep stretch)
    rsi_period: int = 14
    rsi_ob: float = 68.0               # momentum arm skips overheated entries
    rsi_mr: float = 30.0               # mean-revert arm wants washed-out RSI
    tp_pct: float = 0.010              # take-profit (>> ~26 bps round trip)
    sl_pct: float = 0.008              # disaster stop (trend exit is primary)
    max_hold_bars: int = 360           # rotate stale positions
    entry_gap_bars: int = 40           # anti-churn: wait between round trips
    deploy_frac: float = 0.95          # of cash per buy; rest absorbs fees


# --------------------------------------------------------------- strategy ----
class HybridMomentumMeanRevrt:
    """Default race strategy: conservative momentum + mean-revert hybrid.

    Long-only, one position, decided strictly on the close history seen so
    far. Momentum arm rides an EMA(8)>EMA(21) uptrend while RSI is not
    overheated; mean-revert arm buys a statistically stretched dip (z <=
    -1.5 vs SMA-40 with RSI <= 35) once the fall stops accelerating. Exits:
    trend break, take-profit, stop, or staleness. Risk sizing leaves a cash
    buffer for the ~26 bps round-trip friction.
    """

    name = "hybrid-momo-mr"

    def __init__(self, cfg: RaceConfig):
        self.cfg = cfg
        self.closes: list[float] = []
        self._ema_f: float | None = None
        self._ema_s: float | None = None
        self._gs: list[float] = []
        self._ls: list[float] = []
        self._ag: float | None = None
        self._al: float | None = None
        self._ema_reg: float | None = None
        self._cool = 0            # bars left before the next entry
        self._prev_held = 0.0

    # -- indicator bookkeeping (mirrors demobot.indicators formulas) --
    def _update_indicators(self, px: float):
        cfg = self.cfg
        kf, ks = 2 / (cfg.ema_fast + 1), 2 / (cfg.ema_slow + 1)
        n = len(self.closes)                          # after append by caller
        if n == cfg.ema_fast:
            self._ema_f = sum(self.closes[:cfg.ema_fast]) / cfg.ema_fast
        elif n > cfg.ema_fast:
            self._ema_f = px * kf + self._ema_f * (1 - kf)
        if n == cfg.ema_slow:
            self._ema_s = sum(self.closes[:cfg.ema_slow]) / cfg.ema_slow
        elif n > cfg.ema_slow:
            self._ema_s = px * ks + self._ema_s * (1 - ks)
        kr = 2 / (cfg.ema_regime + 1)
        if n == cfg.ema_regime:
            self._ema_reg = sum(self.closes[:cfg.ema_regime]) / cfg.ema_regime
        elif n > cfg.ema_regime:
            self._ema_reg = px * kr + self._ema_reg * (1 - kr)
        if len(self.closes) >= 2:
            d = px - self.closes[-2]
            self._gs.append(max(d, 0.0))
            self._ls.append(max(-d, 0.0))
            p = cfg.rsi_period
            g = len(self._gs)
            if g == p:
                self._ag = sum(self._gs) / p
                self._al = sum(self._ls) / p
            elif g > p:
                self._ag = (self._ag * (p - 1) + self._gs[-1]) / p
                self._al = (self._al * (p - 1) + self._ls[-1]) / p

    def rsi_now(self) -> float | None:
        if self._ag is None:
            return None
        if self._al == 0:
            return 100.0
        return 100 - 100 / (1 + self._ag / self._al)

    def _zscore(self) -> float | None:
        w = self.cfg.z_window
        if len(self.closes) < w:
            return None
        win = self.closes[-w:]
        mu = sum(win) / w
        var = sum((x - mu) ** 2 for x in win) / w
        sd = math.sqrt(var)
        if sd == 0:
            return None
        return (self.closes[-1] - mu) / sd

    def _recent_low(self, lookback: int) -> float:
        seg = self.closes[-lookback:]
        return min(seg)

    # -- decision --
    def decide(self, px: float, position_qty: float, bars_held: int,
               entry_price: float | None) -> str | None:
        """Return 'buy' | 'sell' | None, decided on this bar's close.
        Called on EVERY bar so the indicator history is continuous; the
        harness/config warmup gates execution, not observation."""
        self.closes.append(px)
        self._update_indicators(px)
        cfg = self.cfg
        if len(self.closes) < cfg.ema_slow + 1:
            return None
        z = self._zscore()
        rsi = self.rsi_now()
        went_flat = self._prev_held > 0 and position_qty == 0
        self._prev_held = position_qty
        if went_flat:
            self._cool = self.cfg.entry_gap_bars
        elif self._cool > 0:
            self._cool -= 1
        if position_qty > 0:
            # unknown entry (restart/replay edge): treat basis as the prior
            # close, so exits fall back to trend break / staleness
            basis = entry_price if entry_price is not None else \
                (self.closes[-2] if len(self.closes) >= 2 else px)
            ret = px / basis - 1
            trend_broken = (self._ema_f is not None and self._ema_s is not None
                            and self._ema_f < self._ema_s)
            if trend_broken or ret >= cfg.tp_pct or ret <= -cfg.sl_pct \
                    or bars_held >= cfg.max_hold_bars:
                return "sell"
            return None
        # flat: two conservative entry arms, gated by the anti-churn cooldown
        mr_armed = (self._cool <= 0
                    and z is not None and z <= cfg.z_entry
                    and rsi is not None and rsi <= cfg.rsi_mr
                    and px >= self._recent_low(60) * 0.999)   # no freefall
        up = (self._ema_f is not None and self._ema_s is not None
              and self._ema_f > self._ema_s)
        # regime gate fails open on windows shorter than the regime period
        in_regime = (self._ema_reg is None or px > self._ema_reg)
        trough_seen = (self._zscore() or 0.0) > cfg.z_entry * 0.5
        mom_armed = (self._cool <= 0 and up and in_regime
                     and rsi is not None and rsi < cfg.rsi_ob
                     and trough_seen)
        if mom_armed or mr_armed:
            return "buy"
        return None


# ------------------------------------------------------------ simulation -----
@dataclass
class RaceResult:
    net_pnl: float
    final_cash: float
    equity_curve: list[float] = field(repr=False, default_factory=list)
    trades: int = 0                       # bot's own fills incl. final flatten
    bot_trades: int = 0                   # excludes the forced final flatten
    fees: float = 0.0
    fees_2x_extra: float = 0.0            # extra fees a 2x-fee grade charges
    net_pnl_2x_fees: float = 0.0
    max_drawdown: float = 0.0             # fraction of peak equity
    sharpe_per_bar: float = 0.0
    stop_outs: int = 0
    guardrails_met: bool = False


def _slip(price: float, side: str, cfg: RaceConfig) -> float:
    s = cfg.slippage_bps / 10_000.0
    return price * (1 + s) if side == "buy" else price * (1 - s)


def run_race(bars: list[dict], cfg: RaceConfig | None = None,
             symbol: str = "CBBTC",
             strategy_cls=HybridMomentumMeanRevrt,
             estimate_fee_sensitivity: bool = True,
             ) -> tuple[PaperBroker, RaceResult]:
    """Replay ``bars`` [{'ts','o','h','l','c'}, ...] through the harness
    semantics with PaperBroker accounting. Long-only, latency 1 bar.
    ``strategy_cls(cfg)`` must expose ``decide(px, position_qty, bars_held,
    entry_price) -> 'buy'|'sell'|None`` and be a pure function of the close
    history (determinism)."""
    cfg = cfg or RaceConfig()
    broker = PaperBroker(starting_cash=cfg.capital,
                         fee_pct=cfg.fee_bps / 10_000.0)
    strat = strategy_cls(cfg)
    equity_curve: list[float] = []
    peak = cfg.capital
    pending: tuple[str, float] | None = None   # ('buy', notional) | ('sell', qty)
    bars_held = 0
    entry_price: float | None = None
    risk_off_until = -1
    stop_outs = 0

    for i, bar in enumerate(bars):
        # ---- fills for the decision taken on the previous bar's close ----
        if pending is not None and i > 0:
            side, arg = pending
            if side == "buy":
                px = _slip(bar["o"], "buy", cfg)
                qty = math.floor(arg / px * 1e8) / 1e8     # 1e-8 qty lot
                if qty * px >= cfg.min_notional and broker.cash >= qty * px:
                    broker.order(symbol, "buy", qty, px, ts=bar["ts"])
                    entry_price = px
                    bars_held = 0
            else:
                pos = broker.positions.get(symbol)
                qty = min(arg, pos.qty if pos else 0.0)
                if qty > 0:
                    px = _slip(bar["o"], "sell", cfg)
                    broker.order(symbol, "sell", qty, px, ts=bar["ts"])
                    if broker.positions.get(symbol) is None \
                            or broker.positions[symbol].qty == 0:
                        entry_price, bars_held = None, 0
            pending = None
        # ---- mark equity at this bar's close ----
        eq = broker.equity({symbol: bar["c"]})
        equity_curve.append(eq)
        peak = max(peak, eq)
        pos = broker.positions.get(symbol)
        held = pos.qty if pos else 0.0
        if held > 0:
            bars_held += 1
        # ---- decision on this bar's close: every bar feeds the strategy so
        # its indicator history stays continuous; warmup gates execution only
        sig = strat.decide(bar["c"], held, bars_held, entry_price)
        usable = sig if cfg.warmup <= i < len(bars) - 1 else None
        # ---- drawdown control: hard flatten + cooldown ----
        if peak > 0 and eq <= peak * (1 - cfg.drawdown_stop) and held > 0:
            pending = ("sell", held)
            risk_off_until = i + cfg.cooldown_bars
            stop_outs += 1
        elif usable == "buy" and held == 0 and pending is None \
                and i >= risk_off_until:
            cash_room = broker.cash * cfg.deploy_frac
            est_cost = cash_room * (1 + (cfg.slippage_bps + cfg.fee_bps)
                                    / 10_000.0)
            if est_cost <= broker.cash and cash_room >= cfg.min_notional:
                pending = ("buy", cash_room)
        elif usable == "sell" and held > 0 and pending is None:
            pending = ("sell", held)

    # ---- harness-style final flatten at the LAST CLOSE (counted apart from
    # the bot's own fills, same as the kit's _flatten_ closes) ----
    bot_trades = len(broker.fills)
    pos = broker.positions.get(symbol)
    if pos and pos.qty > 0:
        px = _slip(bars[-1]["c"], "sell", cfg)
        broker.order(symbol, "sell", pos.qty, px, ts=bars[-1]["ts"])

    fees = sum(f.fee for f in broker.fills)
    eq = equity_curve + [broker.cash]           # post-flatten point included
    final = broker.cash
    rets = [b / a - 1 for a, b in zip(eq, eq[1:]) if a > 0]
    sharpe = 0.0
    if len(rets) > 1:
        mu = sum(rets) / len(rets)
        var = sum((r - mu) ** 2 for r in rets) / (len(rets) - 1)
        sd = math.sqrt(var)
        sharpe = mu / sd if sd > 0 else 0.0
    # exact 2x-fee sensitivity: rerun the whole race with doubled fees
    fees_2x_extra = 0.0
    if estimate_fee_sensitivity:
        cfg2 = RaceConfig(**vars(cfg))
        cfg2.fee_bps *= 2
        _, nested = run_race(bars, cfg2, symbol, strategy_cls=strategy_cls,
                             estimate_fee_sensitivity=False)
        fees_2x_extra = nested.fees

    mdd = max_drawdown_pct(eq) / 100.0
    result = RaceResult(
        net_pnl=final - cfg.capital,
        final_cash=final,
        equity_curve=equity_curve,
        trades=len(broker.fills),
        bot_trades=bot_trades,
        fees=fees,
        fees_2x_extra=fees_2x_extra,
        net_pnl_2x_fees=(final - cfg.capital) - fees_2x_extra,
        max_drawdown=mdd,
        sharpe_per_bar=sharpe,
        stop_outs=stop_outs,
        guardrails_met=(bot_trades >= 1 and mdd <= 0.25),
    )
    return broker, result


def format_race_report(res: RaceResult, symbol: str, cfg: RaceConfig,
                       window: str = "") -> str:
    return (
        f"\n=== Race replay: {symbol}  {window}"
        f"  ({len(res.equity_curve)} bars) ===\n"
        f"starting capital      : {cfg.capital:,.2f} USDC\n"
        f"net PnL               : {res.net_pnl:+,.4f} USDC\n"
        f"final cash            : {res.final_cash:,.4f} USDC\n"
        f"return                : {res.net_pnl / cfg.capital * 100:+.3f}%\n"
        f"max drawdown          : {res.max_drawdown * 100:.3f}%"
        f"  (guardrail 25% -> {'OK' if res.max_drawdown <= 0.25 else 'MISS'})\n"
        f"trades (own fills)    : {res.bot_trades}"
        f"  (+{res.trades - res.bot_trades} harness flatten)"
        f"  (>=1 -> {'OK' if res.bot_trades >= 1 else 'MISS'})\n"
        f"fees paid             : {res.fees:,.4f} USDC\n"
        f"net PnL at 2x fees    : {res.net_pnl_2x_fees:+,.4f} USDC\n"
        f"Sharpe (per bar)      : {res.sharpe_per_bar:+.3f}\n"
        f"drawdown stop-outs    : {res.stop_outs}\n"
        f"guardrails            : "
        f"{'MET' if res.guardrails_met else 'NOT MET'}"
    )


# ----------------------------------------------------- kit protocol (v1) -----
def _scaled_int(value, scale: int) -> float:
    return int(str(value)) / (10 ** scale)


class RaceSession:
    """Bars-replay/v1 session: hello -> (batch -> reply)* -> done."""

    def __init__(self, cfg: RaceConfig | None = None):
        self.cfg = cfg or RaceConfig()
        self.spec: dict | None = None
        self.engine: HybridMomentumMeanRevrt | None = None
        self.symbol: str = "CBBTC"
        self.price_scale = 6
        self.qty_scale = 8
        self.quote_scale = 6
        self.bar_no = -1
        self.pending: tuple[str, float] | None = None
        self.last_close: float | None = None

    def on_message(self, msg: dict) -> dict | None:
        """Feed one parsed harness line; return the reply to send (or None
        for hello/done). Malformed types raise ValueError (protocol fail)."""
        kind = msg.get("type")
        if kind == "hello":
            return self._on_hello(msg)
        if kind == "batch":
            return self._on_batch(msg)
        if kind == "done":
            return None
        raise ValueError(f"unknown harness message type {kind!r}")

    def _on_hello(self, msg: dict) -> None:
        if msg.get("protocol") != PROTOCOL:
            raise ValueError("protocol mismatch in hello")
        self.spec = msg
        sym = msg["symbols"][0]
        self.symbol = sym["symbol"]
        self.price_scale = sym["price_scale"]
        self.qty_scale = sym["qty_scale"]
        self.quote_scale = msg["capital"]["quote_scale"]
        self.cfg.capital = _scaled_int(msg["capital"]["quote_units"],
                                       self.quote_scale)
        self.cfg.warmup = max(self.cfg.warmup,
                              msg.get("warmup_bars", 0))
        self.engine = HybridMomentumMeanRevrt(self.cfg)
        self.bar_no = -1
        self.batch_no = -1
        self.held_units = 0
        self.bars_held = 0
        self.entry_price: float | None = None
        self.last_close: float | None = None
        return None

    def _on_batch(self, batch: dict) -> dict:
        assert self.engine is not None, "batch before hello"
        # 1) reconcile the true account AFTER this batch's fills applied
        positions = batch.get("account", {}).get("positions", [])
        mine = [p for p in positions if p["symbol"] == self.symbol]
        self.held_units = int(str(mine[0]["qty"])) if mine else 0
        if self.held_units == 0:
            self.entry_price = None
        elif self.entry_price is None:
            # first batch carrying the position: approximate entry at the
            # fill prices the harness reported (weighted average)
            notional, qty = 0.0, 0
            for f in batch.get("fills", []):
                if f["status"] == "filled" and f["symbol"] == self.symbol \
                        and f["client_id"].startswith("race-"):
                    q = int(str(f["qty"]))
                    notional += int(str(f["notional_quote_units"]))
                    qty += q
            if qty:
                self.entry_price = (notional / 10 ** self.quote_scale) / \
                    (qty / 10 ** self.qty_scale)
        # 2) fold this batch's bars into the strategy's close series
        for bar in batch["bars"]:
            if bar["symbol"] != self.symbol:
                continue
            self.bar_no += 1
            self.last_close = _scaled_int(bar["c"], self.price_scale)
        # 3) observe every bar's close (indicator history stays continuous);
        # act on the decision only once warmup has passed -> orders fill on
        # the NEXT bar (harness latency 1)
        orders: list[dict] = []
        if self.last_close is not None:
            held = self.held_units / 10 ** self.qty_scale
            sig = self.engine.decide(self.last_close, held,
                                     self.bars_held, self.entry_price)
            if held > 0:
                self.bars_held += 1
            if self.bar_no >= self.cfg.warmup:
                cid_n = self.bar_no
                if sig == "buy" and held == 0:
                    room = self.cfg.capital * self.cfg.deploy_frac
                    units = int(round(room * 10 ** self.quote_scale))
                    if units >= 1_000_000:              # kit min notional
                        orders.append({
                            "side": "buy",
                            "client_id": f"race-buy-{cid_n}",
                            "symbol": self.symbol,
                            "notional_quote_units": str(units),
                            "max_slippage_bps": 500})
                elif sig == "sell" and held > 0:
                    units = int(self.held_units)
                    if units > 0:
                        orders.append({
                            "side": "sell",
                            "client_id": f"race-sell-{cid_n}",
                            "symbol": self.symbol,
                            "qty": str(units),
                            "max_slippage_bps": 500})
        self.batch_no = batch["seq"]
        return {"type": "reply", "seq": batch["seq"], "orders": orders}


def serve(stdin=sys.stdin, stdout=sys.stdout) -> int:
    """Main entry for the kit sandbox: speak bars-replay/v1 on stdio."""
    session = RaceSession()
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        reply = session.on_message(msg)
        if reply is not None:
            stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            stdout.flush()
        if msg.get("type") == "done":
            break
    return 0
