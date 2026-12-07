"""Backtester — bar-by-bar strategy replay over historical klines.

Data: Binance public REST via market_data._get (paginated, up to N years).
Strategy: any callable(state dict) -> {"side": "buy"|"sell"|None, "qty": float|None}.
Execution: PaperBroker fed bar closes as fill prices (long-only engine: sells
are clamped to the held quantity).

Run:
    python -m demobot.backtest --symbol BTCUSDT --interval 1d --days 365
"""
import argparse
import math
import time
from datetime import datetime, timezone

from demobot.market_data import BINANCE, _get
from demobot.paper import PaperBroker

INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
    "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
    "3d": 259_200_000, "1w": 604_800_000,
}
DAY_MS = 86_400_000


# ----------------------------------------------------------------- data ------
def fetch_klines_range(symbol: str, interval: str, start_ms: int,
                       end_ms: int) -> list[list]:
    """All raw klines with open_time in [start_ms, end_ms].

    Paginates forward 1000 candles per request (Binance's per-request cap).
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"unsupported interval {interval!r}; "
                         f"choose from {sorted(INTERVAL_MS)}")
    out: list[list] = []
    cursor = start_ms
    span = max(end_ms - start_ms, DAY_MS)
    max_pages = math.ceil(span / (1000 * INTERVAL_MS[interval])) + 10
    for _ in range(max_pages):
        batch = _get(f"{BINANCE}/api/v3/klines",
                     {"symbol": symbol, "interval": interval,
                      "startTime": cursor, "endTime": end_ms, "limit": 1000})
        if not batch:
            break
        out.extend(batch)
        if len(batch) < 1000:
            break
        cursor = batch[-1][6] + 1          # close_time of last candle + 1ms
        if cursor > end_ms:
            break
    return out


def load_history(symbol: str, interval: str, days: int,
                 warmup_bars: int = 250) -> tuple[list[dict], list[dict]]:
    """Fetch `days` of OHLC plus warmup bars for indicator convergence.

    Returns (all_candles, analysis_candles): analysis drops the warmup bars.
    Candle dict: {ts, open, high, low, close, volume} (floats, ts = open_time ms).
    """
    now_ms = int(time.time() * 1000)
    ims = INTERVAL_MS[interval]
    start = now_ms - days * DAY_MS - warmup_bars * ims
    raw = fetch_klines_range(symbol, interval, start, now_ms)
    if not raw:
        raise RuntimeError(f"no klines returned for {symbol} {interval}")
    candles = [{"ts": k[0], "open": float(k[1]), "high": float(k[2]),
                "low": float(k[3]), "close": float(k[4]),
                "volume": float(k[5])} for k in raw]
    cutoff = now_ms - days * DAY_MS
    analysis = [c for c in candles if c["ts"] >= cutoff]
    if not analysis:
        analysis = candles[-1:]
    return candles, analysis


# -------------------------------------------------------------- analytics ----
def max_drawdown_pct(equity: list[float]) -> float:
    """Peak-to-trough percentage decline on an equity curve (0 if never drops)."""
    if not equity:
        return 0.0
    peak = equity[0]
    worst = 0.0
    for v in equity:
        if v > peak:
            peak = v
        elif peak > 0:
            worst = max(worst, (peak - v) / peak)
    return worst * 100.0


class ClosedTradeLog:
    """Accumulates round-trip P&L for long-only positional trading."""

    def __init__(self):
        self.avg_entry = 0.0
        self.open_qty = 0.0
        self.entry_i = 0
        self.pnl_acc = 0.0
        self.closed: list[dict] = []

    def on_buy(self, qty: float, price: float, i: int):
        if self.open_qty <= 0:
            self.avg_entry, self.open_qty, self.entry_i, self.pnl_acc = \
                price, qty, i, 0.0
        else:
            total = self.open_qty + qty
            self.avg_entry = ((self.avg_entry * self.open_qty + price * qty)
                              / total)
            self.open_qty = total

    def on_sell(self, qty: float, price: float, i: int):
        qty = min(qty, self.open_qty)
        if qty <= 0:
            return
        self.pnl_acc += (price - self.avg_entry) * qty
        self.open_qty -= qty
        if self.open_qty <= 1e-12:
            self.closed.append({"entry": self.avg_entry, "exit": price,
                                "qty": qty, "pnl": self.pnl_acc,
                                "bars": i - self.entry_i})
            self.open_qty, self.pnl_acc = 0.0, 0.0


def summarize(candles: list[dict], broker: PaperBroker,
              trade_log: ClosedTradeLog, equity_curve: list[float],
              symbol: str, capital: float, warmup: int) -> dict:
    first = candles[warmup]["close"]
    last = candles[-1]["close"]
    final_eq = equity_curve[-1] if equity_curve else capital
    fees = sum(f.fee for f in broker.fills)
    closed = trade_log.closed
    wins = sum(1 for t in closed if t["pnl"] > 0)
    return {
        "symbol": symbol,
        "bars": max(len(candles) - warmup, 0),
        "start_utc": datetime.fromtimestamp(candles[warmup]["ts"] / 1000,
                                            timezone.utc).strftime("%Y-%m-%d"),
        "end_utc": datetime.fromtimestamp(candles[-1]["ts"] / 1000,
                                          timezone.utc).strftime("%Y-%m-%d"),
        "starting_capital": capital,
        "final_equity": final_eq,
        "total_return_pct": (final_eq / capital - 1) * 100.0,
        "buy_hold_return_pct": (last / first - 1) * 100.0,
        "max_drawdown_pct": max_drawdown_pct(equity_curve),
        "trades": len(broker.fills),
        "closed_trades": len(closed),
        "win_rate_pct": (wins / len(closed) * 100.0) if closed else None,
        "realized_pnl": broker.realized_pnl,
        "fees_paid": fees,
        "fee_drag_pct_of_capital": fees / capital * 100.0,
    }


def format_report(r: dict) -> str:
    wr = f"{r['win_rate_pct']:.1f}%" if r["win_rate_pct"] is not None else "n/a"
    return (
        f"\n=== Backtest: {r['symbol']}  ({r['start_utc']} -> {r['end_utc']}, "
        f"{r['bars']} bars) ===\n"
        f"starting capital      : {r['starting_capital']:,.2f}\n"
        f"final equity          : {r['final_equity']:,.2f}\n"
        f"total return          : {r['total_return_pct']:+.2f}%\n"
        f"buy & hold return     : {r['buy_hold_return_pct']:+.2f}%\n"
        f"max drawdown          : {r['max_drawdown_pct']:.2f}%\n"
        f"trades (fills)        : {r['trades']}\n"
        f"closed round-trips    : {r['closed_trades']}\n"
        f"win rate (closed)     : {wr}\n"
        f"realized P&L          : {r['realized_pnl']:,.2f}\n"
        f"fees paid             : {r['fees_paid']:,.2f}  "
        f"({r['fee_drag_pct_of_capital']:.3f}% of capital)"
    )


# ----------------------------------------------------------------- engine ----
def run_backtest(candles: list[dict], strategy, symbol: str = "SYM",
                 capital: float = 10_000.0, fee_pct: float = 0.001,
                 warmup: int = 0) -> tuple[PaperBroker, ClosedTradeLog,
                                           list[float], dict]:
    """Replay `strategy` bar-by-bar through a PaperBroker.

    Bars [:warmup] feed the strategy's indicators but suppress execution
    (indicator warm-up, as a freshly deployed bot would have). Every fill
    happens at that bar's close. Long-only: sell qty is clamped to holdings.
    """
    broker = PaperBroker(starting_cash=capital, fee_pct=fee_pct)
    log = ClosedTradeLog()
    equity_curve: list[float] = []
    for i, c in enumerate(candles):
        pos = broker.positions.get(symbol)
        state = {
            "i": i, "ts": c["ts"], "symbol": symbol, "close": c["close"],
            "cash": broker.cash,
            "position_qty": pos.qty if pos else 0.0,
            "equity": broker.equity({symbol: c["close"]}),
        }
        sig = strategy(state) or {}
        side, qty = sig.get("side"), sig.get("qty")
        if side in ("buy", "sell") and isinstance(qty, (int, float)) and qty > 0:
            if i >= warmup:
                if side == "sell":
                    held = broker.positions.get(symbol)
                    qty = min(qty, held.qty) if held else 0.0
                if qty > 1e-12:
                    broker.order(symbol, side, float(qty), c["close"], ts=i)
                    if side == "buy":
                        log.on_buy(qty, c["close"], i)
                    else:
                        log.on_sell(qty, c["close"], i)
        if i >= warmup:
            equity_curve.append(broker.equity({symbol: c["close"]}))
    report = summarize(candles, broker, log, equity_curve, symbol, capital,
                       warmup)
    return broker, log, equity_curve, report


# ------------------------------------------------------- demo strategy -------
def ema_cross_strategy(fast: int = 12, slow: int = 26, rsi_period: int = 14,
                       rsi_overbought: float = 75.0,
                       pos_frac: float = 0.98):
    """EMA cross with an RSI-overbought entry guard.

    Buy on fast-EMA crossing above slow-EMA while RSI < overbought;
    sell (flatten) on the downward cross. Incremental indicator updates
    exactly mirror indicators.ema_series / indicators.rsi.
    """
    st: dict = {"n": 0, "buf": [], "f": None, "s": None,
                "gs": [], "ls": [], "ag": None, "al": None, "prev_px": None}

    def strat(s: dict) -> dict:
        st["n"] += 1
        n, px = st["n"], s["close"]
        kf, ks = 2 / (fast + 1), 2 / (slow + 1)
        f_prev, s_prev = st["f"], st["s"]          # values as of prior bar
        if n <= slow:
            st["buf"].append(px)
        if n == fast:
            st["f"] = sum(st["buf"][:fast]) / fast
        elif n > fast:
            st["f"] = px * kf + st["f"] * (1 - kf)
        if n == slow:
            st["s"] = sum(st["buf"][:slow]) / slow
        elif n > slow:
            st["s"] = px * ks + st["s"] * (1 - ks)

        # incremental Wilder RSI (mirrors indicators.rsi)
        rsi_val = None
        if st["prev_px"] is not None:
            d = px - st["prev_px"]
            st["gs"].append(max(d, 0.0))
            st["ls"].append(max(-d, 0.0))
            ng = len(st["gs"])
            if ng == rsi_period:
                st["ag"] = sum(st["gs"]) / rsi_period
                st["al"] = sum(st["ls"]) / rsi_period
            elif ng > rsi_period:
                st["ag"] = (st["ag"] * (rsi_period - 1)
                            + st["gs"][-1]) / rsi_period
                st["al"] = (st["al"] * (rsi_period - 1)
                            + st["ls"][-1]) / rsi_period
            if ng >= rsi_period:
                rsi_val = (100.0 if st["al"] == 0 else
                           100 - 100 / (1 + st["ag"] / st["al"]))
        st["prev_px"] = px

        out = {"side": None, "rsi": rsi_val}
        if f_prev is None or s_prev is None:
            return out
        cross_up = f_prev <= s_prev and st["f"] > st["s"]
        cross_dn = f_prev >= s_prev and st["f"] < st["s"]
        pos = s["position_qty"]
        if pos <= 0 and cross_up and (rsi_val is None
                                      or rsi_val < rsi_overbought):
            qty = round(s["cash"] * pos_frac / px, 8)
            if qty > 0:
                return {"side": "buy", "qty": qty, "rsi": rsi_val}
        elif pos > 0 and cross_dn:
            return {"side": "sell", "qty": abs(pos), "rsi": rsi_val}
        return out

    return strat


# -------------------------------------------------------------------- CLI ----
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m demobot.backtest",
        description="Bar-by-bar backtest over Binance historical klines.")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="1d", choices=sorted(INTERVAL_MS))
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--capital", type=float, default=10_000.0)
    ap.add_argument("--fee-pct", type=float, default=0.001)
    ap.add_argument("--fast", type=int, default=12)
    ap.add_argument("--slow", type=int, default=26)
    ap.add_argument("--rsi-period", type=int, default=14)
    ap.add_argument("--rsi-max", type=float, default=75.0)
    ap.add_argument("--pos-frac", type=float, default=0.98)
    ap.add_argument("--json", action="store_true", help="dump JSON report too")
    args = ap.parse_args(argv)

    warmup = max(args.slow + 5, args.rsi_period + 25, 60)
    print(f"fetching {args.days}d of {args.interval} klines for "
          f"{args.symbol} (+{warmup} warmup bars)...")
    candles, _ = load_history(args.symbol, args.interval, args.days,
                              warmup_bars=warmup)
    print(f"fetched {len(candles)} candles")
    strategy = ema_cross_strategy(fast=args.fast, slow=args.slow,
                                  rsi_period=args.rsi_period,
                                  rsi_overbought=args.rsi_max,
                                  pos_frac=args.pos_frac)
    _, _, _, report = run_backtest(candles, strategy, symbol=args.symbol,
                                   capital=args.capital, fee_pct=args.fee_pct,
                                   warmup=warmup)
    print(format_report(report))
    if args.json:
        import json
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
