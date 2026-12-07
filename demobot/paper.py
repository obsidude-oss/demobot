"""PaperBroker — simulated order matching with balance/position tracking.

Same interface later maps onto a real venue (ccxt), so strategy code doesn't change.
State persists to a JSON file so the executor survives restarts without
losing positions or fill history.
"""
import json
import os
from dataclasses import dataclass, field
import time

from demobot.resilience import load_state_file, save_state_file


@dataclass
class Position:
    symbol: str
    qty: float          # positive long, negative short
    entry_price: float
    opened_ts: float


@dataclass
class Fill:
    ts: float
    symbol: str
    side: str           # buy | sell
    qty: float
    price: float
    fee: float          # absolute fee amount charged for this fill


@dataclass
class PaperBroker:
    starting_cash: float = 10_000.0
    fee_pct: float = 0.001      # 0.1% taker, typical retail
    cash: float = None
    positions: dict[str, Position] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    realized_pnl: float = 0.0

    def __post_init__(self):
        if self.cash is None:
            self.cash = self.starting_cash

    def equity(self, mark_prices: dict[str, float]) -> float:
        mkt = sum(p.qty * mark_prices.get(p.symbol, p.entry_price)
                  for p in self.positions.values())
        return self.cash + mkt

    def unrealized_pnl(self, mark_prices: dict[str, float]) -> float:
        return sum((mark_prices.get(p.symbol, p.entry_price) - p.entry_price) * p.qty
                   for p in self.positions.values())

    # ---------- persistence ----------
    def to_dict(self) -> dict:
        return {
            "starting_cash": self.starting_cash,
            "fee_pct": self.fee_pct,
            "cash": self.cash,
            "realized_pnl": self.realized_pnl,
            "positions": {s: vars(p) for s, p in self.positions.items()},
            "fills": [vars(f) for f in self.fills[-500:]],  # cap history file
        }

    def save(self, path: str) -> None:
        # atomic replace + one-generation .bak kept beside the primary
        save_state_file(self.to_dict(), path)

    @classmethod
    def load(cls, path: str) -> "PaperBroker":
        def _construct(d):
            b = cls(starting_cash=d["starting_cash"], fee_pct=d["fee_pct"])
            b.cash = d["cash"]
            b.realized_pnl = d["realized_pnl"]
            b.positions = {s: Position(**pd) for s, pd in
                           d["positions"].items()}
            b.fills = [Fill(**fd) for fd in d["fills"]]
            return b

        b = load_state_file(path, loader=_construct)
        if b is None:
            b = cls()      # unrecoverable: fresh book, quota names intact
        return b

    def order(self, symbol: str, side: str, qty: float,
              price: float, ts: float | None = None) -> Fill:
        assert side in ("buy", "sell"), "side must be buy|sell"
        assert qty > 0, "qty must be positive"
        ts = ts or time.time()
        signed = qty if side == "buy" else -qty
        cost = signed * price
        fee = abs(qty * price) * self.fee_pct
        self.cash -= cost + fee

        pos = self.positions.get(symbol)
        if pos is None or pos.qty == 0:
            self.positions[symbol] = Position(symbol, signed, price, ts)
        elif (pos.qty > 0) == (signed > 0):
            total_qty = pos.qty + signed
            pos.entry_price = ((pos.entry_price * abs(pos.qty)) +
                               price * abs(signed)) / abs(total_qty)
            pos.qty = total_qty
        else:
            closing = min(abs(pos.qty), abs(signed))
            pnl = (price - pos.entry_price) * closing * (1 if pos.qty > 0 else -1)
            self.realized_pnl += pnl
            remaining = pos.qty + signed
            if remaining == 0:
                del self.positions[symbol]
            else:
                pos.qty = remaining
                # keep original entry when trimming a same-direction position;
                # re-price to fill price only when the position crossed zero
                # (prior signed qty vs remaining have opposite signs)
                prior = remaining - signed
                if prior * remaining < 0:
                    pos.entry_price = price

        fill = Fill(ts, symbol, side, qty, price, fee)
        self.fills.append(fill)
        return fill
