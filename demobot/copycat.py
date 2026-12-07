"""CopyCat TG — social-copy paper-trading driven by Centaur Leaders Book.

Polls CentaurClient.leaders_book(), pushes every freshly-seen leader
position that passes CopyRuleEngine through a PaperBroker order sized as a
fixed percent of current paper equity, and fires a Telegram/console alert
via Notifier (fully dry-run capable without TELEGRAM_* creds).

Dedup state persists as copy_state.json next to the broker state file;
keys are (trader, asset, side) with a TTL so a leader re-entering the same
setup after expiry can fire again.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

from demobot.notifier import Notifier
from demobot.paper import PaperBroker


@dataclass
class CopyRules:
    longs_only: bool = True
    min_win_rate: float = 0.55          # leader computed win-rate (see
                                        # centaur_client.TraderPosition)
    require_win_rate: bool = True       # skip leaders whose book has no
                                        # priced positions at all
    max_position_pct: float = 2.0       # % of paper equity per copy
    min_notional_usd: float = 5.0       # skip dust copies
    dedup_ttl_sec: float = 7 * 24 * 3600
    max_copies_per_cycle: int = 3       # spread risk across polls


@dataclass
class CopyAction:
    ts: float
    trader_id: int | None
    asset: str                  # paper symbol
    side: str                   # buy | sell
    qty: float
    fill_price: float
    ref_entry: float | None     # leader openPrice
    ref_return_pct: float | None
    equity_after: float
    note: str = ""

    def telegram_line(self) -> str:
        parts = [
            f"[COPYCAT] trader={self.trader_id}",
            f"asset={self.asset}",
            f"{self.side.upper()}",
            f"qty={self.qty:g}",
            f"@ {self.fill_price:g}",
            f"(leader entry ref {self.ref_entry:g})"
            if self.ref_entry is not None else "(leader entry ref n/a)",
            f"paper equity after={self.equity_after:.2f}",
        ]
        line = " ".join(parts)
        if self.note:
            line += f"  # {self.note}"
        return line


class CopySignalStore:
    """Persisted (trader,asset,side)->first_seen_ts dedup registry."""

    def __init__(self, path: str, ttl_sec: float = 7 * 24 * 3600):
        self.path = path
        self.ttl_sec = ttl_sec
        self.seen: dict[tuple, float] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                raw = json.load(f)
        except (OSError, ValueError):
            return
        now = time.time()
        for k, ts in (raw.get("seen") or {}).items():
            try:
                t = float(ts)
            except (TypeError, ValueError):
                continue
            key = tuple(int(x) if x.isdigit() else x for x in k.split("|"))
            if now - t <= self.ttl_sec:            # drop expired on load
                self.seen[key] = t

    def seen_recently(self, key: tuple, now: float | None = None) -> bool:
        ts = self.seen.get(tuple(key))
        if ts is None:
            return False
        now = now if now is not None else time.time()
        if now - ts > self.ttl_sec:
            self.seen.pop(tuple(key), None)        # lazy expiry on touch
            return False
        return True

    def mark(self, key: tuple, ts: float | None = None) -> None:
        self.seen[tuple(key)] = ts if ts is not None else time.time()

    def purge_expired(self, now: float | None = None) -> int:
        now = now if now is not None else time.time()
        stale = [k for k, ts in self.seen.items() if now - ts > self.ttl_sec]
        for k in stale:
            del self.seen[k]
        return len(stale)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        payload = {"ttl_sec": self.ttl_sec, "version": 1,
                   "saved_at": time.time(),
                   "seen": {"|".join(map(str, k)): ts
                            for k, ts in self.seen.items()}}
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=1)
        os.replace(tmp, self.path)


class CopyRuleEngine:
    """Filters leader positions down to copyable paper orders.

    Filter order: direction gate -> leader win-rate gate -> dedup(TTL) ->
    sizing math.  Sizing: notional = equity * max_position_pct/100,
    qty = notional / current_price (floored to 6 dp).
    """

    def __init__(self, rules: CopyRules | None = None,
                 store: CopySignalStore | None = None):
        self.rules = rules or CopyRules()
        self.store = store

    # ------------------------------ gates ----------------------------------
    def passes_filters(self, pos, equity: float,
                       now: float | None = None) -> tuple[bool, str]:
        r = self.rules
        if r.longs_only and pos.side != "long":
            return False, f"rejected: {pos.side or 'unknown'} side (longs_only)"
        if pos.return_pct is None:
            return False, "rejected: unpriced leader position"
        if r.require_win_rate and pos.win_rate is None:
            return False, "rejected: no win-rate stat derivable"
        if pos.win_rate is not None and pos.win_rate < r.min_win_rate:
            return False, (f"rejected: leader win-rate "
                           f"{pos.win_rate:.2f} < {r.min_win_rate}")
        if not pos.tradable():
            return False, "rejected: no live current price"
        notional = equity * r.max_position_pct / 100.0
        if notional < r.min_notional_usd:
            return False, f"rejected: notional {notional:.2f} < min"
        if self.store and self.store.seen_recently(pos.dup_key(), now=now):
            return False, "dedup: already copied within TTL"
        return True, "accepted"

    # ----------------------------- sizing -----------------------------------
    @staticmethod
    def size_qty(equity: float, pct: float, price: float) -> float:
        """Floor to 6dp; returns 0.0 when degenerate."""
        if equity <= 0 or price <= 0 or pct <= 0:
            return 0.0
        notional = equity * pct / 100.0
        return int(notional / price * 1e6) / 1e6

    # ---------------------------- pipeline -----------------------------------
    def process(self, positions: list, broker: PaperBroker,
                notifier: Notifier | None = None,
                now: float | None = None) -> list[CopyAction]:
        """Filter+size+order+alert. Marks processed keys in the store even
        on broker rejection so one broken symbol can't spam every cycle."""
        now = now if now is not None else time.time()
        r = self.rules
        marks = {p.symbol(): p.current_price for p in positions
                 if p.tradable()}
        equity = broker.equity(marks)
        actions: list[CopyAction] = []
        candidates = [p for p in positions
                      if self.passes_filters(p, equity, now=now)[0]]
        for pos in sorted(candidates, key=lambda p: (p.trader_rank or 9999,
                                                     p.asset_id or 0)):
            if len(actions) >= r.max_copies_per_cycle:
                break
            price = float(pos.current_price)
            qty = self.size_qty(equity, r.max_position_pct, price)
            note = ""
            ok = qty > 0
            if ok:
                try:
                    fill = broker.order(pos.symbol(), "buy", qty, price,
                                        ts=now)
                    note = (f"fill fee {fill.fee:.4f}")
                except Exception as exc:            # paper venue hiccup
                    ok, note, qty = False, f"order error: {exc}", 0.0
            if self.store:
                self.store.mark(pos.dup_key(), ts=now)
            if ok:
                action = CopyAction(
                    ts=now, trader_id=pos.trader_id, asset=pos.symbol(),
                    side="buy", qty=qty, fill_price=price,
                    ref_entry=pos.entry_price, ref_return_pct=pos.return_pct,
                    equity_after=broker.equity({**marks,
                                                pos.symbol(): price}),
                    note=note)
                actions.append(action)
                if notifier:
                    notifier.send(action.telegram_line())
            else:
                note_txt = (f"[COPYCAT] SKIP trader={pos.trader_id} "
                            f"asset={pos.symbol()} order={note}")
                print(note_txt)
        return actions
