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
from demobot.resilience import load_state_file, save_state_file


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
    # confluence bonus: when a leader position belongs to a same-direction
    # group holding >= confluence_min_holders leaders (leaders-book
    # data.confluence[]), entry gate relaxes to confluence_relaxed_win_rate
    # and the alert is tagged [CONFLUENCE xN]
    confluence_enabled: bool = True
    confluence_min_holders: int = 2
    confluence_relaxed_win_rate: float = 0.45
    # concentration limits: max simultaneous copies per leader, and total
    # gross open notional ceiling (% of equity) — crossing it evicts the
    # OLDEST paper copies first (FIFO by opened_ts) before a new entry
    max_open_copies_per_trader: int = 5
    max_heat_pct: float = 35.0          # 0 disables the heat governor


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


@dataclass
class CloseEvent:
    """One leader 'close' event extracted from /feed rows[].events[].

    Shape (live probe 2026-12-07): events[] carry
    {id, type:'close', price, priceStatus, direction, positionId, traderId,
     assetId, asset:{id,name,symbol}}."""
    event_id: int | str | None
    position_id: int | None
    trader_id: int | None
    asset_id: int | None
    asset_symbol: str | None = None      # from feed payload (authoritative)
    direction: str = ""
    price: float | None = None
    price_status: str | None = None
    time_of_event: str | None = None

    def paper_symbol(self) -> str:
        """Paper symbol implied by the feed row's asset.symbol."""
        sym = (self.asset_symbol or "").strip().upper()
        return f"{sym}-PAPER" if sym else ""


def extract_close_events(feed_payload: dict) -> list[CloseEvent]:
    """Pure extractor for /feed payloads -> close events (offline-testable).

    Defensive: malformed rows/events are skipped silently, matching the
    normalization style of normalize_leaders_book().
    """
    data = feed_payload.get("data") if isinstance(feed_payload, dict) else None
    if not isinstance(data, dict):
        return []
    out: list[CloseEvent] = []
    for row in data.get("results") or []:
        if not isinstance(row, dict):
            continue
        for ev in row.get("events") or []:
            if not isinstance(ev, dict) or ev.get("type") != "close":
                continue
            asset = ev.get("asset") if isinstance(ev.get("asset"),
                                                  dict) else {}
            price = _num_local(ev.get("price"))
            if ev.get("id") is None or not price or price <= 0:
                continue
            out.append(CloseEvent(
                event_id=ev.get("id"),
                position_id=_num_local(ev.get("positionId"), int),
                trader_id=_num_local(ev.get("traderId"), int),
                asset_id=_num_local(ev.get("assetId"), int),
                asset_symbol=asset.get("symbol"),
                direction=(ev.get("direction") or "").strip().lower(),
                price=price,
                price_status=ev.get("priceStatus"),
                time_of_event=ev.get("timeOfEvent")))
    return out


def _num_local(v, cast=float):
    try:
        if v is None or v == "":
            return None
        return cast(v)
    except (TypeError, ValueError):
        return None


@dataclass
class CloseAction:
    """A paper exit mirrored from a leader close event."""
    ts: float
    event_id: int | str | None
    trader_id: int | None
    asset: str
    qty: float
    close_price: float
    entry_price: float
    realized_pnl: float
    fee: float
    equity_after: float

    def telegram_line(self) -> str:
        return (f"[COPYCAT-CLOSE] trader={self.trader_id} "
                f"asset={self.asset} SELL qty={self.qty:g} "
                f"@ {self.close_price:g} (copied entry {self.entry_price:g}) "
                f"realized_pnl={self.realized_pnl:+.2f} "
                f"equity={self.equity_after:.2f} feed_event={self.event_id}")


class CopySignalStore:
    """Persisted (trader,asset,side)->first_seen_ts dedup registry."""

    def __init__(self, path: str, ttl_sec: float = 7 * 24 * 3600):
        self.path = path
        self.ttl_sec = ttl_sec
        self.seen: dict[tuple, float] = {}
        self._load()

    def _load(self) -> None:
        def apply(d):
            seen: dict[tuple, float] = {}
            now = time.time()
            for k, ts in (d.get("seen") or {}).items():
                try:
                    t = float(ts)
                except (TypeError, ValueError):
                    continue
                key = tuple(int(x) if x.isdigit() else x
                            for x in k.split("|"))
                if now - t <= self.ttl_sec:        # drop expired on load
                    seen[key] = t
            self.seen = seen
            return self

        got = load_state_file(self.path, loader=apply)
        if got is None:
            self.seen = {}          # fresh registry, daemon keeps running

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

    def event_seen(self, event_id, now: float | None = None) -> bool:
        """Dedup namespace for consumed feed event ids (shared TTL)."""
        return self.seen_recently(("close-event", str(event_id)), now=now)

    def mark_event(self, event_id, ts: float | None = None) -> None:
        self.mark(("close-event", str(event_id)), ts=ts)

    def save(self) -> None:
        payload = {"ttl_sec": self.ttl_sec, "version": 1,
                   "saved_at": time.time(),
                   "seen": {"|".join(map(str, k)): ts
                            for k, ts in self.seen.items()}}
        # atomic + one-generation .bak behind the primary
        save_state_file(payload, self.path)


class TraderCopiesLedger:
    """Persisted trader -> {paper_symbol: opened_ts} open-copy registry.

    Powers the per-leader allocation cap (no single leader concentrates the
    paper book) and lets exit/eviction paths retire their counts.  Separate
    file from the broker book so neither format nor CLI contract moves; a
    missing file simply means zero recorded copies (rebuilt lazily).
    """

    def __init__(self, path: str):
        self.path = path
        self.opened: dict[int, dict[str, float]] = {}
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        def apply(d):
            reg: dict[int, dict[str, float]] = {}
            for tid, syms in (d.get("opened") or {}).items():
                try:
                    tid_i = int(tid)
                except (TypeError, ValueError):
                    continue
                if isinstance(syms, dict):
                    reg[tid_i] = {str(s): float(t) for s, t in syms.items()
                                  if isinstance(t, (int, float))}
            self.opened = reg
            return self

        load_state_file(self.path, loader=apply)

    def save(self) -> None:
        payload = {"version": 1, "saved_at": time.time(),
                   "opened": {str(t): dict(s) for t, s in self.opened.items()}}
        save_state_file(payload, self.path)

    # ------------------------------------------------------------------
    def open_count(self, trader_id: int | None) -> int:
        if trader_id is None:
            return 0
        return len(self.opened.get(int(trader_id), {}))

    def record_open(self, trader_id: int | None, symbol: str,
                    ts: float) -> None:
        if trader_id is None:
            return
        self.opened.setdefault(int(trader_id), {})[symbol] = ts

    def record_close(self, trader_id: int | None, symbol: str) -> None:
        if trader_id is None:
            return
        syms = self.opened.get(int(trader_id))
        if syms is not None:
            syms.pop(symbol, None)
            if not syms:
                self.opened.pop(int(trader_id), None)


class CopyRuleEngine:
    """Filters leader positions down to copyable paper orders.

    Filter order: direction gate -> leader win-rate gate -> dedup(TTL) ->
    sizing math.  Sizing: notional = equity * max_position_pct/100,
    qty = notional / current_price (floored to 6 dp).
    """

    def __init__(self, rules: CopyRules | None = None,
                 store: CopySignalStore | None = None,
                 ledger: "TraderCopiesLedger | None" = None):
        self.rules = rules or CopyRules()
        self.store = store
        self.ledger = ledger

    # --------------------------- confluence ----------------------------------
    @staticmethod
    def parse_confluence(raw_book: dict | None) -> dict:
        """leaders-book payload -> {(asset_id, direction): traderCount}.

        data.confluence[] rows look like (live probe 2026-12-07):
        {assetId, direction, traderCount, positionCount, ...}.  Malformed
        rows are skipped; aggregates key by (assetId, direction) — exactly
        the dimensions a copy decision cares about.
        """
        data = raw_book.get("data") if isinstance(raw_book, dict) else None
        if not isinstance(data, dict):
            return {}
        idx: dict[tuple, int] = {}
        rows = data.get("confluence")
        for row in (rows if isinstance(rows, list) else []):
            if not isinstance(row, dict):
                continue
            aid = _num_local(row.get("assetId"), int)
            n = _num_local(row.get("traderCount"), int)
            direction = (row.get("direction") or "").strip().lower()
            if aid is None or not direction or not n or n <= 0:
                continue
            idx[(aid, direction)] = max(idx.get((aid, direction), 0), n)
        return idx

    # ------------------------------ gates ----------------------------------
    def passes_filters(self, pos, equity: float,
                       now: float | None = None,
                       confluence_n: int = 0) -> tuple[bool, str]:
        r = self.rules
        if r.longs_only and pos.side != "long":
            return False, f"rejected: {pos.side or 'unknown'} side (longs_only)"
        if pos.return_pct is None:
            return False, "rejected: unpriced leader position"
        confluent = (r.confluence_enabled and
                     confluence_n >= r.confluence_min_holders)
        threshold = (r.confluence_relaxed_win_rate if confluent
                     else r.min_win_rate)
        if r.require_win_rate and pos.win_rate is None:
            return False, "rejected: no win-rate stat derivable"
        if pos.win_rate is not None and pos.win_rate < threshold:
            return False, (f"rejected: leader win-rate "
                           f"{pos.win_rate:.2f} < {threshold:.2f}"
                           + (f" (confluence x{confluence_n} relaxed)"
                              if confluent else ""))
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

    def _entry_size_pct(self, pos, confluence_n: int = 0) -> float:
        """Per-candidate sizing.  Base behavior: the fixed rules percentage.

        When an upper layer (AlphaCopyEngine) registers a ``size_pct_hook``
        callable, ITS per-candidate percentage wins (fractional Kelly-lite
        etc.).  Hook failures are contained: any exception or non-positive
        value falls back to the fixed pct — sizing may never brick a copy.
        """
        hook = getattr(self, "size_pct_hook", None)
        if callable(hook):
            try:
                v = float(hook(pos, confluence_n))
                if v > 0:
                    return v
            except Exception:
                pass
        return self.rules.max_position_pct

    # -------------------------- exit copying ----------------------------------
    def process_exits(self, events: list, broker: PaperBroker,
                      notifier: Notifier | None = None,
                      symbol_by_asset: dict | None = None,
                      now: float | None = None) -> list:
        """Mirror leader 'close' feed events onto our open paper copies.

        Matching paper symbol resolution order:
          1. feed event asset.symbol -> '<SYM>-PAPER'
          2. symbol_by_asset map (assetId -> enriched paper symbol) from the
             current leaders-book snapshot (covers books not yet enriched)
        A matching LONG copy closes at the leader's close price (sell-to-flat,
        P&L lands in broker.realized_pnl); SHORT copies cover by buying back.
        Consumed event ids are marked in the dedup store regardless of match
        outcome so each /feed event is acted on exactly once.
        """
        now = now if now is not None else time.time()
        out = []
        for ev in events:
            if self.store and self.store.event_seen(ev.event_id, now=now):
                continue
            sym = ev.paper_symbol() or \
                (symbol_by_asset or {}).get(ev.asset_id, "")
            pos = broker.positions.get(sym) if sym else None
            if pos is not None and pos.qty != 0:
                closing_long = pos.qty > 0 and ev.direction in ("long", "")
                covering_short = pos.qty < 0 and ev.direction == "short"
                if closing_long or covering_short:
                    qty = abs(pos.qty)
                    entry = pos.entry_price
                    realized_before = broker.realized_pnl
                    side = "sell" if closing_long else "buy"
                    try:
                        fill = broker.order(sym, side, qty, float(ev.price),
                                            ts=now)
                    except Exception as exc:        # paper venue hiccup
                        print(f"[COPYCAT-CLOSE] SKIP {sym} order error: {exc}")
                        if self.store:
                            self.store.mark_event(ev.event_id, ts=now)
                        continue
                    pnl = broker.realized_pnl - realized_before
                    ca = CloseAction(
                        ts=now, event_id=ev.event_id, trader_id=ev.trader_id,
                        asset=sym, qty=qty, close_price=float(ev.price),
                        entry_price=entry, realized_pnl=pnl,
                        fee=fill.fee,
                        equity_after=broker.equity(
                            {s: p.entry_price for s, p in
                             broker.positions.items()}))
                    out.append(ca)
                    if self.ledger:
                        self.ledger.record_close(ev.trader_id, sym)
                    if notifier:
                        notifier.send(ca.telegram_line())
            if self.store:
                self.store.mark_event(ev.event_id, ts=now)
        return out

    # --------------------- concentration governors ----------------------------
    @staticmethod
    def gross_heat_pct(broker: PaperBroker, marks: dict, equity: float) -> float:
        """Gross open notional as % of equity (both directions summed)."""
        if equity <= 0:
            return 0.0
        gross = sum(abs(p.qty) * marks.get(s, p.entry_price)
                    for s, p in broker.positions.items())
        return gross / equity * 100.0

    def _enforce_heat(self, broker: PaperBroker, marks: dict,
                      equity: float, notifier: Notifier | None = None,
                      now: float | None = None) -> list[str]:
        """FIFO-evict oldest paper copies while heat exceeds the cap.

        Oldest = lowest opened_ts (copies land via process()'s broker.order
        ts).  Retires the per-leader ledger entries and alerts each eviction
        once.  Returns evicted symbols in eviction order.
        """
        r = self.rules
        now = now if now is not None else time.time()
        if r.max_heat_pct <= 0:
            return []
        evicted: list[str] = []
        while broker.positions and \
                self.gross_heat_pct(broker, marks, equity) > r.max_heat_pct:
            oldest_sym, oldest = min(
                broker.positions.items(), key=lambda kv: kv[1].opened_ts)
            px = marks.get(oldest_sym) or oldest.entry_price
            qty = abs(oldest.qty)
            try:
                broker.order(oldest_sym, "sell", qty, float(px), ts=now)
            except Exception as exc:            # paper venue hiccup
                print(f"[COPYCAT-HEAT] eviction order failed "
                      f"{oldest_sym}: {exc}")
                break
            evicted.append(oldest_sym)
            if self.ledger:
                for tid, syms in list(self.ledger.opened.items()):
                    if oldest_sym in syms:
                        self.ledger.record_close(tid, oldest_sym)
            print(f"[COPYCAT-HEAT] evicted {oldest_sym} qty={qty:g} "
                  f"@ {float(px):g} (oldest copy; heat>{r.max_heat_pct:g}%)")
            if notifier:
                notifier.send(f"[COPYCAT-HEAT] evicted {oldest_sym} "
                              f"qty={qty:g} @ {float(px):g} "
                              f"(oldest copy; portfolio heat > "
                              f"{r.max_heat_pct:g}%)")
        return evicted

    # ---------------------------- pipeline -----------------------------------
    def process(self, positions: list, broker: PaperBroker,
                notifier: Notifier | None = None,
                now: float | None = None,
                confluence_idx: dict | None = None) -> list[CopyAction]:
        """Filter+size+order+alert. Marks processed keys in the store even
        on broker rejection so one broken symbol can't spam every cycle.

        confluence_idx: {(asset_id, direction): traderCount} from
        CopyRuleEngine.parse_confluence() — members of >=2-holder
        same-direction groups may enter at the relaxed win-rate gate and
        their alerts are tagged [CONFLUENCE xN].
        """
        now = now if now is not None else time.time()
        r = self.rules
        marks = {p.symbol(): p.current_price for p in positions
                 if p.tradable()}
        equity = broker.equity(marks)
        actions: list[CopyAction] = []

        def conf_n(p) -> int:
            if not confluence_idx:
                return 0
            return int(confluence_idx.get((p.asset_id, p.side), 0))

        candidates = [(p, conf_n(p)) for p in positions
                      if self.passes_filters(p, equity, now=now,
                                             confluence_n=conf_n(p))[0]]
        for pos, cn in sorted(candidates,
                              key=lambda pc: (pc[0].trader_rank or 9999,
                                              pc[0].asset_id or 0)):
            if len(actions) >= r.max_copies_per_cycle:
                break
            # per-leader allocation cap: never concentrate the paper book
            # in one leader's conviction (None trader rows are exempt)
            if self.ledger and pos.trader_id is not None and \
                    r.max_open_copies_per_trader > 0 and \
                    self.ledger.open_count(pos.trader_id) >= \
                    r.max_open_copies_per_trader:
                print(f"[COPYCAT] SKIP trader={pos.trader_id} "
                      f"asset={pos.symbol()} "
                      f"per-leader cap {r.max_open_copies_per_trader} "
                      f"open copies reached")
                if self.store:
                    self.store.mark(pos.dup_key(), ts=now)
                continue
            # portfolio heat governor: FIFO-evict oldest copies when the
            # incoming copy would push gross notional past the ceiling
            # (projection uses THIS candidate's actual sizing pct)
            proj_pct = self._entry_size_pct(pos, cn)
            if r.max_heat_pct > 0 and self.gross_heat_pct(
                    broker, marks, equity) + proj_pct > \
                    r.max_heat_pct:
                self._enforce_heat(broker, marks, equity, notifier=notifier,
                                   now=now)
            price = float(pos.current_price)
            qty = self.size_qty(equity, proj_pct, price)
            ok = qty > 0
            note = ""
            if cn >= r.confluence_min_holders:
                note = f"[CONFLUENCE x{cn}] "
            if ok:
                try:
                    fill = broker.order(pos.symbol(), "buy", qty, price,
                                        ts=now)
                    note += f"fill fee {fill.fee:.4f}"
                except Exception as exc:            # paper venue hiccup
                    ok, note, qty = False, f"order error: {exc}", 0.0
            if self.store:
                self.store.mark(pos.dup_key(), ts=now)
            if ok and self.ledger:
                self.ledger.record_open(pos.trader_id, pos.symbol(), now)
            if ok:
                action = CopyAction(
                    ts=now, trader_id=pos.trader_id, asset=pos.symbol(),
                    side="buy", qty=qty, fill_price=price,
                    ref_entry=pos.entry_price, ref_return_pct=pos.return_pct,
                    equity_after=broker.equity({**marks,
                                                pos.symbol(): price}),
                    note=note.strip())
                actions.append(action)
                if notifier:
                    notifier.send(action.telegram_line())
            else:
                note_txt = (f"[COPYCAT] SKIP trader={pos.trader_id} "
                            f"asset={pos.symbol()} order={note.strip()}")
                print(note_txt)
        return actions
