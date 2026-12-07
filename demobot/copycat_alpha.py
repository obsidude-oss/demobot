"""CopyCat Alpha layer — edge-seeking entry selection + exit discipline.

Lives ON TOP OF demobot.copycat.CopyRuleEngine (subclass, never a fork):

  * Entries: every candidate that passes the inherited filters is SCORED
    (leader consistency 0.35, conviction 0.20, recency 0.15, confluence
    membership 0.20, volatility sanity 0.10) and only the top-K scoring
    candidates per cycle are actually copied.  Scarcity forces selectivity.
  * Exits: every held paper position is evaluated each cycle against a
    fixed ladder (hard stop -3%, take-profit +6%, trailing stop 2.5%
    armed at +3%, 72h flat-PnL time stop) using Centaur ``currentPrice``
    ONLY when ``priceStatus == "available"`` — stale quotes never trigger
    an exit (conservative: we stay in rather than act on a dead price).
  * Portfolio heat: mirrored from the optimizer's cap when its module is
    importable, else our own config default (0.35).  We only GATE new
    entries; we never evict existing positions (that is the optimizer's
    job — doing both would double-evict).

The daemon (run_copycat.py) picks this up on next operator restart via
copycat_alpha.make_engine(); the running process is untouched.

Persisted state (NEW file state/copycat_alpha.json, own schema v1):
per-symbol trailing-arm/high-water bookkeeping.  Existing broker and
copy_state schemas are NOT modified.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from demobot.copycat import CopyRuleEngine, CopyRules, CopySignalStore

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "copycat_alpha.toml")


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass
class AlphaConfig:
    """Weighted entry-selection + exit-ladder settings (see
    copycat_alpha.toml at the repo root for the documented defaults)."""

    enabled: bool = True
    top_k: int = 5
    # --- score weights (should sum to ~1.0; renormalized defensively) ---
    weight_consistency: float = 0.35
    weight_conviction: float = 0.20
    weight_recency: float = 0.15
    weight_confluence: float = 0.20
    weight_volatility: float = 0.10
    # --- component knobs ---
    recency_window_hours: float = 168.0     # linear decay to 0 over 1 week
    vol_spread_ceiling: float = 0.50        # |cur/open-1| beyond this decays
    conviction_cap: float = 2.0             # openPrice vs leader-mean clip
    # --- exit ladder (% moves relative to OUR fill price) ---
    stop_loss_pct: float = 3.0
    take_profit_pct: float = 6.0
    trail_arm_pct: float = 3.0
    trail_pct: float = 2.5
    time_stop_hours: float = 72.0
    flat_band_pct: float = 0.5              # |return| <= band counts as flat
    # --- risk ---
    portfolio_heat_cap: float = 0.35        # used only if optimizer absent

    @staticmethod
    def from_dict(d: dict) -> "AlphaConfig":
        cfg = AlphaConfig()
        for fld in cfg.__dataclass_fields__:
            if fld in d:
                setattr(cfg, fld, type(getattr(cfg, fld))(d[fld]))
        cfg.renormalize_weights()
        return cfg

    def renormalize_weights(self) -> None:
        """Clamp negatives, force the four visible weights to sum to 1."""
        ws = [max(0.0, w) for w in (
            self.weight_consistency, self.weight_conviction,
            self.weight_recency, self.weight_confluence,
            self.weight_volatility)]
        total = sum(ws)
        if total <= 0:                       # pathological config: go neutral
            ws = [0.2, 0.2, 0.2, 0.2, 0.2]
            total = 1.0
        (self.weight_consistency, self.weight_conviction,
         self.weight_recency, self.weight_confluence,
         self.weight_volatility) = [w / total for w in ws]


def load_config(path: str | None = None) -> AlphaConfig:
    """Parse copycat_alpha.toml (stdlib tomllib). Missing/invalid file ->
    compiled-in defaults; unknown keys ignored; a syntactically broken
    value bubbles as a config error the operator must fix (loud, silent
    misconfiguration is worse)."""
    p = path or DEFAULT_CONFIG_PATH
    if not os.path.exists(p):
        return AlphaConfig()
    try:
        import tomllib
        with open(p, "rb") as f:
            raw = tomllib.load(f)
    except ModuleNotFoundError:              # py<3.11 fallback: naive parser
        raw = _naive_toml(p)
    merged: dict = {}
    for section in ("selection", "exits", "risk", "alpha"):
        vals = raw.get(section)
        if isinstance(vals, dict):
            merged.update(vals)
    for key, val in raw.items():
        if not isinstance(val, dict):
            merged.setdefault(key, val)
    return AlphaConfig.from_dict(merged)


def _naive_toml(path: str) -> dict:
    """Tiny [section]/key=value reader for py<3.11 (numbers/bools only)."""
    out: dict = {}
    sect: dict = {}
    for line in open(path, encoding="utf-8"):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sect = out.setdefault(line[1:-1].strip(), {})
            continue
        if "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            v = v.strip().strip('"').strip("'")
            low = v.lower()
            if low in ("true", "false"):
                sect[k] = low == "true"
            else:
                try:
                    sect[k] = float(v) if ("." in v or "e" in low) else int(v)
                except ValueError:
                    sect[k] = v
    return out


# --------------------------------------------------------------------------
# confluence membership (from the RAW leaders-book payload)
# --------------------------------------------------------------------------
def extract_confluence_assets(raw_book: dict | None) -> dict[int, set[str]]:
    """Map assetId -> set of confluence-group labels.

    The API exposes ``data.confluence[]`` groups; the exact member shape
    has drifted, so we defensively accept ``assetIds``/``assets``/
    ``members`` holding ints, {id:..} or {assetId:..}.  Unknown shapes
    yield an empty map (feature gracefully off) — never a crash.
    """
    if not isinstance(raw_book, dict):
        return {}
    data = raw_book.get("data") if isinstance(raw_book.get("data"), dict) \
        else raw_book
    groups = data.get("confluence")
    out: dict[int, set[str]] = {}
    if not isinstance(groups, list):
        return out
    for gi, grp in enumerate(groups):
        if not isinstance(grp, dict):
            continue
        label = str(grp.get("groupId") or grp.get("name")
                    or grp.get("confluenceId") or f"group{gi}")
        members: list = []
        for key in ("assetIds", "assets", "members"):
            val = grp.get(key)
            if isinstance(val, list):
                members = val
                break
        for mem in members:
            aid = None
            if isinstance(mem, bool):
                continue
            if isinstance(mem, (int, float)):
                aid = int(mem)
            elif isinstance(mem, dict):
                cand = mem.get("assetId", mem.get("id"))
                try:
                    aid = int(cand) if cand is not None else None
                except (TypeError, ValueError):
                    aid = None
            elif isinstance(mem, str) and mem.isdigit():
                aid = int(mem)
            if aid is not None:
                out.setdefault(aid, set()).add(label)
    return out


# --------------------------------------------------------------------------
# score components — each returns 0..1, documented in docs/copycat_alpha_design.md
# --------------------------------------------------------------------------
def parse_opened_at(ts: str | None) -> float | None:
    """ISO-8601 (Z-suffixed included) -> unix seconds; None on garbage."""
    if not ts or not isinstance(ts, str):
        return None
    txt = ts.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def recency_score(opened_at_unix: float | None, now: float,
                  window_hours: float) -> float:
    """Linear decay: brand-new=1.0, >=window_hours old=0.0, unreadable=0.5."""
    if opened_at_unix is None:
        return 0.5                            # neutral, don't punish blind
    age_h = max(0.0, (now - opened_at_unix) / 3600.0)
    return max(0.0, 1.0 - age_h / max(window_hours, 1e-9))


def conviction_score(entry_price: float | None, leader_entry_prices: list,
     cap: float = 2.0) -> float:
    """This position's openPrice vs the leader's mean openPrice.

    Centaur exposes NO position size, so notional-at-open (assuming equal
    units) is the honest proxy; ratio is clipped to [0, cap] then scaled
    to 0..1.  Unpriceable context -> neutral 0.5.
    """
    if entry_price is None or entry_price <= 0 or not leader_entry_prices:
        return 0.5
    priced = [p for p in leader_entry_prices if isinstance(p, (int, float))
              and p > 0]
    if not priced:
        return 0.5
    mean = sum(priced) / len(priced)
    if mean <= 0:
        return 0.5
    ratio = entry_price / mean
    return min(max(ratio, 0.0), cap) / cap


def volatility_sanity(entry_price: float | None, current_price: float | None,
                      ceiling: float = 0.50) -> float:
    """1.0 while |cur/open-1| <= ceiling, then linear decay to 0 at 2x.

    Guards against copying into positions that have already made a huge
    unpriced-stale-style move (late entry = poor risk/reward)."""
    if not entry_price or entry_price <= 0 or not current_price \
            or current_price <= 0:
        return 0.5
    spread = abs(current_price / entry_price - 1.0)
    if spread <= ceiling:
        return 1.0
    frac = (spread - ceiling) / max(ceiling, 1e-9)
    return max(0.0, 1.0 - frac)


def consistency_score(win_rate: float | None) -> float:
    """Share of the leader's priced book with positive openReturn — that is
    exactly TraderPosition.win_rate (computed client-side, no lookahead);
    unknown -> neutral 0.5."""
    if win_rate is None:
        return 0.5
    return min(max(float(win_rate), 0.0), 1.0)


def confluence_score(asset_id: int | None,
                     confluence: dict[int, set[str]]) -> float:
    """Membership breadth: 1 group=0.5, >=2 groups=1.0, none=0.0."""
    if asset_id is None:
        return 0.0
    n = len(confluence.get(int(asset_id), ()))
    if n <= 0:
        return 0.0
    return min(n, 2) / 2.0


def composite_score(pos, confluence: dict[int, set[str]], now: float,
                    cfg: AlphaConfig,
                    leader_books: dict | None = None) -> float:
    """Weighted SUM of the five components (weights renormalize to 1)."""
    books = leader_books or {}
    peers = [getattr(q, "entry_price", None)
             for q in books.get(pos.trader_id, [])]
    parts = (
        cfg.weight_consistency * consistency_score(pos.win_rate),
        cfg.weight_conviction * conviction_score(
            pos.entry_price, peers, cap=cfg.conviction_cap),
        cfg.weight_recency * recency_score(parse_opened_at(pos.opened_at),
                                           now, cfg.recency_window_hours),
        cfg.weight_confluence * confluence_score(pos.asset_id, confluence),
        cfg.weight_volatility * volatility_sanity(
            pos.entry_price, pos.current_price,
            ceiling=cfg.vol_spread_ceiling),
    )
    return float(sum(parts))


# --------------------------------------------------------------------------
# heat cap — coordinate with the optimizer's module when present
# --------------------------------------------------------------------------
HEAT_CAP_ATTRS = ("PORTFOLIO_HEAT_CAP", "HEAT_CAP", "MAX_PORTFOLIO_HEAT")
HEAT_CAP_MODULES = ("demobot.risk", "demobot.copycat_risk",
                    "demobot.optimizer_caps")


def resolve_heat_cap(fallback: float = 0.35,
                     modules: list | None = None) -> tuple[float, str]:
    """Prefer the parallel optimizer's published cap; else our own.

    Import-based so both layers share ONE number; returns (cap, source).
    """
    import importlib
    for modname in (modules if modules is not None else HEAT_CAP_MODULES):
        mod = sys.modules.get(modname)
        if mod is None:
            try:
                mod = importlib.import_module(modname)
            except Exception:                # not installed / half-written
                continue
        for attr in HEAT_CAP_ATTRS:
            val = getattr(mod, attr, None)
            if isinstance(val, (int, float)) and 0 < float(val) <= 1:
                return float(val), f"{modname}.{attr}"
    return fallback, "copycat_alpha"


def portfolio_heat(broker, marks: dict[str, float],
                   equity: float | None = None) -> float:
    """Gross open notional / equity (0.0 when equity is degenerate)."""
    eq = equity if equity is not None else broker.equity(marks)
    if eq <= 0:
        return 0.0
    gross = 0.0
    for pos in broker.positions.values():
        px = marks.get(pos.symbol) or pos.entry_price
        gross += abs(pos.qty * px)
    return gross / eq


# --------------------------------------------------------------------------
# exit ladder
# --------------------------------------------------------------------------
@dataclass
class ExitDecision:
    symbol: str
    reason: str                # STOP-LOSS-3PCT / TAKE-PROFIT-6PCT /
                               # TRAIL-STOP-2.5PCT / TIME-STOP-72H
    price: float
    entry_price: float
    return_pct: float
    qty: float
    note: str = ""

    def telegram_line(self) -> str:
        return (f"[COPYCAT-EXIT] asset={self.symbol} "
                f"reason={self.reason} qty={self.qty:g} "
                f"@ {self.price:g} entry={self.entry_price:g} "
                f"pnl%={self.return_pct:+.2f}"
                + (f"  # {self.note}" if self.note else ""))


class AlphaExitTracker:
    """Per-symbol trailing-arm + high-water bookkeeping (own state file).

    Deliberately OUTSIDE PaperBroker's JSON so the existing state-file
    schemas stay byte-identical.  Path=None -> in-memory only (tests).
    """

    def __init__(self, path: str | None = None):
        self.path = path
        self.state: dict[str, dict] = {}
        self._load()

    def get(self, symbol: str) -> dict:
        return self.state.setdefault(symbol, {"armed": False, "hw": 0.0})

    def update_high_water(self, symbol: str, price: float) -> dict:
        st = self.get(symbol)
        st["hw"] = max(float(st.get("hw") or 0.0), float(price))
        return st

    def clear(self, symbol: str) -> None:
        self.state.pop(symbol, None)

    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path) as f:
                raw = json.load(f)
            if isinstance(raw.get("positions"), dict):
                self.state = {str(k): {"armed": bool(v.get("armed")),
                                       "hw": float(v.get("hw") or 0.0)}
                              for k, v in raw["positions"].items()}
        except (OSError, ValueError, TypeError, AttributeError):
            self.state = {}

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": 1, "saved_at": time.time(),
                       "positions": self.state}, f, indent=1)
        os.replace(tmp, self.path)


def evaluate_exit(side: str, entry_price: float, price: float,
                  opened_ts: float, now: float, cfg: AlphaConfig,
                  tracker_state: dict) -> tuple[str | None, dict]:
    """Pure exit ladder for ONE position snapshot.

    Returns (reason|None, updated_tracker_state).  Priority (first match
    wins): hard stop -> take-profit -> trailing stop -> time stop.
    All thresholds are hand-tested at their EXACT boundaries in the suite.
    Shorts are supported symmetrically even though longs_only is default.
    """
    st = {"armed": bool(tracker_state.get("armed")),
          "hw": float(tracker_state.get("hw") or 0.0)}
    if entry_price <= 0 or price <= 0:
        return None, st
    sign = 1.0 if side == "long" else -1.0
    ret_pct = sign * (price / entry_price - 1.0) * 100.0
    stop, tp = cfg.stop_loss_pct, cfg.take_profit_pct
    arm, trail = cfg.trail_arm_pct, cfg.trail_pct

    if ret_pct <= -stop:
        return f"STOP-LOSS-{stop:g}PCT", st
    if ret_pct >= tp:
        return f"TAKE-PROFIT-{tp:g}PCT", st

    # trailing bookkeeping (arm at +arm%, trail trail% under high-water)
    if ret_pct >= arm:
        st["armed"] = True
    if sign > 0:
        st["hw"] = max(st["hw"], price)
    else:
        st["hw"] = min(st["hw"] if st["hw"] else price, price)
    if st["armed"]:
        if sign > 0 and st["hw"] > 0 and price <= st["hw"] * (1 - trail / 100):
            return f"TRAIL-STOP-{trail:g}PCT", st
        if sign < 0 and st["hw"] > 0 and price >= st["hw"] * (1 + trail / 100):
            return f"TRAIL-STOP-{trail:g}PCT", st

    age_h = (now - opened_ts) / 3600.0
    if cfg.time_stop_hours > 0 and age_h >= cfg.time_stop_hours \
            and abs(ret_pct) <= cfg.flat_band_pct:
        return f"TIME-STOP-{cfg.time_stop_hours:g}H", st
    return None, st


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------
class AlphaCopyEngine(CopyRuleEngine):
    """CopyRuleEngine + scoring/top-K + exit ladder + heat gate."""

    def __init__(self, rules: CopyRules, store: CopySignalStore | None = None,
                 cfg: AlphaConfig | None = None,
                 alpha_state_path: str | None = None):
        super().__init__(rules, store)
        self.cfg = cfg or AlphaConfig()
        self.cfg.renormalize_weights()
        if self.cfg.enabled and (
                self.cfg.top_k == 0 or
                self.cfg.top_k > self.rules.max_copies_per_cycle):
            # our K is the binding constraint; don't let the parent cap
            # silently under-cut it (0 = unlimited needs a huge parent cap
            # since parent treats 0 as ZERO copies)
            self.rules.max_copies_per_cycle = self.cfg.top_k or 10**6
        self.tracker = AlphaExitTracker(alpha_state_path)
        self.confluence: dict[int, set[str]] = {}
        self._marks: dict[str, tuple[float, str]] = {}   # sym -> (px,status)
        self.last_heat_source = "copycat_alpha"

    # ---------------------- book observation (per cycle) -------------------
    def observe_book(self, raw_book: dict | None,
                     positions: list) -> None:
        """Refresh confluence membership + freshest per-symbol Centaur
        marks (only priceStatus == 'available' yields a usable mark)."""
        self.confluence = extract_confluence_assets(raw_book)
        for p in positions:
            if not p.symbol() or p.current_price is None:
                continue
            prev = self._marks.get(p.symbol())
            if prev and _quoted_ts(prev[2]) > _quoted_ts(p.quoted_at):
                continue          # keep a strictly fresher quote; ties update
            self._marks[p.symbol()] = (float(p.current_price),
                                       p.price_status or "",
                                       p.quoted_at or "")

    def mark(self, symbol: str) -> tuple[float, str] | None:
        got = self._marks.get(symbol)
        return (got[0], got[1]) if got else None

    def _usable_marks(self) -> dict[str, float]:
        return {s: v[0] for s, v in self._marks.items()
                if v[1] == "available" and v[0] > 0}

    # ------------------------------- exits ---------------------------------
    def run_exits(self, broker, notifier=None, now: float | None = None,
                  marks: dict[str, float] | None = None) -> list:
        """Evaluate the ladder for EVERY open broker position each cycle.

        Conservative fills: we transact at Centaur currentPrice (the only
        public price), and ONLY for priceStatus=available symbols; stale
        quotes hold the position (logged), never trigger.
        """
        now = now if now is not None else time.time()
        usable = marks if marks is not None else self._usable_marks()
        decisions: list[ExitDecision] = []
        for pos in list(broker.positions.values()):
            side = "long" if pos.qty > 0 else "short"
            sign = 1.0 if pos.qty > 0 else -1.0
            px = usable.get(pos.symbol)
            if px is None:
                status = self._marks.get(pos.symbol, (0, "unknown"))[1]
                print(f"[COPYCAT-EXIT] HOLD asset={pos.symbol} "
                      f"price unavailable/stale (status={status})")
                continue
            reason, st = evaluate_exit(side, pos.entry_price, px,
                                       pos.opened_ts, now, self.cfg,
                                       self.tracker.get(pos.symbol))
            self.tracker.state[pos.symbol] = st
            if reason is None:
                continue
            fill = broker.order(pos.symbol, "sell" if side == "long" else
                                "buy", abs(pos.qty), px, ts=now)
            ret_pct = (sign if pos.qty > 0 else -sign) * \
                (px / pos.entry_price - 1.0) * 100.0
            dec = ExitDecision(pos.symbol, reason, px, pos.entry_price,
                               ret_pct, fill.qty,
                               note="assumed fill @ Centaur currentPrice; "
                                    "slippage logged vs realized later")
            self.tracker.clear(pos.symbol)      # clean slate for re-entry
            decisions.append(dec)
            line = dec.telegram_line()
            print(line)
            if notifier:
                notifier.send(line)
        if self.tracker.state:
            self.tracker.save()          # hw/arm survives daemon restarts
        return decisions

    # ------------------------------ entries --------------------------------
    def ranked_candidates(self, positions: list, equity: float,
                          now: float) -> list[tuple[float, object]]:
        """All filter-passing candidates, best-score first (deterministic
        tie-break: leader rank, then asset id)."""
        books: dict = {}
        for p in positions:
            books.setdefault(p.trader_id, []).append(p)
        scored = []
        for p in positions:
            ok, _why = self.passes_filters(p, equity, now=now)
            if not ok:
                continue
            scored.append((composite_score(p, self.confluence, now,
                                           self.cfg, leader_books=books), p))
        scored.sort(key=lambda t: (-t[0], (t[1].trader_rank or 9999),
                                   (t[1].asset_id or 0)))
        return scored

    def process(self, positions: list, broker, notifier=None,
                now: float | None = None,
                confluence_idx: dict | None = None) -> list:
        """Exits first, then heat gate, then top-K entry delegation.

        confluence_idx is accepted for core-API parity (the alpha scorer
        ranks its own confluence component); when supplied it also feeds
        the core engine's relaxed win-rate gate during entry delegation.
        """
        now = now if now is not None else time.time()
        exits = self.run_exits(broker, notifier=notifier, now=now)
        usable = self._usable_marks()
        equity = broker.equity(usable)
        heat_cap, source = resolve_heat_cap(self.cfg.portfolio_heat_cap)
        self.last_heat_source = source
        heat = portfolio_heat(broker, usable, equity)
        if self.cfg.enabled and heat >= heat_cap:
            print(f"[COPYCAT-ALPHA] heat gate: {heat:.3f} >= cap {heat_cap:.2f}"
                  f" (source={source}) — no new entries this cycle; exits "
                  f"still armed (eviction belongs to the optimizer)")
            return exits
        if self.cfg.enabled:
            scored = self.ranked_candidates(positions, equity, now)
            if self.cfg.top_k > 0:
                top = [p for _s, p in scored[:self.cfg.top_k]]
                if len(scored) > len(top):
                    print(f"[COPYCAT-ALPHA] top-K cut: {len(scored)} "
                          f"candidates -> {len(top)} copies "
                          f"(k={self.cfg.top_k})")
            else:
                top = [p for _s, p in scored]      # 0 = unlimited (legacy)
        else:
            top = list(positions)                  # disabled: legacy behavior
        entries = super().process(top, broker, notifier=notifier, now=now,
                                  confluence_idx=confluence_idx)
        return exits + entries


def _quoted_ts(iso: str | None) -> float:
    ts = parse_opened_at(iso)
    return ts if ts is not None else 0.0


def raw_book_of(client) -> dict | None:
    """Best-effort handle on the RAW leaders-book payload a CentaurClient
    cached (attribute name depends on the layer that added caching)."""
    for attr in ("last_raw_book", "_last_book_raw"):
        rb = getattr(client, attr, None)
        if isinstance(rb, dict):
            return rb
    return None


# --------------------------------------------------------------------------
# wiring
# --------------------------------------------------------------------------
def make_engine(rules: CopyRules, store_path: str | None = None,
                config_path: str | None = None,
                state_dir: str | None = None):
    """Build the engine run_copycat.py should use going forward.

    Enabled (default): AlphaCopyEngine over the SAME CopyRules/store.
    Disabled in config: the plain parent engine, byte-compatible behavior.
    """
    cfg = load_config(config_path)
    store = CopySignalStore(store_path, rules.dedup_ttl_sec) \
        if store_path else None
    if not cfg.enabled:
        return CopyRuleEngine(rules, store=store)
    alpha_state = os.path.join(state_dir or ".", "copycat_alpha.json") \
        if state_dir else None
    return AlphaCopyEngine(rules, store=store, cfg=cfg,
                           alpha_state_path=alpha_state)
