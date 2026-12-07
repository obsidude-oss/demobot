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
from demobot.volatility import (VolRegistry, are_correlated, vol_brackets)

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
    # --- volatility-normalized exits (overrides the ladder above ONLY for
    # assets with enough observed history in VolRegistry; everyone else
    # keeps the fixed ladder => legacy behavior unchanged) ---
    vol_stops_enabled: bool = True
    vol_stop_cap_pct: float = 8.0           # "-8%" leg of max(-1.5*ATR,-8%)
    vol_stop_floor_pct: float = 1.0         # noise guard: never tighter
    vol_atr_multiple: float = 1.5
    vol_tp_multiple: float = 2.0            # tp = 2x stop distance
    vol_arm_multiple: float = 1.0           # trail arms at +1x stop dist
    vol_trail_multiple: float = 0.5         # ...and trails 0.5x stop dist
    vol_min_price_points: int = 4
    # --- trade-quality gates (documented in copycat_alpha.toml) ---
    gate_max_position_age_hours: float = 72.0   # fresh conviction only
    gate_reject_unknown_age: bool = False       # openedAt unparseable ->
                                                # benefit of doubt (logged)
    anti_cluster_enabled: bool = True
    anti_cluster_max_same_day: int = 2          # incl. the new entry
    anti_cluster_same_day_window_h: float = 24.0
    anti_cluster_corr_threshold: float = 0.85   # return-series merge
    gate_fee_edge_fraction: float = 0.40        # RT cost < 40% of tp dist
    gate_spread_proxy_pct: float = 0.25         # half-spread assumption
    # --- fractional Kelly-lite sizing ---
    kelly_sizing_enabled: bool = True
    kelly_base_pct: float = 1.0
    kelly_min_pct: float = 0.5
    kelly_max_pct: float = 3.0
    kelly_vol_lo: float = 0.5               # inverse-vol multiplier bounds
    kelly_vol_hi: float = 2.0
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
    for section in ("selection", "exits", "risk", "alpha", "volatility",
                    "quality_gates", "sizing"):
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
        self.exits: list[dict] = []     # closed-trade audit trail (ADDITIVE
                                        # to the v1 schema; older readers of
                                        # this file only look at 'positions')
        self._load()

    def get(self, symbol: str) -> dict:
        return self.state.setdefault(symbol, {"armed": False, "hw": 0.0})

    def update_high_water(self, symbol: str, price: float) -> dict:
        st = self.get(symbol)
        st["hw"] = max(float(st.get("hw") or 0.0), float(price))
        return st

    def record_exit(self, symbol: str, ts: float, reason: str, price: float,
                    entry_price: float, ret_pct: float,
                    fill_assumed: bool = True) -> None:
        """Append one realized exit to the audit trail (profit-report v2
        consumes this for stop-effectiveness analytics)."""
        self.exits.append({
            "symbol": symbol, "ts": float(ts), "reason": reason,
            "price": float(price), "entry_price": float(entry_price),
            "ret_pct": float(ret_pct),
            "fill_assumed": bool(fill_assumed)})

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
            ex = raw.get("exits")
            if isinstance(ex, list):
                self.exits = [e for e in ex if isinstance(e, dict)]
        except (OSError, ValueError, TypeError, AttributeError):
            self.state = {}

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": 1, "saved_at": time.time(),
                       "positions": self.state,
                       "exits": self.exits[-200:]}, f, indent=1)
        os.replace(tmp, self.path)


def evaluate_exit(side: str, entry_price: float, price: float,
                  opened_ts: float, now: float, cfg: AlphaConfig,
                  tracker_state: dict, *,
                  stop_pct: float | None = None,
                  tp_pct: float | None = None,
                  arm_pct: float | None = None,
                  trail_pct: float | None = None) -> tuple[str | None, dict]:
    """Pure exit ladder for ONE position snapshot.

    Returns (reason|None, updated_tracker_state).  Priority (first match
    wins): hard stop -> take-profit -> trailing stop -> time stop.
    All thresholds are hand-tested at their EXACT boundaries in the suite.
    Shorts are supported symmetrically even though longs_only is default.

    The optional *_pct kwargs let the VOLATILITY-NORMALIZED brackets
    (demobot.volatility.vol_brackets) override the fixed ladder per asset;
    None (no vol data) keeps the compiled-in percentages — the legacy
    behavior every pre-volatility test asserts on.
    """
    st = {"armed": bool(tracker_state.get("armed")),
          "hw": float(tracker_state.get("hw") or 0.0)}
    if entry_price <= 0 or price <= 0:
        return None, st
    sign = 1.0 if side == "long" else -1.0
    ret_pct = sign * (price / entry_price - 1.0) * 100.0
    stop = float(cfg.stop_loss_pct if stop_pct is None else stop_pct)
    tp = float(cfg.take_profit_pct if tp_pct is None else tp_pct)
    arm = float(cfg.trail_arm_pct if arm_pct is None else arm_pct)
    trail = float(cfg.trail_pct if trail_pct is None else trail_pct)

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
    """CopyRuleEngine + scoring/top-K + exit ladder + heat gate.

    Upgraded (professional grade):
      * VOLATILITY-NORMALIZED exits via demobot.volatility (falls back to
        the fixed ladder while an asset's history is still thin);
      * TRADE-QUALITY GATES (freshness / anti-cluster / fee-aware edge)
        applied BEFORE the top-K cut so a gated-out candidate never eats a
        scarce copy slot;
      * FRACTIONAL KELLY-LITE sizing through the parent's size_pct_hook.
    """

    def __init__(self, rules: CopyRules, store: CopySignalStore | None = None,
                 cfg: AlphaConfig | None = None,
                 alpha_state_path: str | None = None,
                 vol_state_path: str | None = None):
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
        # ---- professional-grade additions (all additive/restart-safe) ----
        self.volreg = VolRegistry(vol_state_path,
                                  max_points=self.cfg.vol_min_price_points *
                                  60) if self.cfg.vol_stops_enabled \
            else None
        self._sym_asset: dict[str, int] = {}             # sym -> assetId
        self.asset_meta: dict[int, str] = {}             # assetId -> class
        self._deciles: dict[tuple, float] = {}           # cand -> 0..1
        self.size_pct_hook = self._kelly_size_pct \
            if self.cfg.kelly_sizing_enabled else None

    def set_asset_meta(self, mapping: dict) -> None:
        """Inject assetId -> coarse class (from Centaur /assets fields
        assetClass/resolvedAssetClass) for the anti-cluster gate.  Empty/
        missing classes degrade to the 'unknown' cluster (gate still works,
        just lumpier)."""
        out: dict[int, str] = {}
        for aid, label in (mapping or {}).items():
            try:
                key = int(aid)
            except (TypeError, ValueError):
                continue
            txt = str(label or "").strip().lower()
            out[key] = txt
        self.asset_meta = out

    # ---------------------- book observation (per cycle) -------------------
    def observe_book(self, raw_book: dict | None,
                     positions: list) -> None:
        """Refresh confluence membership + freshest per-symbol Centaur
        marks (only priceStatus == 'available' yields a usable mark).
        Also feeds the VolRegistry's per-asset price history and keeps the
        symbol->assetId map the gates/brackets need."""
        self.confluence = extract_confluence_assets(raw_book)
        now_ts = time.time()
        for p in positions:
            if not p.symbol() or p.current_price is None:
                continue
            if p.asset_id is not None:
                self._sym_asset[p.symbol()] = int(p.asset_id)
            if self.volreg is not None:
                self.volreg.observe(
                    p.asset_id, p.entry_price, p.current_price,
                    _quoted_ts(p.quoted_at) or now_ts, p.price_status)
            prev = self._marks.get(p.symbol())
            if prev and _quoted_ts(prev[2]) > _quoted_ts(p.quoted_at):
                continue          # keep a strictly fresher quote; ties update
            self._marks[p.symbol()] = (float(p.current_price),
                                       p.price_status or "",
                                       p.quoted_at or "")
        if self.volreg is not None and self.volreg.path:
            self.volreg.save()

    def mark(self, symbol: str) -> tuple[float, str] | None:
        got = self._marks.get(symbol)
        return (got[0], got[1]) if got else None

    def _usable_marks(self) -> dict[str, float]:
        return {s: v[0] for s, v in self._marks.items()
                if v[1] == "available" and v[0] > 0}

    # ------------------------------- exits ---------------------------------
    def dynamic_bracket(self, symbol: str) -> dict | None:
        """Volatility-normalized exit bracket for one paper symbol, or None
        when vol-stops are disabled / the asset lacks enough observed
        history (caller then uses the fixed ladder)."""
        if self.volreg is None:
            return None
        aid = self._sym_asset.get(symbol)
        if aid is None:
            return None
        got = self.volreg.atr_proxy_pct(
            aid, min_points=self.cfg.vol_min_price_points)
        if not got:
            return None
        return vol_brackets(
            got[0],
            stop_cap_pct=self.cfg.vol_stop_cap_pct,
            stop_floor_pct=self.cfg.vol_stop_floor_pct,
            atr_multiple=self.cfg.vol_atr_multiple,
            tp_multiple=self.cfg.vol_tp_multiple,
            arm_multiple=self.cfg.vol_arm_multiple,
            trail_multiple=self.cfg.vol_trail_multiple)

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
            brk = self.dynamic_bracket(pos.symbol)
            reason, st = evaluate_exit(
                side, pos.entry_price, px, pos.opened_ts, now, self.cfg,
                self.tracker.get(pos.symbol),
                stop_pct=None if brk is None else brk["stop_pct"],
                tp_pct=None if brk is None else brk["tp_pct"],
                arm_pct=None if brk is None else brk["arm_pct"],
                trail_pct=None if brk is None else brk["trail_pct"])
            self.tracker.state[pos.symbol] = st
            if reason is None:
                continue
            fill = broker.order(pos.symbol, "sell" if side == "long" else
                                "buy", abs(pos.qty), px, ts=now)
            ret_pct = (sign if pos.qty > 0 else -sign) * \
                (px / pos.entry_price - 1.0) * 100.0
            src = f"vol-ATR {brk['atr_pct']:.2f}%" if brk else "fixed ladder"
            dec = ExitDecision(pos.symbol, reason, px, pos.entry_price,
                               ret_pct, fill.qty,
                               note=f"bracket={src}; assumed fill @ Centaur "
                                    "currentPrice; slippage vs realized "
                                    "later")
            self.tracker.record_exit(pos.symbol, now, reason, px,
                                     pos.entry_price, ret_pct)
            self.tracker.clear(pos.symbol)      # clean slate for re-entry
            decisions.append(dec)
            line = dec.telegram_line()
            print(line)
            if notifier:
                notifier.send(line)
        if self.tracker.state:
            self.tracker.save()          # hw/arm survives daemon restarts
        return decisions

    # ------------------------ trade-quality gates --------------------------
    def cluster_of_asset(self, asset_id) -> str:
        """Coarse exposure cluster: Centaur /assets resolvedAssetClass when
        injected (set_asset_meta), else 'unknown' (all unlabeled assets are
        one conservative bucket)."""
        label = self.asset_meta.get(int(asset_id)) \
            if self._aid_ok(asset_id) else ""
        return label or "unknown"

    @staticmethod
    def _aid_ok(asset_id) -> bool:
        try:
            int(asset_id)
            return True
        except (TypeError, ValueError):
            return False

    def same_day_cluster_counts(self, broker, now: float) -> dict[str, int]:
        """Open paper positions grouped by cluster, aged <= the window."""
        win_h = self.cfg.anti_cluster_same_day_window_h
        counts: dict[str, int] = {}
        for sym, pos in broker.positions.items():
            if now - pos.opened_ts > win_h * 3600.0:
                continue
            counts[self.cluster_of_asset(self._sym_asset.get(sym))] = \
                counts.get(self.cluster_of_asset(self._sym_asset.get(sym)),
                           0) + 1
        return counts

    def cluster_pressure(self, asset_id, broker, now: float) -> int:
        """How many same-cluster (same class OR return-correlated) entries
        went live inside the window — the anti-cluster gate's denominator."""
        counts = self.same_day_cluster_counts(broker, now)
        my_cls = self.cluster_of_asset(asset_id)
        n = counts.get(my_cls, 0)
        thr = self.cfg.anti_cluster_corr_threshold
        if self.volreg is not None and thr < 1.0:
            mine = self.volreg.price_history(asset_id) \
                if self._aid_ok(asset_id) else []
            for sym in broker.positions:
                other = self._sym_asset.get(sym)
                if other is None or self.cluster_of_asset(other) == my_cls:
                    continue
                theirs = self.volreg.price_history(other)
                if are_correlated(mine, theirs, threshold=thr):
                    n += 1
        return n

    def quality_gates(self, pos, broker, now: float) -> tuple[bool, str]:
        """All three PRO-grade entry gates; (True, 'ok') = copyable.

        Order matters for explainability: freshness -> anti-cluster ->
        fee-aware edge floor.  Every rejection returns a printable reason.
        """
        # (a) freshness: priceStatus available AND leader openedAt < 72h —
        # follow fresh conviction, not stale bags carried at stale prices.
        if not pos.tradable():
            return False, (f"gate:freshness priceStatus="
                           f"{pos.price_status!r} not available")
        opened = parse_opened_at(pos.opened_at)
        age_h = None if opened is None else (now - opened) / 3600.0
        if age_h is None:
            if self.cfg.gate_reject_unknown_age:
                return False, "gate:freshness openedAt unparseable"
            print(f"[COPYCAT-GATE] note {pos.symbol()}: openedAt unknown — "
                  "age gate skipped (benefit of doubt)")
        elif age_h >= self.cfg.gate_max_position_age_hours:
            return False, (f"gate:freshness leader age {age_h:.1f}h >= "
                           f"{self.cfg.gate_max_position_age_hours:g}h "
                           "(stale bag)")
        # (b) anti-cluster: cap correlated same-day entries
        if self.cfg.anti_cluster_enabled and self._aid_ok(pos.asset_id):
            pressure = self.cluster_pressure(pos.asset_id, broker, now)
            if pressure + 1 > self.cfg.anti_cluster_max_same_day:
                return False, (f"gate:cluster '{self.cluster_of_asset(pos.asset_id)}"
                               f"' same-day entries {pressure} + this one > "
                               f"{self.cfg.anti_cluster_max_same_day}")
        # (c) fee-aware edge floor: estimated round-trip cost must be a
        # minority stake in the reward distance or the trade is churn.
        est, tp_dist = self.round_trip_cost_pct(pos, broker)
        if tp_dist > 0 and est >= self.cfg.gate_fee_edge_fraction * tp_dist:
            return False, (f"gate:fee-edge est RT cost {est:.3f}% >= "
                           f"{self.cfg.gate_fee_edge_fraction:.0%} of tp "
                           f"{tp_dist:.2f}%")
        return True, "ok"

    def round_trip_cost_pct(self, pos, broker) -> tuple[float, float]:
        """(estimated round-trip cost %, tp distance %) for one candidate.

        Cost = 2 legs of broker commission + spread proxy (half-spread;
        Centaur shows a mid-ish currentPrice, so we cross it twice).
        Reward distance = the tp bracket the position will actually be
        judged against (vol-normalized when history allows).
        """
        fee_pct = max(0.0, float(getattr(broker, "fee_pct", 0.0))) * 100.0
        est = 2.0 * fee_pct + max(0.0, self.cfg.gate_spread_proxy_pct)
        brk = self.dynamic_bracket(pos.symbol())
        tp_dist = self.cfg.take_profit_pct if brk is None else brk["tp_pct"]
        return est, float(tp_dist)

    # --------------------- fractional Kelly-lite sizing --------------------
    def _kelly_size_pct(self, pos, _cn: int | None = None) -> float:
        """size_pct = clamp(base * decile_mult * vol_mult, min, max).

        decile_mult = 0.5 + decile_fraction (score rank this cycle, 0..1)
        vol_mult    = clamp(reference_vol / asset_vol, lo, hi) — inverse-vol
                      targeting against the registry's median ATR proxy;
                      no vol data -> neutral 1.0.
        Portfolio-heat safety is enforced separately by the parent's heat
        governor (projected with the same pct), so size never sneaks past
        the heat cap.
        """
        cfg = self.cfg
        frac = self._deciles.get((pos.trader_id, pos.asset_id, pos.side),
                                 0.5)
        decile_mult = 0.5 + max(0.0, min(1.0, frac))
        vol_mult = 1.0
        if self.volreg is not None and self._aid_ok(pos.asset_id):
            got = self.volreg.atr_proxy_pct(
                pos.asset_id, min_points=cfg.vol_min_price_points)
            ref = self.volreg.reference_vol_pct(
                min_points=cfg.vol_min_price_points)
            if got and got[1] == "price_history" and ref and got[0] > 0:
                vol_mult = max(cfg.kelly_vol_lo,
                               min(cfg.kelly_vol_hi, ref / got[0]))
        raw = cfg.kelly_base_pct * decile_mult * vol_mult
        return max(cfg.kelly_min_pct, min(cfg.kelly_max_pct, raw))

    # ---------------------------- gate plumbing ----------------------------
    def _apply_quality_gates(self, scored, broker, now: float):
        """Filter the scored candidate list through the trade-quality
        gates BEFORE the top-K cut; rejections are logged once each."""
        kept = []
        for score, pos in scored:
            ok, why = self.quality_gates(pos, broker, now)
            if ok:
                kept.append((score, pos))
            else:
                print(f"[COPYCAT-GATE] skip trader={pos.trader_id} "
                      f"asset={pos.symbol()}: {why}")
        if len(kept) < len(scored):
            print(f"[COPYCAT-GATE] {len(scored) - len(kept)} of "
                  f"{len(scored)} candidates gated out; "
                  f"{len(kept)} remain for top-K ranking")
        return kept

    def _assign_deciles(self, scored) -> None:
        """Rank-held score percentile per candidate: best = 1.0, worst
        ->0.0 (single candidate = full confidence).  Consumed by the
        Kelly-lite sizing hook; recomputed every cycle."""
        self._deciles = {}
        n = len(scored)
        for i, (_score, pos) in enumerate(scored):
            frac = 1.0 if n <= 1 else 1.0 - i / (n - 1)
            self._deciles[(pos.trader_id, pos.asset_id, pos.side)] = frac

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
            scored = self._apply_quality_gates(scored, broker, now)
            self._assign_deciles(scored)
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
    vol_state = os.path.join(state_dir or ".", "copycat_vol.json") \
        if state_dir else None
    return AlphaCopyEngine(rules, store=store, cfg=cfg,
                           alpha_state_path=alpha_state,
                           vol_state_path=vol_state)
