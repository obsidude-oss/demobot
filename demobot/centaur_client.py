"""CentaurClient — thin, defensive HTTP client for the Centaur v2 API.

Endpoints used (validated live 2026-12, see README “CopyCat TG”):
  GET /signals/leaders-book  -> {success, requestId,
       data:{calculationAt, coverage{}, parameters{}, portfolios[], confluence[]}}
  GET /feed?limit=N          -> {success, requestId, data:{results[], meta{}}}
  GET /assets?page=&cursor=  -> {success, requestId, data:{results[], meta{hasMore,nextCursor}}}

Auth: header ``x-api-key``.  The key is resolved from env CENTAUR_API_KEY or
parsed from <repo>/../secrets/centaur.env (outside the repo, gitignored
neighbour file, format ``KEY=value`` lines).  The key is NEVER logged,
printed, or embedded in exceptions; __repr__ is overridden to prove it.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

DEFAULT_BASE = "https://api.centaur.io/v2"
ENV_VAR = "CENTAUR_API_KEY"
# id->symbol map barely changes (new listings only): 24h disk-cache TTL
DEFAULT_ASSETS_TTL_SEC = 24 * 3600
# liveness info decays slowly; probe at most this often (book fetch doubles
# as a connectivity proof every cycle regardless)
DEFAULT_HEALTH_TTL_SEC = 300.0
BOOK_UNCHANGED_SENTINEL = object()          # for 304 Not Modified bodies


def load_centaur_key(env_var: str = ENV_VAR,
                     key_file: str | None = None) -> str | None:
    """Resolve the API key WITHOUT exposing it: env first, then ../secrets.

    Raises RuntimeError naming only the locations tried, never the value.
    """
    val = (os.environ.get(env_var) or "").strip()
    if val:
        return val
    path = Path(key_file) if key_file else (
        Path(__file__).resolve().parents[2] / "secrets" / "centaur.env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(f"{env_var}="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return None


@dataclass
class TraderPosition:
    """One leader position, normalized defensively from the real payload.

    Real shape (live /signals/leaders-book):
      data.portfolios[] = {traderId:int, rank:int, medianReturnPercent:float,
                           evaluatedCount:int,
                           positions:[{positionId:int, assetId:int,
                                       direction:"long"|"short",
                                       openPrice:float, openedAt:str,
                                       currentPrice:float|null,
                                       currentQuoteAt:str|null,
                                       priceStatus:str,
                                       openReturnPercent:float|null}]}
    Win-rate is NOT exposed by the API; it is computed here as the share of
    the leader's priced book positions with a positive openReturnPercent.
    """
    trader_id: int | None = None
    trader_rank: int | None = None
    trader_name: str | None = None          # joined from /feed when available
    median_return_pct: float | None = None  # leader YTD-window stat
    evaluated_count: int | None = None
    win_rate: float | None = None           # computed, 0..1, or None
    asset_id: int | None = None
    asset_symbol: str | None = None         # joined from /assets when known
    side: str = ""                          # "long" | "short" (raw direction)
    entry_ref: int | None = None            # positionId — stable dedup anchor
    entry_price: float | None = None        # openPrice
    opened_at: str | None = None
    current_price: float | None = None
    quoted_at: str | None = None
    price_status: str | None = None
    return_pct: float | None = None         # openReturnPercent

    def dup_key(self) -> tuple:
        """Dedup identity: (trader, asset, side)."""
        return (self.trader_id, self.asset_id, self.side)

    def symbol(self) -> str:
        """Paper symbol for PaperBroker; falls back to ASSET<ID>."""
        sym = (self.asset_symbol or "").strip().upper()
        if not sym and self.asset_id is not None:
            sym = f"ASSET{self.asset_id}"
        return f"{sym}-PAPER" if sym else "UNKNOWN-PAPER"

    def tradable(self) -> bool:
        """True when the payload gives a usable current price."""
        return (self.current_price or 0) > 0 and \
            (self.price_status or "") == "available"


@dataclass
class AssetMeta:
    id: int
    symbol: str = ""
    name: str = ""
    # coarse exposure groups (ADDITIVE, used by copycat_alpha's anti-cluster
    # gate; real /assets rows carry assetClass like "equities"|"crypto" and
    # a finer resolvedAssetClass like "stocks"|"etf"|"coins")
    asset_class: str = ""
    resolved_asset_class: str = ""

    def cluster_label(self) -> str:
        return (self.resolved_asset_class or self.asset_class or
                "").strip().lower()


def _num(v, cast=float):
    """Best-effort numeric coercion (payload sends strings sometimes)."""
    try:
        if v is None or v == "":
            return None
        return cast(v)
    except (TypeError, ValueError):
        return None


def _pos_from_raw(raw: dict, portfolio: dict) -> TraderPosition:
    # ── leader-level stats (portfolio) ────────────────────────────────
    p_positions = portfolio.get("positions") or []
    rets = [_num(p.get("openReturnPercent")) for p in p_positions
            if _num(p.get("openReturnPercent")) is not None]
    win_rate = (sum(1 for r in rets if r > 0) / len(rets)) if rets else None
    # ── position-level fields, defensive .get chain ────────────────────
    return TraderPosition(
        trader_id=portfolio.get("traderId"),
        trader_rank=_num(portfolio.get("rank"), int),
        median_return_pct=_num(portfolio.get("medianReturnPercent")),
        evaluated_count=_num(portfolio.get("evaluatedCount"), int),
        win_rate=win_rate,
        asset_id=raw.get("assetId"),
        side=(raw.get("direction") or "").strip().lower(),
        entry_ref=raw.get("positionId"),
        entry_price=_num(raw.get("openPrice")),
        opened_at=raw.get("openedAt"),
        current_price=_num(raw.get("currentPrice")),
        quoted_at=raw.get("currentQuoteAt"),
        price_status=raw.get("priceStatus"),
        return_pct=_num(raw.get("openReturnPercent")),
    )


def normalize_leaders_book(payload: dict) -> list[TraderPosition]:
    """Flatten {success,data:{portfolios:[...]}} into TraderPosition list.

    Pure function over the payload — unit-testable offline.  Silently skips
    malformed portfolios/positions instead of crashing the poll loop.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return []
    out: list[TraderPosition] = []
    for pf in data.get("portfolios") or []:
        if not isinstance(pf, dict):
            continue
        for raw in pf.get("positions") or []:
            if not isinstance(raw, dict):
                continue
            tp = _pos_from_raw(raw, pf)
            if tp.asset_id is None or not tp.side:
                continue
            out.append(tp)
    return out


class CentaurClient:
    """GET-wrapper with retry/backoff around the Centaur v2 REST surface."""

    def __init__(self, api_key: str | None = None, base: str = DEFAULT_BASE,
                 timeout: float = 15.0, retries: int = 3,
                 backoff_base: float = 0.8,
                 assets_cache_path: str | None = None,
                 assets_ttl_sec: float = DEFAULT_ASSETS_TTL_SEC,
                 health_ttl_sec: float = DEFAULT_HEALTH_TTL_SEC):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.retries = max(1, retries)
        self.backoff_base = backoff_base
        self._api_key = api_key if api_key is not None \
            else load_centaur_key()
        if not self._api_key:
            raise RuntimeError(
                f"No Centaur API key: set {ENV_VAR} or create "
                "../secrets/centaur.env outside the repo")
        self._health_path = None      # memoized by health()
        self._symbols: dict[int, AssetMeta] = {}
        self._symbols_pages_fetch = 0
        # ---- perf: keep-alive connection pool (one TLS handshake total) ----
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=8)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.request_count = 0
        # ---- perf: leaders-book delta detection (hash / ETag) ----
        self._book_etag: str | None = None
        self._book_hash: str | None = None
        self._cached_positions: list[TraderPosition] | None = None
        self.last_book_changed: bool | None = None   # set by leaders_book()
        # ---- perf: disk cache for /assets symbol map ----
        self.assets_ttl_sec = assets_ttl_sec
        self.health_ttl_sec = health_ttl_sec
        self._assets_cache_path = assets_cache_path or (
            Path(__file__).resolve().parents[1] / "state"
            / "assets_symbol_cache.json")
        self.last_assets_source: str | None = None   # disk|memory|network
        self._feed_memo: dict | None = None          # {at, payload}

    # key never leaks: hide it in repr/str
    def __repr__(self) -> str:
        return (f"<CentaurClient base={self.base!r} key=<set> "
                f"retries={self.retries}>")

    __str__ = __repr__

    def _headers(self, extra: dict | None = None) -> dict:
        h = {"x-api-key": self._api_key}
        if extra:
            h.update(extra)
        return h

    def _session_get(self, path: str, params: dict | None = None,
                     extra_headers: dict | None = None):
        """Single GET over the pooled session; returns the raw Response.
        Never raises for HTTP status (caller inspects .status_code)."""
        url = f"{self.base}/{path.lstrip('/')}"
        self.request_count += 1
        return self.session.get(url, params=params, timeout=self.timeout,
                                headers=self._headers(extra_headers))

    def _get(self, path: str, params: dict | None = None,
             extra_headers: dict | None = None,
             accept_not_modified: bool = False):
        """One retried GET.  Returns parsed JSON, or BOOK_UNCHANGED_SENTINEL
        when the server answers 304 Not Modified (accept_not_modified=True).
        On exhaustion raises RuntimeError (message carries status/URL only,
        never headers)."""
        url = f"{self.base}/{path.lstrip('/')}"
        last_err = "unknown"
        for attempt in range(self.retries):
            try:
                r = self._session_get(path, params, extra_headers)
                if r.status_code == 304 and accept_not_modified:
                    return BOOK_UNCHANGED_SENTINEL
                if r.status_code >= 500 or r.status_code == 429:
                    # exponential backoff with jitter; honor Retry-After
                    ra = r.headers.get("Retry-After") if r.headers else None
                    try:
                        hint = float(ra) if ra else None
                    except (TypeError, ValueError):
                        hint = None
                    if hint is not None:
                        time.sleep(min(hint, 30.0) if attempt == 0
                                   else min(hint, 30.0))
                else:
                    r.raise_for_status()
                    etag = (r.headers or {}).get("ETag")
                    if etag:
                        self._resp_etag = etag
                    return r.json()
            except requests.RequestException as exc:
                # requests messages contain the URL, not our custom header
                last_err = f"{type(exc).__name__}: {exc}"
            else:
                last_err = f"HTTP {r.status_code}"
            if attempt + 1 < self.retries:
                delay = self.backoff_base * (2 ** attempt) + \
                    random.uniform(0, 0.25)
                time.sleep(delay)
        raise RuntimeError(f"Centaur GET {url} failed after "
                           f"{self.retries} attempts ({last_err})")

    # --------------------------- endpoints ---------------------------------
    def health(self, force: bool = False) -> dict:
        """Cached liveness probe (max one probe per health_ttl_sec window).

        Poll-loop callers treat a successful leaders-book fetch as implicit
        connectivity proof, so /health(/feed) round-trips drop to ~1 per TTL
        instead of every cycle."""
        now = time.monotonic()
        memo = getattr(self, "_health_memo", None)
        if not force and memo and (now - memo["at"]) < self.health_ttl_sec:
            return memo["result"]
        for path in ("/health", "/feed"):
            try:
                j = self._get(path, {"limit": 1} if path.endswith("feed")
                              else None)
            except (RuntimeError, ValueError):
                continue
            if isinstance(j, dict):
                self._health_path = path
                result = {"ok": bool(j.get("success")),
                          "endpoint": path,
                          "cached": False,
                          "raw_keys": sorted(k for k in j.keys())}
                self._health_memo = {"at": now, "result": result}
                return result
        return {"ok": False, "endpoint": None, "cached": False, "raw_keys": []}

    @staticmethod
    def _body_hash(payload) -> str:
        try:
            if isinstance(payload, (bytes, str)):
                raw = payload
            else:
                raw = json.dumps(payload, sort_keys=True,
                                 separators=(",", ":"))
            return hashlib.sha256(raw.encode("utf-8")
                                  if isinstance(raw, str) else raw).hexdigest()
        except (TypeError, ValueError):
            return ""

    def leaders_book(self, delta: bool = True) -> dict:
        """Raw JSON dict of /signals/leaders-book (~60-80 KB).

        delta=True: when the upstream calculationAt/body is byte-identical to
        the previous fetch (body sha256, upgraded to ETag If-None-Match once
        the server advertises one), the previously-parsed payload is returned
        and normalization + enrichment + downstream judging are skippable —
        detectable via ``last_book_changed``.
        """
        if delta and self._book_etag:
            j = self._get("/signals/leaders-book",
                          extra_headers={"If-None-Match": self._book_etag},
                          accept_not_modified=True)
            if j is BOOK_UNCHANGED_SENTINEL:
                self.last_book_changed = False
                return self._last_book_raw                # type: ignore[attr-defined]
        elif delta and self._book_hash and self._cached_positions:
            # ETag not advertised by server: fall back to body-hash compare;
            # here we MUST re-download to learn the new body.
            pass
        j = self._get("/signals/leaders-book")
        if not isinstance(j, dict):
            raise RuntimeError("leaders-book: non-object JSON")
        self._last_book_raw = j
        h = self._body_hash(j)
        self.last_book_changed = (h != self._book_hash)
        self._book_hash = h
        etag = getattr(self, "_resp_etag", None)
        if etag:
            self._book_etag = etag
        return j

    def last_raw_book(self) -> dict | None:
        """Most recent raw leaders-book payload (for confluence parsing)."""
        return getattr(self, "_last_book_raw", None)

    def feed(self, asset_ids: list[int] | None = None,
             limit: int = 50) -> dict:
        """Raw JSON dict of /feed, optionally filtered by asset ids."""
        params: dict = {"limit": str(limit)}
        if asset_ids:
            params["assetId"] = ",".join(str(a) for a in asset_ids)
        return self._get("/feed", params)

    def feed_cached(self, limit: int = 50,
                    ttl_sec: float = 360.0) -> tuple[dict, bool]:
        """/feed payload memoized per ttl window (the endpoint is slow).

        Returns (payload, fetched_now).  /feed costs seconds per call while
        close events are low-frequency; ttl (default 6min) deliberately
        exceeds the daemon's default 300s poll interval so at most every
        other cycle pays the feed latency.  The close-event dedup store
        guarantees exactly-once exits regardless of staleness.
        """
        now = time.monotonic()
        if self._feed_memo and (now - self._feed_memo["at"]) < ttl_sec:
            return self._feed_memo["payload"], False
        payload = self.feed(limit=limit)
        self._feed_memo = {"at": now, "payload": payload}
        return payload, True

    def leader_positions(self, delta: bool = True) -> list[TraderPosition]:
        """Fetch + normalize in one call (what CopyCat polls).

        delta=True: on a byte-identical leaders-book (see leaders_book()), the
        previously normalized position list is returned as-is — skipping
        normalize + enrichment windows.  ``last_book_changed`` tells callers
        whether fresh normalization happened this call.
        """
        j = self.leaders_book(delta=delta)
        if j is self._last_book_raw and self.last_book_changed is False \
                and self._cached_positions is not None:
            return self._cached_positions
        positions = normalize_leaders_book(j)
        self._cached_positions = positions
        return positions

    # ----------------------- symbol enrichment -----------------------------
    def _load_assets_disk(self) -> int:
        """Hydrate the in-memory symbol map from the disk cache when fresh.

        Returns count loaded; sets last_assets_source='disk'.  Corrupt/stale
        files are ignored (they are a cache, never source of truth).
        """
        path = self._assets_cache_path
        try:
            with open(path) as f:
                raw = json.load(f)
            saved_at = float(raw["saved_at"])
            if time.time() - saved_at <= self.assets_ttl_sec and \
                    raw.get("version") == 1:
                n = 0
                for sid, meta in (raw.get("symbols") or {}).items():
                    try:
                        aid = int(sid)
                    except (TypeError, ValueError):
                        continue
                    self._symbols[aid] = AssetMeta(
                        id=aid, symbol=meta.get("symbol") or "",
                        name=meta.get("name") or "",
                        asset_class=meta.get("asset_class") or "",
                        resolved_asset_class=
                            meta.get("resolved_asset_class") or "")
                    n += 1
                if n:
                    self.last_assets_source = "disk"
                return n
        except (OSError, ValueError, TypeError, KeyError):
            return 0
        return 0

    def _save_assets_disk(self) -> None:
        """Atomic best-effort persist of the symbol map (never fatal)."""
        path = self._assets_cache_path
        try:
            os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
            tmp = f"{path}.tmp"
            payload = {"version": 1, "saved_at": time.time(),
                       "ttl_sec": self.assets_ttl_sec,
                       "symbols": {aid: {"symbol": m.symbol,
                                         "name": m.name,
                                         "asset_class": m.asset_class,
                                         "resolved_asset_class":
                                             m.resolved_asset_class}
                                   for aid, m in self._symbols.items()}}
            with open(tmp, "w") as f:
                json.dump(payload, f, separators=(",", ":"))
            os.replace(tmp, path)
        except OSError:
            pass

    def _page_assets(self, cursor: str | None = None) -> tuple[list[dict],
                                                               dict]:
        params = {"limit": "50"}      # API rejects pageSize/page; limit<=50
        if cursor:
            params["cursor"] = cursor
        j = self._get("/assets", params)
        data = j.get("data") or {}
        return data.get("results") or [], data.get("meta") or {}

    def refresh_symbols(self, max_pages: int = 40,
                        until_covered: set | None = None) -> int:
        """Cache id -> symbol from the paginated /assets catalogue.

        Returns the new cache size.  Cursor-paginated (meta.nextCursor);
        stops after max_pages, or early once `until_covered` ids are all
        seen (lazy-symbol: only the pages covering *new* assetIds), so the
        poll loop stays cheap.
        """
        cursor: str | None = None
        pending = set(until_covered or ())
        for _ in range(max(1, max_pages)):
            rows, meta = self._page_assets(cursor)
            for row in rows:
                aid = row.get("id")
                if aid is None:
                    continue
                self._symbols[aid] = AssetMeta(
                    id=int(aid), symbol=row.get("symbol") or "",
                    name=row.get("name") or "",
                    asset_class=row.get("assetClass") or "",
                    resolved_asset_class=
                        row.get("resolvedAssetClass") or "")
            if pending:
                pending -= set(self._symbols)
                if not pending:
                    break
            if meta.get("hasMore") and meta.get("nextCursor"):
                cursor = meta["nextCursor"]
            else:
                break
        self._symbols_pages_fetch += 1
        self.last_assets_source = "network"
        self._save_assets_disk()
        return len(self._symbols)

    def enrich_symbols(self, positions: list[TraderPosition]) -> int:
        """Fill .asset_symbol in-place from cache; hydrate/refresh only for
        assetIds still unknown: 1st memory, then 24h disk cache, then the
        paginated network catalogue (early-stopped once the missing ids are
        covered)."""
        missing = {p.asset_id for p in positions
                   if p.asset_id not in self._symbols}
        if missing:
            if self._symbols_pages_fetch == 0 and \
                    self.last_assets_source != "disk":
                self._load_assets_disk()
            missing = {aid for aid in missing
                       if aid not in self._symbols}
            if missing:
                self.refresh_symbols(until_covered=missing)
        n = 0
        for p in positions:
            meta = self._symbols.get(p.asset_id)
            if meta and meta.symbol:
                p.asset_symbol = meta.symbol
                n += 1
        return n
