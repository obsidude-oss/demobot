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

import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import requests

DEFAULT_BASE = "https://api.centaur.io/v2"
ENV_VAR = "CENTAUR_API_KEY"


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
                 backoff_base: float = 0.8):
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

    # key never leaks: hide it in repr/str
    def __repr__(self) -> str:
        return (f"<CentaurClient base={self.base!r} key=<set> "
                f"retries={self.retries}>")

    __str__ = __repr__

    def _get(self, path: str, params: dict | None = None) -> dict:
        """One retried GET; on exhaustion raises RuntimeError (message
        carries status/URL only, never headers)."""
        url = f"{self.base}/{path.lstrip('/')}"
        last_err = "unknown"
        for attempt in range(self.retries):
            try:
                r = requests.get(url, params=params, timeout=self.timeout,
                                 headers={"x-api-key": self._api_key})
                if r.status_code >= 500 or r.status_code == 429:
                    last_err = f"HTTP {r.status_code}"
                else:
                    r.raise_for_status()
                    return r.json()
            except requests.RequestException as exc:
                # requests messages contain the URL, not our custom header
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < self.retries:
                delay = self.backoff_base * (2 ** attempt) + \
                    random.uniform(0, 0.25)
                time.sleep(delay)
        raise RuntimeError(f"Centaur GET {url} failed after "
                           f"{self.retries} attempts ({last_err})")

    # --------------------------- endpoints ---------------------------------
    def health(self) -> dict:
        """Cheap liveness probe. Prefers /health; falls back to /feed."""
        for path in ("/health", "/feed"):
            try:
                j = self._get(path, {"limit": 1} if path.endswith("feed")
                              else None)
            except (RuntimeError, ValueError):
                continue
            if isinstance(j, dict):
                self._health_path = path
                return {"ok": bool(j.get("success")),
                        "endpoint": path,
                        "raw_keys": sorted(k for k in j.keys())}
        return {"ok": False, "endpoint": None, "raw_keys": []}

    def leaders_book(self) -> dict:
        """Raw JSON dict of /signals/leaders-book (~60-80 KB)."""
        j = self._get("/signals/leaders-book")
        if not isinstance(j, dict):
            raise RuntimeError("leaders-book: non-object JSON")
        return j

    def feed(self, asset_ids: list[int] | None = None,
             limit: int = 50) -> dict:
        """Raw JSON dict of /feed, optionally filtered by asset ids."""
        params: dict = {"limit": str(limit)}
        if asset_ids:
            params["assetId"] = ",".join(str(a) for a in asset_ids)
        return self._get("/feed", params)

    def leader_positions(self) -> list[TraderPosition]:
        """Fetch + normalize in one call (what CopyCat polls)."""
        return normalize_leaders_book(self.leaders_book())

    # ----------------------- symbol enrichment -----------------------------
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
        seen, so the poll loop stays cheap.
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
                    name=row.get("name") or "")
            if pending:
                pending -= set(self._symbols)
                if not pending:
                    break
            if meta.get("hasMore") and meta.get("nextCursor"):
                cursor = meta["nextCursor"]
            else:
                break
        self._symbols_pages_fetch += 1
        return len(self._symbols)

    def enrich_symbols(self, positions: list[TraderPosition]) -> int:
        """Fill .asset_symbol in-place from cache; refresh once if needed."""
        missing = [p.asset_id for p in positions
                   if p.asset_id not in self._symbols]
        if missing and self._symbols_pages_fetch == 0:
            self.refresh_symbols(until_covered=set(missing))
        n = 0
        for p in positions:
            meta = self._symbols.get(p.asset_id)
            if meta and meta.symbol:
                p.asset_symbol = meta.symbol
                n += 1
        return n
