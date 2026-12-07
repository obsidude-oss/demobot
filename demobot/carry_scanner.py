"""P2 CARRY-HARVESTER — funding-carry opportunity scanner (public, keyless).

Delta-neutral carry = spot long + perp short on the same pair; revenue is the
perpetual funding rate paid by longs to shorts every 8h. This module ranks the
Binance USD-M futures universe by annualized funding (paper research only,
see scripts/carry_scan.py for the live sweep and the README Carry section for
the honest caveats: funding compression to ~5-12%/yr net, flip risk, basis
risk at unwind, ADL cascades, thin capacity).

Endpoints (all keyless):
    GET https://fapi.binance.com/fapi/v1/premiumIndex  # funding + mark
    GET https://fapi.binance.com/fapi/v1/exchangeInfo  # contract list
Universe is PAGED via exchangeInfo (contractType/status filtering) and then
cross-checked against premiumIndex so we never rank a delisted or dated
(delivery) contract. Blocked access (HTTP 451 geo-restriction, 403) raises a
clear CarryScanError instead of a silent empty list.
"""
import time

import requests

from demobot.market_data import _get

FAPI = "https://fapi.binance.com"

#: funding settles every 8h -> 3 intervals/day * 365 days
INTERVALS_PER_YEAR = 3 * 365

#: quote-asset margins considered investable for a spot-perp pair
QUOTE_ASSETS = ("USDT", "USDC")

#: leveraged-token style stems removed BEFORE quote-suffix stripping
LEV_STEMS = ("UP", "DOWN", "BULL", "BEAR")

BLOCKED_STATUS = {403, 451}


class CarryScanError(RuntimeError):
    """Binance futures sweep failed (geo-block / unreachable / bad payload)."""


def _strip_quote(symbol: str) -> str:
    for q in QUOTE_ASSETS:
        if symbol.endswith(q):
            return symbol[: -len(q)]
    return symbol


def is_tradeable_perp(symbol: str) -> bool:
    """True for ordinary perpetuals; False for leveraged tokens and exotic
    wraps (dated/delivery contracts like ``ETHUSDT_270326`` carry '_' and
    flip-style pairs end UP/DOWN/BULL/BEAR after the quote is stripped)."""
    if not isinstance(symbol, str) or not symbol:
        return False
    if "_" in symbol:                       # ETHUSDT_270326, BTCUSDT_240329…
        return False
    stem = _strip_quote(symbol).upper()
    if not stem:
        return False
    return not stem.endswith(LEV_STEMS)


def annualize_pct(rate_8h: float) -> float:
    """Annualized percent from a per-interval fractional funding rate
    (e.g. 0.0001 = 0.01%/8h -> 10.95%/yr)."""
    return float(rate_8h) * INTERVALS_PER_YEAR * 100.0


class CarOpportunity:
    """Ranked funding-carry candidate.

    ``funding_8h_annualized_pct`` is the ANNUALIZED percent implied by the
    last 8h funding payment; ``rate_8h_pct`` keeps the raw per-interval
    percent (what CarryBot.accrue() consumes). ``basis_pct`` is the perp
    mark vs oracle index spread in percent (positive = perp premium).
    """

    __slots__ = ("pair", "funding_8h_annualized_pct", "mark", "basis_pct",
                 "capacity_note", "rate_8h_pct")

    def __init__(self, pair, funding_8h_annualized_pct, mark, basis_pct,
                 capacity_note="", rate_8h_pct=0.0):
        self.pair = pair
        self.funding_8h_annualized_pct = float(funding_8h_annualized_pct)
        self.mark = float(mark)
        self.basis_pct = float(basis_pct)
        self.capacity_note = capacity_note
        self.rate_8h_pct = float(rate_8h_pct)

    def as_dict(self) -> dict:
        return {"pair": self.pair,
                "funding_8h_annualized_pct":
                    round(self.funding_8h_annualized_pct, 4),
                "rate_8h_pct": round(self.rate_8h_pct, 6),
                "mark": self.mark,
                "basis_pct": round(self.basis_pct, 4),
                "capacity_note": self.capacity_note}

    def __eq__(self, other) -> bool:
        if not isinstance(other, CarOpportunity):
            return NotImplemented
        return self.as_dict() == other.as_dict()

    def __hash__(self) -> int:
        return hash(self.as_dict()["pair"])

    def __repr__(self) -> str:                 # pragma: no cover
        return (f"CarOpportunity({self.pair!r}, "
                f"{self.funding_8h_annualized_pct:.2f}%/yr)")

    def row(self) -> tuple:
        """(pair, annualized %, 8h %, mark, basis %) — table-print friendly."""
        return (self.pair, self.funding_8h_annualized_pct,
                self.rate_8h_pct, self.mark, self.basis_pct)


def _fa_get(path: str, params: dict | None = None, timeout: float = 15.0,
            attempts: int = 3):
    """GET on fapi.binance.com with re-used retry/backoff; converts blocked /
    unreachable responses into one informative CarryScanError."""
    url = FAPI + path
    try:
        return _get(url, params=params, timeout=timeout, attempts=attempts)
    except requests.HTTPError as e:
        code = getattr(getattr(e, "response", None), "status_code", None)
        if code in BLOCKED_STATUS or (
                code is None and any(str(s) in str(e)
                                     for s in BLOCKED_STATUS)):
            raise CarryScanError(
                f"Binance futures {path} BLOCKED (HTTP {code or '451'}): "
                f"geo-restricted or WAF-denied — carry sweep unavailable from "
                f"this network; try another egress or mirror domain") from e
        raise CarryScanError(f"Binance futures {path} HTTP error: {e}") from e
    except (requests.ConnectionError, requests.Timeout, OSError) as e:
        raise CarryScanError(
            f"Binance futures {path} unreachable ({type(e).__name__}: {e}) "
            f"— network down or DNS/firewall blocked") from e


def fetch_universe(fetch=None) -> list[dict]:
    """Paged contract list: TRADING PERPETUALs on investable quote assets."""
    fetch = fetch or _fa_get
    info = fetch("/fapi/v1/exchangeInfo")
    syms = info.get("symbols", []) if isinstance(info, dict) else []
    out = []
    for s in syms:
        try:
            if s.get("contractType") != "PERPETUAL":
                continue
            if s.get("status") != "TRADING":
                continue
            if s.get("quoteAsset") not in QUOTE_ASSETS:
                continue
            if not is_tradeable_perp(s["symbol"]):
                continue
            out.append({"symbol": s["symbol"],
                        "quote": s.get("quoteAsset"),
                        "onboard": s.get("onboardDate")})
        except (KeyError, TypeError, AttributeError):
            continue                            # junk row, never fatal
    return out


def fetch_premium_index(symbol: str | None = None, fetch=None) -> list[dict]:
    fetch = fetch or _fa_get
    params = {"symbol": symbol} if symbol else None
    data = fetch("/fapi/v1/premiumIndex", params)
    return data if isinstance(data, list) else ([data] if data else [])


def _opportunity(row: dict, meta: dict) -> CarOpportunity | None:
    try:
        sym = row["symbol"]
        rate = float(row["lastFundingRate"])
        mark = float(row["markPrice"])
        index = float(row["indexPrice"])
    except (KeyError, TypeError, ValueError):
        return None
    if index <= 0:
        return None
    basis = (mark / index - 1.0) * 100.0
    quote = meta.get("quote", "")
    note = (f"{quote}-margin perp | basis {basis:+.3f}% | paper capacity "
            f"estimate: no order-book fetched (spot+perp pair required)")
    return CarOpportunity(pair=sym,
                          funding_8h_annualized_pct=annualize_pct(rate),
                          mark=mark, basis_pct=basis,
                          capacity_note=note,
                          rate_8h_pct=rate * 100.0)


def scan_top(min_yield_pct: float = 8.0, limit: int = 10, fetch=None,
             rate_history=None) -> list[CarOpportunity]:
    """Rank the live perp universe by annualized funding, descending.

    Returns at most ``limit`` opportunities whose annualized funding clears
    ``min_yield_pct``. Raises CarryScanError when the venue is blocked.
    """
    meta = {u["symbol"]: u for u in fetch_universe(fetch)}
    opps: list[CarOpportunity] = []
    for row in fetch_premium_index(fetch=fetch):
        info = meta.get(row.get("symbol"))
        if info is None:
            continue                    # not a TRADING perpetual in universe
        opp = _opportunity(row, info)
        if opp is not None:
            opps.append(opp)
    opps.sort(key=lambda o: o.funding_8h_annualized_pct, reverse=True)
    return [o for o in opps
            if o.funding_8h_annualized_pct >= min_yield_pct][:limit]


def funding_history(symbol: str, limit: int = 21, fetch=None) -> list[dict]:
    """Recent settled funding payments (/fapi/v1/fundingRate) — used to judge
    whether a fat print is structural or a one-interval squeeze."""
    fetch = fetch or _fa_get
    return fetch("/fapi/v1/fundingRate",
                 {"symbol": symbol, "limit": limit})


def mean_rate_8h(history: list[dict]) -> float | None:
    """Mean settled funding rate (fraction/8h) over a fundingHistory payload."""
    vals = []
    for h in history or []:
        try:
            vals.append(float(h["fundingRate"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not vals:
        return None
    return sum(vals) / len(vals)


def projected_rate_8h(symbol: str, lookback: int = 9, fetch=None) -> float:
    """Smoothing projection of the NEXT interval: equal-weight blend of the
    last ``lookback`` settled payments (last point weighted double). Used by
    the exit rule (2 consecutive negative projections)."""
    fetch = fetch or _fa_get
    hist = funding_history(symbol, limit=max(lookback, 3), fetch=fetch)
    recent = [h for h in hist if isinstance(h, dict)][-lookback:]
    if not recent:
        live = fetch_premium_index(symbol, fetch=fetch)
        return float(live[0]["lastFundingRate"]) if live else 0.0
    ws = [1.0] * len(recent)
    ws[-1] = 2.0                                   # most recent doubled
    tot = sum(ws)
    acc = 0.0
    for w, h in zip(ws, recent):
        try:
            acc += w * float(h.get("fundingRate", 0.0))
        except (TypeError, ValueError):
            acc += w * 0.0
    return acc / tot


class _RateLimitBudget:                            # pragma: no cover
    """Politeness budget for sweeps that walk pairs one-by-one."""

    def __init__(self, min_gap: float = 0.12):
        self.min_gap = min_gap
        self._last = 0.0

    def wait(self):
        gap = time.monotonic() - self._last
        if gap < self.min_gap:
            time.sleep(self.min_gap - gap)
        self._last = time.monotonic()
