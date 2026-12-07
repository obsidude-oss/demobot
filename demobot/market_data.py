"""Public-market data fetchers (no API keys required).

Uses Binance public REST with retry/backoff; falls back to CoinGecko for
spot prices when Binance is unreachable.
"""
import itertools  # noqa: F401  (reserved for retry composition)
import time

import requests

BINANCE = "https://api.binance.com"
USER_AGENTS = {
    "User-Agent": "demobot/0.2 (+github.com/hermuncens/demobot)",
}


def _get(url: str, params: dict | None = None, timeout: float = 10.0,
         attempts: int = 4, base_sleep: float = 0.7):
    """GET with linear-ish backoff; raises the last error after exhaustion."""
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=timeout,
                             headers=USER_AGENTS)
            if r.status_code == 429:            # rate limited: back off harder
                time.sleep(base_sleep * (2 ** i) + 0.5)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout):
            if i == attempts - 1:
                raise
            time.sleep(base_sleep * (2 ** i))
    raise RuntimeError("unreachable")


def klines(symbol: str, interval: str = "1h", limit: int = 100) -> list[float]:
    """Return list of closing prices for a Binance symbol, e.g. 'BTCUSDT'."""
    data = _get(f"{BINANCE}/api/v3/klines",
                {"symbol": symbol, "interval": interval, "limit": limit})
    return [float(k[4]) for k in data]


def ticker_price(symbol: str) -> float:
    """Spot price; Binance first, CoinGecko fallback on total Binance failure."""
    try:
        data = _get(f"{BINANCE}/api/v3/ticker/price", {"symbol": symbol})
        return float(data["price"])
    except (requests.RequestException, KeyError, ValueError):
        return coingecko_spot(symbol)


COINGECKO_IDS = {"BTCUSDT": "bitcoin", "ETHUSDT": "ethereum",
                 "SOLUSDT": "solana", "XRPUSDT": "ripple",
                 "ADAUSDT": "cardano", "DOGEUSDT": "dogecoin"}


def coingecko_spot(symbol: str) -> float:
    cg_id = COINGECKO_IDS.get(symbol.upper())
    if not cg_id:
        raise ValueError(f"no CoinGecko fallback mapping for {symbol}")
    data = coingecko_simple(cg_id, "usd")
    return float(data[cg_id]["usd"])


def coingecko_simple(ids: str, vs: str = "usd") -> dict:
    return _get("https://api.coingecko.com/api/v3/simple/price",
                {"ids": ids, "vs_currencies": vs})


def eur_usd() -> float:
    """ECB reference USD/EUR rate via Frankfurter."""
    data = _get("https://api.frankfurter.app/latest", {"from": "EUR", "to": "USD"})
    return float(data["rates"]["USD"])
