"""Public-market data fetchers (no API keys required).

Uses Binance public REST, falls back to CoinGecko for spot prices.
"""
import time
from urllib.request import urlopen
from urllib.error import URLError

import requests

BINANCE = "https://api.binance.com"


def _get(url: str, params: dict | None = None, timeout: float = 10.0):
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def klines(symbol: str, interval: str = "1h", limit: int = 100) -> list[float]:
    """Return list of closing prices for a Binance symbol, e.g. 'BTCUSDT'."""
    data = _get(f"{BINANCE}/api/v3/klines",
                {"symbol": symbol, "interval": interval, "limit": limit})
    return [float(k[4]) for k in data]


def ticker_price(symbol: str) -> float:
    data = _get(f"{BINANCE}/api/v3/ticker/price", {"symbol": symbol})
    return float(data["price"])


def coingecko_simple(ids: str, vs: str = "usd") -> dict:
    return _get("https://api.coingecko.com/api/v3/simple/price",
                {"ids": ids, "vs_currencies": vs})


def eur_usd() -> float:
    """ECB reference USD/EUR rate via Frankfurter."""
    data = _get("https://api.frankfurter.app/latest", {"from": "EUR", "to": "USD"})
    return float(data["rates"]["USD"])
