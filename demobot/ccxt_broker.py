"""CcxtBroker — real-venue execution on exchange TESTNETS via ccxt.

Mirrors PaperBroker's surface so strategy/executer code doesn't change:

    broker = CcxtBroker()                       # binance spot testnet, keys from env
    fill  = broker.order("BTC/USDT", "buy", 0.001)
    print(broker.equity())
    print(broker.positions())

Security posture:
- API keys are read from the environment ONLY (CCXT_API_KEY / CCXT_API_SECRET),
  never logged, never written to disk, never accepted as literals in code.
- Orders are placed via ccxt's standard sandbox switch
  ``exchange.set_sandbox_mode(True)`` (binance spot testnet =
  testnet.binance.vision), so funds risked are house money.

Offline testing: every decision path (guards, fill shaping, balance/equity
math) is factored into pure helpers driven by a FakeExchange stub in
tests/run_all.py — the real ccxt client is optional at import time.
"""
from __future__ import annotations

import logging
import os
import time

try:
    import ccxt
    HAS_CCXT = True
except ImportError:          # pure-logic paths still importable/testable offline
    ccxt = None
    HAS_CCXT = False


log = logging.getLogger("ccxt_broker")

SIDES = ("buy", "sell")
FEE_PCT = 0.001              # testnet taker estimate; real fee read off the fill
_QUOTES = ("USDT", "USDC", "BUSD", "FDUSD", "USD", "BTC", "ETH", "BNB")


def to_ccxt_symbol(sym: str) -> str:
    """Normalize 'BTCUSDT' -> 'BTC/USDT'; pass through 'BTC/USDT' unchanged."""
    sym = str(sym).strip().upper()
    if "/" in sym:
        return sym
    for q in _QUOTES:
        if sym.endswith(q) and len(sym) > len(q):
            return sym[:-len(q)] + "/" + sym[-len(q):]
    return sym


def base_quote(symbol: str) -> tuple[str, str]:
    """'BTC/USDT' -> ('BTC','USDT'). Raises ValueError on junk."""
    parts = to_ccxt_symbol(symbol).split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"cannot split pair from {symbol!r}")
    return parts[0], parts[1]


def equity_from_balance(balance: dict, marks: dict[str, float],
                        quote: str = "USDT") -> float:
    """Pure balance math: quote balance + non-quote currency valued at marks.

    ``balance`` is a ccxt-style dict with 'total' {currency: amount}.
    Currencies without a mark and unequal to the quote are ignored (logged).
    """
    total = balance.get("total", {})
    eq = float(total.get(quote, 0.0))
    for cur, amt in total.items():
        if cur == quote or not amt:
            continue
        px = marks.get(cur) or marks.get(to_ccxt_symbol(cur + "/" + quote))
        if px is None:
            log.debug("equity: no mark for %s, excluded", cur)
            continue
        eq += float(amt) * float(px)
    return eq


def positions_from_balance(balance: dict,
                           quote: str = "USDT") -> dict[str, dict]:
    """Pure balance math: spot exposure map keyed by pair.

    Every held currency except the quote becomes
    ``{'symbol', 'free', 'used', 'qty'}`` (qty = free + used), ccxt-style.
    """
    free = balance.get("free", {})
    used = balance.get("used", {})
    out: dict[str, dict] = {}
    for cur, tot in balance.get("total", {}).items():
        if cur == quote or not tot:
            continue
        sym = to_ccxt_symbol(cur + "/" + quote)
        f = float(free.get(cur, 0.0))
        u = float(used.get(cur, 0.0))
        out[sym] = {"symbol": sym, "free": f, "used": u, "qty": f + u}
    return out


class CcxtBroker:
    """PaperBroker-compatible execution against a ccxt testnet.

    Parameters mirror PaperBroker usage; keys default to the environment so
    no secret ever appears in source control (see .env.example).
    """

    def __init__(self, exchange_name: str = "binance", testnet: bool = True,
                 api_key: str | None = None, api_secret: str | None = None,
                 exchange=None, fee_pct: float = FEE_PCT):
        # explicit constructor args beat env; env beats nothing. Neither is
        # ever stored/logged beyond passing them to the client object.
        self.api_key = api_key or os.environ.get("CCXT_API_KEY") or ""
        self.api_secret = api_secret or os.environ.get("CCXT_API_SECRET") or ""
        self.testnet = testnet
        self.fee_pct = fee_pct
        self.exchange_name = exchange_name
        if exchange is not None:                 # dependency injection (tests)
            self.ex = exchange
        else:
            self.ex = self.build_client()

    def build_client(self):
        if not HAS_CCXT:
            raise RuntimeError(
                "ccxt is not installed — pip install ccxt, or use PaperBroker")
        klass = getattr(ccxt, self.exchange_name)
        ex = klass({
            "apiKey": self.api_key,
            "secret": self.api_secret,
            "enableRateLimit": True,
        })
        if self.testnet and hasattr(ex, "set_sandbox_mode"):
            ex.set_sandbox_mode(True)            # ccxt's standard testnet switch
        return ex

    # ---------------------------------------------------------------- guards
    def check_order(self, symbol: str, side: str, qty: float,
                    price: float | None,
                    quote_free: float | None) -> str | None:
        """Pure guard evaluation; returns None when OK else a rejection reason.

        Same policy as webhook.py: sane symbol, side in buy|sell, qty>0 and
        estimated cost (incl. fee) must fit the available quote balance.
        """
        try:
            base_quote(symbol)
        except ValueError as exc:
            return str(exc)
        if side not in SIDES:
            return f"unsupported side {side!r}"
        if qty is None or qty <= 0:
            return "qty must be positive"
        if price is not None and price <= 0:
            return "price must be positive"
        if price is not None and quote_free is not None and \
                qty * price * (1 + self.fee_pct) > quote_free:
            return (f"order size > free quote balance "
                    f"({qty * price * (1 + self.fee_pct):.8g} > "
                    f"{quote_free:.8g})")
        return None

    # ------------------------------------------------------------- execution
    def order(self, symbol: str, side: str, qty: float,
              price: float | None = None) -> dict | None:
        """Place a testnet order; returns a Fill-like dict, None on rejection.

        Guards mirror webhook.py; a rejected order never reaches the venue.
        """
        reason = self.check_order(symbol, side, qty, None, None)
        if reason:
            log.warning("rejected order %s %s %s: %s", symbol, side, qty, reason)
            return None

        market = to_ccxt_symbol(symbol)
        _, quote = base_quote(symbol)

        try:
            balance = self.ex.fetch_balance()
        except Exception as exc:
            log.error("fetch_balance failed: %s", exc)
            return None
        quote_free = float((balance.get("free") or {}).get(quote, 0.0))

        if price is None:                        # market order: take live price
            try:
                price = float(self.ex.fetch_ticker(market)["last"])
            except Exception as exc:
                log.error("fetch_ticker(%s) failed: %s", market, exc)
                return None

        reason = self.check_order(symbol, side, qty, price, quote_free)
        if reason:
            log.warning("rejected order %s %s %s @ %s: %s",
                        symbol, side, qty, price, reason)
            return None

        try:
            o = self.ex.create_order(market, "market", side, qty)
        except Exception as exc:
            log.error("create_order failed: %s", exc)
            return None

        avg = o.get("average") or o.get("price") or price
        filled = float(o.get("filled") or qty)
        fee_amt = o.get("fee")
        fee = float(fee_amt["cost"]) if isinstance(fee_amt, dict) \
            and fee_amt.get("cost") is not None else abs(filled * avg) * self.fee_pct
        fill = {
            "ts": (o.get("timestamp") or int(time.time() * 1000)) / 1000.0,
            "symbol": market,
            "side": side,
            "qty": filled,
            "price": float(avg),
            "fee": fee,
            "order_id": o.get("id"),
            "status": o.get("status"),
            "testnet": self.testnet,
        }
        # no secrets in logs — symbols/amounts only
        log.info("TESTNET FILL %s %s %s @ %s fee=%s id=%s",
                 fill["side"], fill["qty"], fill["symbol"],
                 fill["price"], fill["fee"], fill["order_id"])
        return fill

    # ------------------------------------------------------------ accounting
    def equity(self, mark_prices: dict[str, float] | None = None) -> float:
        """Total account value in quote currency (free + used, priced at marks)."""
        balance = self.ex.fetch_balance()
        return equity_from_balance(balance, mark_prices or {}, quote="USDT")

    def positions(self) -> dict[str, dict]:
        """Spot exposure from fetch_balance/free+used (PaperBroker-style map)."""
        balance = self.ex.fetch_balance()
        return positions_from_balance(balance)
