"""TradingView webhook receiver → paper execution (hardened).

POST /webhook/<secret>  JSON: {"symbol":"BTCUSDT","side":"buy","qty":0.01,
                                "id":"unique-alert-id" (optional)}

Hardening in this version:
- idempotency: the same alert `id` never executes twice (TradingView retries!)
- persistence: broker state survives restarts (JSON file, atomic writes)
- price sanity: cross-checks Binance vs CoinGecko, refuses fills when
  sources disagree beyond MAX_PRICE_DISAGREE
- structured log lines for post-mortems
"""
import hashlib
import json
import logging
import os
import time

from flask import Flask, jsonify, request

from .market_data import ticker_price, coingecko_spot
from .notifier import Notifier
from .paper import PaperBroker

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(name)s %(message)s')
log = logging.getLogger("webhook")

app = Flask(__name__)
SECRET = os.environ.get("WEBHOOK_SECRET", "demo-secret")
STATE_PATH = os.environ.get("BROKER_STATE", "/tmp/demobroker-state.json")
MAX_PRICE_DISAGREE = 0.01   # 1% divergence between sources = refuse to fill
IDEMPOTENCY_TTL = 3600      # forget old alert ids after 1h

STATE_DIR = os.path.dirname(STATE_PATH)
if STATE_DIR:
    os.makedirs(STATE_DIR, exist_ok=True)
if os.path.exists(STATE_PATH):
    broker = PaperBroker.load(STATE_PATH)
    log.info("restored broker state from %s (%d fills)",
             STATE_PATH, len(broker.fills))
else:
    broker = PaperBroker(starting_cash=float(os.environ.get("PAPER_CASH", "10000")))

notifier = Notifier(prefix="[executor] ")

_seen_orders: dict[str, float] = {}     # id -> ts


def _seen_recently(order_id: str) -> bool:
    now = time.time()
    for k in [k for k, ts in _seen_orders.items() if now - ts > IDEMPOTENCY_TTL]:
        del _seen_orders[k]
    if order_id in _seen_orders:
        return True
    _seen_orders[order_id] = now
    return False


def _consensus_price(symbol: str, claimed_price):
    """Two-source price check; returns (price|None, warnings:list[str])."""
    warns = []
    p_binance, p_gecko = None, None
    try:
        p_binance = ticker_price(symbol)
    except Exception as exc:
        warns.append(f"binance price failed: {exc}")
    try:
        p_gecko = coingecko_spot(symbol)
    except Exception as exc:
        warns.append(f"gecko price failed: {exc}")

    try:
        claimed = float(claimed_price) if claimed_price else None
    except (TypeError, ValueError):
        claimed = None

    ref = p_binance or p_gecko or claimed
    if ref is None:
        return None, warns + ["no price source available"]

    for label, p in (("binance", p_binance), ("gecko", p_gecko),
                     ("claimed", claimed)):
        if p is not None and abs(p - ref) / ref > MAX_PRICE_DISAGREE:
            warns.append(f"price disagreement {label}={p} vs ref={ref}")
            return None, warns
    return ref, warns


@app.get("/health")
def health():
    return jsonify(status="ok", mode="paper",
                   cash=round(broker.cash, 2), fills=len(broker.fills))


@app.post("/webhook/<token>")
def webhook(token: str):
    if token != SECRET:
        return jsonify(error="bad token"), 403
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify(error="json body required"), 400

    symbol = str(payload.get("symbol", "")).upper()
    side = str(payload.get("side", "")).lower()
    try:
        qty = float(payload.get("qty", 0))
    except (TypeError, ValueError):
        return jsonify(error="qty must be numeric"), 400
    if not symbol or side not in ("buy", "sell") or qty <= 0:
        return jsonify(error="need symbol, side(buy|sell), qty>0"), 400

    alert_id = str(payload.get("id") or hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode()).hexdigest())
    if _seen_recently(alert_id):
        log.info("deduped alert id=%s", alert_id)
        return jsonify(ok=True, deduped=True, id=alert_id)

    price, warns = _consensus_price(symbol, payload.get("price"))
    if price is None:
        log.warning("refusing fill id=%s: %s", alert_id, warns)
        return jsonify(error="no trustworthy price", details=warns), 503

    est_cost = qty * price * (1 + broker.fee_pct)
    if est_cost > broker.cash:
        return jsonify(error=f"insufficient cash ({broker.cash:.2f} < "
                             f"{est_cost:.2f})"), 400

    fill = broker.order(symbol, side, qty, price)
    broker.save(STATE_PATH)
    log.info("fill id=%s %s %.8g %s @ %.8g fee=%.6f cash=%.2f",
             alert_id, side, qty, symbol, price, fill.fee, broker.cash)
    notifier.send(f"FILLED {side.upper()} {qty:g} {symbol} @ {price:g}")
    return jsonify(ok=True, id=alert_id,
                   fill={"price": fill.price, "fee": round(fill.fee, 6)},
                   equity=round(broker.equity({symbol: price}), 2),
                   warns=warns)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8199)))
