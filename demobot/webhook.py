"""TradingView webhook receiver → paper (or live-testnet) execution.

POST /webhook/<secret>  with JSON: {"symbol":"BTCUSDT","side":"buy","qty":0.01}
Shared secret in path keeps casual scanners from placing trades.
Set EXECUTE_MODE=paper (default) or ccxt-testnet (TODO wiring example in README).
"""
import json
import os

from flask import Flask, jsonify, request

from .market_data import ticker_price
from .notifier import Notifier
from .paper import PaperBroker

app = Flask(__name__)
SECRET = os.environ.get("WEBHOOK_SECRET", "demo-secret")
broker = PaperBroker(starting_cash=float(os.environ.get("PAPER_CASH", "10000")))
notifier = Notifier(prefix="[executor] ")


@app.get("/health")
def health():
    return jsonify(status="ok", mode="paper")


@app.post("/webhook/<token>")
def webhook(token: str):
    if token != SECRET:
        return jsonify(error="bad token"), 403
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify(error="json body required"), 400

    symbol = str(payload.get("symbol", "")).upper()
    side = str(payload.get("side", "")).lower()
    qty = float(payload.get("qty", 0))
    if not symbol or side not in ("buy", "sell") or qty <= 0:
        return jsonify(error="need symbol, side(buy|sell), qty>0"), 400

    # Risk guard: reject orders bigger than remaining cash
    price = float(payload.get("price")) if payload.get("price") \
        else ticker_price(symbol)
    est_cost = qty * price * (1 + broker.fee_pct)
    if est_cost > broker.cash:
        return jsonify(error=f"insufficient cash ({broker.cash:.2f} < "
                             f"{est_cost:.2f})"), 400

    fill = broker.order(symbol, side, qty, price)
    notifier.send(f"FILLED {side.upper()} {qty:g} {symbol} @ {price:g}")
    return jsonify(ok=True,
                   fill={"price": fill.price, "fee": round(fill.fee, 6)},
                   equity=round(broker.equity({symbol: price}), 2))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8199)))
