"""FleetCommander — aggregated risk governance over the bot swarm (P1).

vault/ARCHITECTURE.md princ. 4/5 + success metric "DD agrégé < 3%":

  * aggregates member broker equities into fleet equity,
  * computes fleet drawdown vs the fleet starting equity,
  * FLEET_DD_KILL: when fleet equity drops BELOW 97% of start (dd >
    3%), every MR-family bot is disabled (enabled=False) and an alert
    payload is returned for the telemetry/Telegram layer.  Exactly-at
    -3% survives: the kill fires only strictly beyond the ceiling.
  * pause()/resume() let the commander rest bots individually or as a
    family without destroying their state.
"""
import time

FAMILY_MR = "MR"
FLEET_DD_KILL_PCT = 3.0          # constitutional ceiling (positive %)


def _member_equity(bot, mark_prices: dict[str, float]) -> float:
    broker = getattr(bot, "broker", None)
    if broker is not None and hasattr(broker, "equity"):
        return broker.equity(mark_prices)
    return bot.equity(mark_prices)          # duck-typed fallback


class FleetCommander:
    def __init__(self, registry: dict[str, object], fleet_start_equity: float,
                 dd_kill_pct: float = FLEET_DD_KILL_PCT):
        assert fleet_start_equity > 0
        self.registry = dict(registry)
        self.start_equity = fleet_start_equity
        self.dd_kill_pct = dd_kill_pct
        self._kill_latched = False            # one alert per kill episode

    # ---- aggregation ------------------------------------------------------
    def per_bot_equity(self, mark_prices: dict[str, float]) -> dict[str, float]:
        return {bid: _member_equity(bot, mark_prices)
                for bid, bot in self.registry.items()}

    def fleet_equity(self, mark_prices: dict[str, float]) -> float:
        return sum(self.per_bot_equity(mark_prices).values())

    def drawdown_pct(self, mark_prices: dict[str, float]) -> float:
        """Negative percent when underwater (e.g. -3.0 == exactly at ceiling)."""
        eq = self.fleet_equity(mark_prices)
        return (eq / self.start_equity - 1.0) * 100.0

    # ---- kill-switch ------------------------------------------------------
    def check_kill(self, mark_prices: dict[str, float],
                   ts: float | None = None) -> dict | None:
        """FLEET_DD_KILL: equity strictly below (100-dd)% of start."""
        eq = self.fleet_equity(mark_prices)
        dd = self.drawdown_pct(mark_prices)
        floor = self.start_equity * (1.0 - self.dd_kill_pct / 100.0)
        if eq >= floor:
            self._kill_latched = False
            return None
        disabled = [bid for bid, bot in self.registry.items()
                    if getattr(bot, "family", "") == FAMILY_MR
                    and getattr(bot, "enabled", False)]
        for bid in disabled:
            self.registry[bid].enabled = False
        payload = {
            "event": "FLEET_DD_KILL",
            "ts": ts if ts is not None else time.time(),
            "fleet_equity": eq,
            "start_equity": self.start_equity,
            "drawdown_pct": dd,
            "dd_kill_pct": self.dd_kill_pct,
            "disabled": disabled,
            "latched": self._kill_latched,
        }
        self._kill_latched = True
        return payload

    # ---- pause / resume ---------------------------------------------------
    def pause(self, bot_id: str | None = None) -> list[str]:
        targets = self._mr_targets(bot_id)
        for bid in targets:
            self.registry[bid].enabled = False
        return targets

    def resume(self, bot_id: str | None = None) -> list[str]:
        targets = self._mr_targets(bot_id)
        for bid in targets:
            self.registry[bid].enabled = True
        if not bot_id:
            self._kill_latched = False         # fresh episode for the family
        return targets

    def _mr_targets(self, bot_id: str | None) -> list[str]:
        if bot_id is not None:
            return [bot_id] if bot_id in self.registry else []
        return [bid for bid, bot in self.registry.items()
                if getattr(bot, "family", "") == FAMILY_MR]

    # ---- telemetry shape (consumed by demobot.telemetry) -------------------
    def snapshot(self, mark_prices: dict[str, float],
                 ts: float | None = None) -> dict:
        per_bot = self.per_bot_equity(mark_prices)
        eq = sum(per_bot.values())
        return {
            "ts": ts if ts is not None else time.time(),
            "fleet_equity": eq,
            "start_equity": self.start_equity,
            "per_bot": per_bot,
            "drawdown_pct": (eq / self.start_equity - 1.0) * 100.0,
            "kill_latched": self._kill_latched,
        }
