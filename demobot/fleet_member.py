"""Tiny standardized fleet-member interface (FleetCommander integration is
explicitly LATER — P4/P5; nothing imports this at runtime yet).

Contract per vault/ARCHITECTURE.md principle 4 ("télémétrie uniforme"):
every bot in the swarm exposes the same three probes so the commander can
aggregate equity and enforce per-family kill-switches without knowing each
strategy's internals.

Usage (future, when integrating)::

    class CarryBot(FleetMemberMixin):        # simply inherit + override
        ...
"""


class FleetMemberMixin:
    """Drop-in interface mixin. All three probes must never raise: a broken
    member reports, it does not take the commander down."""

    #: stable identifier used by the registry / ledger (override per class)
    member_id: str = ""

    def name(self) -> str:
        """Canonical member name: explicit id, else class name."""
        return self.member_id or type(self).__name__

    def equity_snapshot(self) -> dict:
        """Point-in-time equity + headline counters (JSON-safe primitives
        only — this lands in the commander's aggregated daily snapshot)."""
        return {
            "member": self.name(),
            "equity": float(getattr(self, "capital", 0.0) or 0.0),
            "realized_net": float(getattr(self, "realized_net_total", 0.0)
                                  or 0.0),
            "state": str(getattr(self, "state", "unknown")),
        }

    def kill_switch_check(self) -> tuple:
        """(alive: bool, reason: str). Default: alive with empty reason;
        families override with their specific trigger (regime flip, range
        break, funding flip)."""
        return True, ""
