"""P2 CARRY-HARVESTER — paper carry-position state machine.

Pair simulation: spot long + perp short (delta-neutral). Funding accrues to
the short leg every 8h interval; the four execution legs (spot buy, perp
sell, perp buy-back, spot sell) each pay ``LEG_BPS`` of notional, plus
``SLIPPAGE_BPS`` modeled per side. All paper, no live orders, capital capped
by fleet doctrine ($100/bot paper).

State machine: FLAT -> OPEN -> ROTATING -> (OPEN on the next pair) -> …

Exit triggers:
  * FUNDING-FLIP  : 2 consecutive negative PROJECTED 8h intervals
  * BASIS-WORSE   : perp premium collapsed by more than ``basis_worse_bps``
                    versus the basis captured at entry

Rotation honesty: moving pairs pays exit (4 legs) + entry (4 legs + slip);
the candidate must beat that bill over the assumed holding horizon.

State persists to ``state/carry_<PAIR>.json`` via atomic replace.
"""
import json
import os
import time
from pathlib import Path

from demobot.carry_scanner import QUOTE_ASSETS  # noqa: F401  (re-export)

LEG_BPS = 2.0
LEGS = 4
SLIPPAGE_BPS = 2.0

VALID_STATES = ("FLAT", "OPEN", "ROTATING")


class CarryStateError(RuntimeError):
    """Illegal state-machine transition."""


def _atomic_json(path: Path, payload: dict) -> None:
    """Write-then-replace: readers never see a torn file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)                       # atomic on POSIX


class CarryBot:
    """Paper carry position on one pair (spot-long + perp-short simulator)."""

    def __init__(self, pair: str, capital: float = 100.0,
                 leg_bps: float = LEG_BPS, legs: int = LEGS,
                 slippage_bps: float = SLIPPAGE_BPS,
                 state_dir: str = "state"):
        if capital <= 0:
            raise ValueError("capital must be positive")
        self.pair = pair.upper()
        self.capital = float(capital)
        self.leg_bps = float(leg_bps)
        self.legs = int(legs)
        self.slippage_bps = float(slippage_bps)
        self.state_dir = Path(state_dir)
        # --- mutable paper book ---
        self.state = "FLAT"
        self.unclaimed = 0.0            # accrued, not yet banked by close()
        self.accrued_total = 0.0        # lifetime funding collected
        self.realized_net_total = 0.0   # lifetime realized net (incl. costs)
        self.entry_cost = 0.0
        self.entry_basis_pct = None
        self.current_rate_8h_pct = 0.0  # last observed funded interval
        self.neg_streak = 0
        self.intervals_open = 0
        self.turns = []                 # realized close() dicts, lifetime
        self.updated_ts = None
        self.costs = {"leg_bps": self.leg_bps, "legs": self.legs,
                      "slippage_bps": self.slippage_bps}

    # ------------------------------------------------------- cost model --
    @property
    def entry_cost_bps(self) -> float:
        return self.legs * self.leg_bps + self.slippage_bps

    @property
    def exit_cost_bps(self) -> float:
        return self.legs * self.leg_bps + self.slippage_bps

    @property
    def legs_total_bps(self) -> float:
        """Entry leg bill: 4 legs x leg_bps + slippage."""
        return self.entry_cost_bps

    def _cash_cost(self, bps: float) -> float:
        return self.capital * bps / 10_000.0

    # ------------------------------------------------------ lifecycle ----
    def open(self, mark: float = 1.0, basis_pct: float = 0.0) -> dict:
        if self.state not in ("FLAT", "ROTATING"):
            raise CarryStateError(f"cannot open from {self.state}")
        self.state = "OPEN"
        self.entry_cost = self._cash_cost(self.entry_cost_bps)
        self.entry_basis_pct = float(basis_pct)
        self.neg_streak = 0
        self.intervals_open = 0
        self.updated_ts = time.time()
        self.save()
        return {"pair": self.pair, "action": "OPEN", "mark": float(mark),
                "basis_pct": float(basis_pct),
                "entry_cost": self.entry_cost,
                "entry_cost_bps": self.entry_cost_bps}

    def accrue(self, rate_8h_pct: float, eight_hours: float = 1.0) -> float:
        """Add funding for ``eight_hours`` elapsed intervals. Net carry income
        = capital * rate%/100 * intervals (linear; no compounding modeling)."""
        if self.state != "OPEN":
            raise CarryStateError("accrue requires state OPEN")
        amt = self.capital * float(rate_8h_pct) / 100.0 * float(eight_hours)
        self.unclaimed += amt
        self.accrued_total += amt
        self.current_rate_8h_pct = float(rate_8h_pct)
        self.intervals_open += int(eight_hours)
        self.updated_ts = time.time()
        return amt

    # -------------------------------------------------------- exit logic -
    def should_exit(self, current_proj_rate: float, neg_streak: int = 2,
                    basis_now_pct: float | None = None,
                    basis_worse_bps: float = 15.0) -> str | None:
        """Update the negative streak with this interval's PROJECTION and
        return an exit reason (truthy) or None (hold).

        FUNDING-FLIP: ``current_proj_rate`` negative for ``neg_streak``
        consecutive calls (a positive projection resets the streak).
        BASIS-WORSE: perp premium fell more than ``basis_worse_bps`` below
        the entry basis (unwind getting expensive for a short-perp book).
        """
        rate = float(current_proj_rate)
        self.current_rate_8h_pct = rate
        self.neg_streak = self.neg_streak + 1 if rate < 0 else 0
        if self.neg_streak >= neg_streak:
            return "FUNDING-FLIP"
        if (basis_now_pct is not None and self.entry_basis_pct is not None
                and self.entry_basis_pct - float(basis_now_pct)
                > basis_worse_bps):
            return "BASIS-WORSE"
        return None

    def close(self, mark: float = 1.0) -> dict:
        """Bank the unclaimed carry, pay the 4-leg exit, realize net."""
        if self.state != "OPEN":
            raise CarryStateError("close requires state OPEN")
        exit_cost = self._cash_cost(self.exit_cost_bps)
        realized = self.unclaimed - self.entry_cost - exit_cost
        self.realized_net_total += realized
        turn = {
            "pair": self.pair, "action": "CLOSE", "state": "ROTATING",
            "mark": float(mark),
            "intervals": self.intervals_open,
            "accrued_claimed": self.unclaimed,
            "entry_cost": self.entry_cost, "exit_cost": exit_cost,
            "realized_net": realized,
            "closed_ts": time.time(),
        }
        self.turns.append(turn)
        self.unclaimed = 0.0
        self.entry_cost = 0.0
        self.neg_streak = 0
        self.intervals_open = 0
        self.state = "ROTATING"          # ready to hop to the next pair
        self.updated_ts = time.time()
        self.save()
        return dict(turn)

    def reset_to_flat(self) -> None:
        """End-of-session / kill-switch helper: retire the pair entirely."""
        self.state = "FLAT"
        self.unclaimed = 0.0
        self.neg_streak = 0
        self.save()

    # ------------------------------------------------------ rotation -----
    def rotation_benefit(self, cand_rate_8h_pct: float,
                         intervals: int = 90) -> float:
        """Net USD benefit of hopping to ``cand`` over ``intervals`` 8h slots
        AFTER paying exit (4 legs) + entry (4 legs + slip). Negative means
        sit tight / stay flat."""
        gain = ((float(cand_rate_8h_pct) - self.current_rate_8h_pct)
                / 100.0 * self.capital * intervals)
        cost = self._cash_cost(self.exit_cost_bps + self.entry_cost_bps)
        return gain - cost

    def should_rotate(self, cand_rate_8h_pct: float,
                      intervals: int = 90) -> bool:
        """Rotate only when the incremental yield beats the whole round-trip
        cost bill — the gate that keeps churn from eating the carry."""
        return self.rotation_benefit(cand_rate_8h_pct, intervals) > 0.0

    # ---------------------------------------------------- persistence ----
    @property
    def state_path(self) -> Path:
        return self.state_dir / f"carry_{self.pair}.json"

    def to_dict(self) -> dict:
        return {"version": 1, "pair": self.pair, "capital": self.capital,
                "state": self.state,
                "unclaimed": self.unclaimed,
                "accrued_total": self.accrued_total,
                "realized_net_total": self.realized_net_total,
                "entry_cost": self.entry_cost,
                "entry_basis_pct": self.entry_basis_pct,
                "current_rate_8h_pct": self.current_rate_8h_pct,
                "neg_streak": self.neg_streak,
                "intervals_open": self.intervals_open,
                "turns": self.turns,
                "costs": self.costs,
                "updated_ts": self.updated_ts}

    def save(self) -> None:
        _atomic_json(self.state_path, self.to_dict())

    @classmethod
    def load(cls, pair: str, state_dir: str = "state") -> "CarryBot":
        path = Path(state_dir) / f"carry_{pair.upper()}.json"
        with open(path) as f:
            raw = json.load(f)
        costs = raw.get("costs", {})
        bot = cls(pair, capital=raw.get("capital", 100.0),
                  leg_bps=costs.get("leg_bps", LEG_BPS),
                  legs=costs.get("legs", LEGS),
                  slippage_bps=costs.get("slippage_bps", SLIPPAGE_BPS),
                  state_dir=state_dir)
        for k in ("state", "unclaimed", "accrued_total", "realized_net_total",
                  "entry_cost", "entry_basis_pct", "current_rate_8h_pct",
                  "neg_streak", "intervals_open", "turns", "updated_ts"):
            setattr(bot, k, raw[k])
        bot.costs = raw.get("costs", bot.costs)
        return bot

    # ------------------------------------------------------------ misc ---
    def summary(self) -> str:                        # pragma: no cover
        return (f"[{self.pair}] {self.state} cap=${self.capital:g} "
                f"unclaimed=${self.unclaimed:.4f} "
                f"net_life=${self.realized_net_total:+.4f} "
                f"turns={len(self.turns)}")
