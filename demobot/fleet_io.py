"""fleet_io — READ-ONLY bridges from foreign/live state into the fleet.

FleetCommander owns its registered bots directly; the copycat daemon (P2,
run_copycat.py) is a SEPARATE live process whose JSON state files must
never be touched by anyone else.  fleet_io therefore:

  * PARSES state/copycat_broker.json (a PaperBroker dump written by the
    daemon) into a view-only member snapshot — equity = cash + positions
    marked at their entry price unless live marks are supplied;
  * NEVER writes, renames, locks or otherwise disturbs any copycat_* /
    copy_state file (read-only file handles only);
  * discovers the fleet's own bot state files (carry_*.json, grid_*.json)
    and rebuilds live bot objects for the commander;
  * exposes copycat_provider() for FleetCommander.register_external().
"""
import glob
import json
import os

from demobot.carry_bot import CarryBot
from demobot.grid import GridBot

COPYCAT_BROKER_FILE = "copycat_broker.json"


def load_copycat_equity(state_dir: str,
                        marks: dict[str, float] | None = None) -> dict | None:
    """Snapshot of the copycat daemon's paper broker — VIEW-ONLY.

    Returns None when the file is missing/unreadable/corrupt (the fleet
    must keep operating even if the neighbour daemon is mid-write).
    """
    path = os.path.join(state_dir, COPYCAT_BROKER_FILE)
    try:
        with open(path, "r", encoding="utf-8") as fh:   # read-only, always
            raw = json.load(fh)
    except (OSError, ValueError):
        return None
    cash = float(raw.get("cash", 0.0))
    positions: dict[str, float] = {}
    market = 0.0
    for sym, p in (raw.get("positions") or {}).items():
        try:
            qty = float(p.get("qty", 0.0))
            entry = float(p.get("entry_price", 0.0))
        except (TypeError, ValueError):
            continue
        positions[sym] = qty
        market += qty * (marks or {}).get(sym, entry)
    return {
        "member": "copycat/tg",
        "family": "COPYCAT",
        "equity": cash + market,
        "realized_net": float(raw.get("realized_pnl", 0.0)),
        "state": "EXTERNAL-VIEW",
        "positions": positions,
        "view_only": True,
        "source": os.path.abspath(path),
    }


def copycat_provider(state_dir: str,
                     marks: dict[str, float] | None = None):
    """Zero-arg provider closure for FleetCommander.register_external."""
    return lambda: load_copycat_equity(state_dir, marks)


def _pair_of(path: str, prefix: str) -> str | None:
    base = os.path.basename(path)
    if not base.startswith(prefix) or not base.endswith(".json"):
        return None
    sym = base[len(prefix):-len(".json")]
    return sym or None


def load_carry_states(state_dir: str) -> dict[str, CarryBot]:
    """Rebuild every persisted carry bot from state/carry_<PAIR>.json."""
    bots = {}
    for path in sorted(glob.glob(os.path.join(state_dir, "carry_*.json"))):
        pair = _pair_of(path, "carry_")
        if pair:
            bots[f"carry/{pair.lower()}"] = CarryBot.load(pair,
                                                          state_dir=state_dir)
    return bots


def load_grid_states(state_dir: str) -> dict[str, GridBot]:
    """Rebuild every persisted grid bot from state/grid_<SYMBOL>.json."""
    bots = {}
    for path in sorted(glob.glob(os.path.join(state_dir, "grid_*.json"))):
        sym = _pair_of(path, "grid_")
        if sym and not sym.endswith(".bak"):
            bots[f"grid/{sym}"] = GridBot.load(sym, state_dir=state_dir)
    return bots


def fleet_registry(state_dir: str) -> tuple[dict[str, object], float]:
    """(registry, fleet start equity) from the bot state directory.

    Start equity = every bot's capital envelope + the copycat daemon's
    starting_cash (the historical fleet baseline for DD accounting).
    """
    registry: dict[str, object] = {}
    start = 0.0
    for mid, bot in load_carry_states(state_dir).items():
        registry[mid] = bot
        start += getattr(bot, "capital", 0.0)
    for mid, bot in load_grid_states(state_dir).items():
        registry[mid] = bot
        start += getattr(bot, "capital", 0.0)
    cc = load_copycat_equity(state_dir)
    if cc is None:
        # daemon not deployed? the envelope still counts toward the baseline
        raw_path = os.path.join(state_dir, COPYCAT_BROKER_FILE)
        if not os.path.exists(raw_path):
            pass                                        # baseline w/o daemon
    else:
        raw = json.load(open(cc["source"], encoding="utf-8"))
        start += float(raw.get("starting_cash", 0.0))
    return registry, start
