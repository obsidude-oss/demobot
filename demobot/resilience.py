"""Resilience primitives for the CopyCat poll daemon.

CircuitBreaker — consecutive-failure breaker with one-time open alert:
after N consecutive cycle failures the daemon pauses polling for a cool-down
window (no requests, no spam), emits exactly ONE alert on open, then allows
a half-open probe cycle; success resets the counter.

guard_state_file / load_state_file — corruption guard around the daemon's
JSON state: atomic save writes the new file AND refreshes a peer `.bak`;
loading transparently falls back to the backup when the primary fails to
parse, quarantining the corrupted file for forensics instead of dying.

Rolling-restart safety: formats and signatures are additive only — existing
state files keep working, backups appear next to them.
"""
from __future__ import annotations

import json
import os
import shutil
import time

CIRCUIT_FAILURE_THRESHOLD = 5
CIRCUIT_COOLDOWN_SEC = 600.0
QUARANTINE_SUFFIX = ".corrupt"


class CircuitBreaker:
    """5 consecutive failures -> 10-min pause; alerts exactly once per open."""

    def __init__(self, threshold: int = CIRCUIT_FAILURE_THRESHOLD,
                 cooldown_sec: float = CIRCUIT_COOLDOWN_SEC):
        self.threshold = max(1, threshold)
        self.cooldown_sec = max(1.0, cooldown_sec)
        self.consecutive_failures = 0
        self.opened_at: float | None = None
        self.alerted = False
        self.total_opens = 0

    # -------------------------------------------------------------------
    @property
    def is_open(self) -> bool:
        return (self.opened_at is not None and
                self.consecutive_failures >= self.threshold)

    def can_run(self, now: float | None = None) -> bool:
        """False while cooling down after tripping."""
        if self.opened_at is None:
            return True
        now = now if now is not None else time.time()
        if now - self.opened_at >= self.cooldown_sec:
            # half-open: let one probe through; failure re-arms below
            return True
        return False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self, now: float | None = None) -> None:
        """Returns True when this failure TRIPPED the breaker (alert now)."""
        now = now if now is not None else time.time()
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.threshold:
            if self.opened_at is None:
                self.opened_at = now
                self.total_opens += 1
                self.alerted = False
                return True
            if now - self.opened_at >= self.cooldown_sec:
                # failed half-open probe: re-arm the pause; no duplicate
                # alert (the episode is already known to the operator)
                self.opened_at = now
        return False

    def take_alert(self) -> bool:
        """True exactly once per open episode (idempotent drain)."""
        if self.is_open and not self.alerted:
            self.alerted = True
            return True
        return False


def save_state_file(obj, path: str, backup: bool = True) -> None:
    """Atomic JSON save that keeps a one-generation .bak behind it.

    Sequence: existing primary -> path.bak (best effort), payload -> path.tmp
    -> os.replace to path.  Callers keep their format fields; nothing here
    interprets the payload.
    """
    payload = obj.to_dict() if hasattr(obj, "to_dict") else obj
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    if backup and os.path.exists(path):
        try:
            shutil.copy2(path, path + ".bak")
        except OSError:
            pass
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)
    if backup and not os.path.exists(path + ".bak"):
        # seed a recoverable snapshot even before any second generation
        try:
            shutil.copy2(path, path + ".bak")
        except OSError:
            pass


def load_state_file(path: str, loader=None, factory=None):
    """Parse `path`, transparently restoring `path.bak` on corruption.

    loader(dict) -> obj; factory() -> empty obj used when neither file
    parses or files are missing.  A primary that fails to parse is renamed
    to path.corrupt-<epoch> (quarantine) before the backup attempt so
    forensic insight survives and the daemon heals itself.
    """
    def _default_loader(d):
        if loader is not None:
            return loader(d)
        if factory is not None:
            obj = factory()
            if hasattr(obj, "__dict__"):
                obj.__dict__.update(d)
            return obj
        return d

    def _try(file_path):
        try:
            with open(file_path) as f:
                d = json.load(f)
            return _default_loader(d)
        except Exception:          # guard: any defect = corruption signal
            return None

    obj = _try(path)
    if obj is not None:
        return obj
    if os.path.exists(path):
        try:
            quarantine = (path + QUARANTINE_SUFFIX + "-"
                          + str(int(time.time())))
            shutil.move(path, quarantine)
            print(f"[state-guard] corrupted state quarantined: "
                  f"{path} -> {quarantine}")
        except OSError:
            pass
    obj = _try(path + ".bak")
    if obj is not None:
        print(f"[state-guard] restored state from backup: {path}.bak")
        return obj
    if os.path.exists(path) or os.path.exists(path + ".bak"):
        # only alarming when there WAS state to recover; a virgin path is
        # a normal first boot, not data loss
        print(f"[state-guard] no recoverable state for {path}; "
              "starting fresh")
    if factory is not None:
        return factory()
    return None
