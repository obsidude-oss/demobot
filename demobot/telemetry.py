"""Telemetry — P4 skeleton: weekly JSON performance snapshots (P4 in
vault/ARCHITECTURE.md princ. 4: "perf_snapshot quotidien JSON").

write_snapshot(vault_perf_dir, payload) buckets payloads by ISO week
(computed from payload["ts"] via datetime.isocalendar, UTC) into
snap_YYYY-Www.json files.  Each file holds a JSON array — every call
APPENDS one payload.  Writes are atomic (tempfile in the same directory
+ os.replace) so a crash mid-write can never truncate the snapshot.
"""
import datetime
import json
import os
import tempfile


def parse_ts(ts) -> datetime.datetime:
    """Accept numeric epoch seconds or an ISO-8601 string -> aware UTC dt."""
    if isinstance(ts, (int, float)):
        return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
    dt = datetime.datetime.fromisoformat(str(ts))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def week_label(ts) -> str:
    """ISO week bucket name, e.g. '2026-W50' (2026 has a 53rd week)."""
    iso = parse_ts(ts).isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def write_snapshot(vault_perf_dir: str, payload: dict) -> str:
    if "ts" not in payload:
        raise KeyError("snapshot payload must carry 'ts'")
    os.makedirs(vault_perf_dir, exist_ok=True)
    path = os.path.join(vault_perf_dir, f"snap_{week_label(payload['ts'])}.json")
    entries = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            try:
                existing = json.load(fh)
            except (ValueError, OSError):
                existing = []              # corrupt file: start fresh array
            if isinstance(existing, list):
                entries = existing
    entries.append(payload)
    fd, tmp = tempfile.mkstemp(dir=vault_perf_dir, prefix=".snap_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)              # atomic swap-in
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path
