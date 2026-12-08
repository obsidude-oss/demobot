#!/usr/bin/env python
"""VAULT AUDIT — integrity gates over the valley vault + tracked repo.

Five checks (each independently PASS/FAIL, exit non-zero on ANY violation):

  1. RESEARCH_LOG  — every `### R<n>` entry cites at least one http(s) link
                     (a research log entry without a verifiable source is
                     hearsay, not doctrine).
  2. BOT_REGISTRY  — every parsed `État` cell carries a LEGAL status
                     (RUNNING | PAUSED | RETIRED | PLANNED).
  3. TRADE_LEDGER  — the CSV parses and carries the canonical header.
  4. STATE vs REGISTRY — every demo-bot state file maps to a registered
                     bot (prefix ownership); unknown/orphan state is a
                     violation; caches/logs/backups are whitelisted.
  5. SECRETS       — no key-shaped material (pa_pk_live / sk_live markers,
                     `*_API_KEY=<very long value>`) inside GIT-TRACKED
                     repo files.  Secrets belong in /secrets or env.

NEVER reads /secrets contents beyond existence; the audit itself prints no
secret values even when it finds one (paths only).
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys

VAULT = "/root/trading-business/vault"
REPO = "/root/trading-business/demo-bot"

LEGAL_STATUS = {"RUNNING", "PAUSED", "RETIRED", "PLANNED"}
LEDGER_COLS = ["ts", "bot_id", "strategy", "symbol", "side", "qty", "price",
               "fee", "pnl_realized", "equity_after", "note"]

# state-file prefix -> owning bot id (vault/bots/BOT_REGISTRY.md)
STATE_OWNERS = [
    ("copycat_", "B-001"),
    ("copy_state", "B-001"),
    ("carry_", "B-003"),
    ("grid_", "B-004"),
    ("mr_", "B-002"),
]
STATE_ALLOW_FILES = {"daemon.log", "assets_symbol_cache.json"}
STATE_ALLOW_SUFFIX = (".bak", ".tmp", ".log")

SECRET_MARKERS = re.compile(r"pa_pk_live_[A-Za-z0-9]{10,}|sk_live_[A-Za-z0-9]{10,}")
SECRET_ASSIGN = re.compile(
    r"[A-Za-z0-9_]*(?:API_KEY|api_key|API_SECRET|api_secret)\s*[=:]\s*"
    r"[\"']?[A-Za-z0-9_\-+/=]{100,}")


class Finding:
    def __init__(self, check: str, ok: bool, detail: str):
        self.check, self.ok, self.detail = check, ok, detail


# -----------------------------------------------------------------------
# check 1: research log links
# -----------------------------------------------------------------------
def check_research_links(path: str) -> Finding:
    if not os.path.exists(path):
        return Finding("research-links", False, f"missing file: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    sections = []
    current = None
    for line in text.splitlines():
        if line.startswith("### ") and re.match(r"### R\d", line):
            current = {"title": line.strip("# ").strip(), "links": 0}
            sections.append(current)
        elif current is not None and re.search(r"https?://", line):
            current["links"] += 1
    if not sections:
        return Finding("research-links", False, "no `### R<n>` entries found")
    bad = [s["title"] for s in sections if s["links"] < 1]
    detail = f"{len(sections)} entries checked"
    if bad:
        return Finding("research-links", False,
                       detail + "; entries WITHOUT http link: " + "; ".join(bad))
    return Finding("research-links", True, detail + "; all sourced")


# -----------------------------------------------------------------------
# check 2: registry statuses
# -----------------------------------------------------------------------
def parse_registry(path: str) -> tuple[list[dict], str | None]:
    if not os.path.exists(path):
        return [], f"missing file: {path}"
    rows = []
    status_col = None
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("|") and "État" in line:
                cells = [c.strip() for c in line.strip("|").split("|")]
                if "ID" in cells:               # the HEADER row
                    status_col = cells.index("État")
                continue
            if line.startswith("| B-") and status_col is not None:
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) > status_col:
                    raw = cells[status_col]
                    m = re.search(r"(RUNNING|PAUSED|RETIRED|PLANNED)", raw)
                    status = m.group(1) if m else f"<illegal:{raw}>"
                    rows.append({"id": cells[0], "raw": raw, "status": status})
    if status_col is None:
        return rows, "no `État` header column found"
    return rows, None


def check_registry(path: str) -> Finding:
    rows, err = parse_registry(path)
    if err:
        return Finding("registry-status", False, err)
    if not rows:
        return Finding("registry-status", False, "no `| B-<id>` rows parsed")
    bad = [f"{r['id']}={re.sub(r'[<>*]', '', r['raw'])}" for r in rows
           if r["status"] not in LEGAL_STATUS]
    if bad:
        return Finding("registry-status", False,
                       f"{len(rows)} rows; ILLEGAL statuses: " + ", ".join(bad))
    return Finding("registry-status", True,
                   f"{len(rows)} rows; statuses within "
                   + "/".join(sorted(LEGAL_STATUS)))


# -----------------------------------------------------------------------
# check 3: trade ledger parses
# -----------------------------------------------------------------------
def check_trade_ledger(path: str) -> Finding:
    if not os.path.exists(path):
        return Finding("trade-ledger", False, f"missing file: {path}")
    try:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            n = 0
            for _row in reader:
                n += 1
    except (OSError, csv.Error, StopIteration) as e:
        return Finding("trade-ledger", False, f"parse failure: {e}")
    missing = [c for c in LEDGER_COLS if c not in header]
    if missing:
        return Finding("trade-ledger", False,
                       f"header missing columns: {','.join(missing)}")
    return Finding("trade-ledger", True,
                   f"parsed {n} data rows, header complete")


# -----------------------------------------------------------------------
# check 4: state files vs registry
# -----------------------------------------------------------------------
def check_state_orphans(state_dir: str, registry_path: str) -> Finding:
    rows, _err = parse_registry(registry_path)
    ids = {r["id"] for r in rows}
    violations = []
    n_files = 0
    if not os.path.isdir(state_dir):
        return Finding("state-orphans", True, "no state dir (nothing deployed)")
    for name in sorted(os.listdir(state_dir)):
        if name in STATE_ALLOW_FILES or name.endswith(STATE_ALLOW_SUFFIX):
            continue
        path = os.path.join(state_dir, name)
        if not os.path.isfile(path):
            continue
        n_files += 1
        owner = None
        for prefix, bot_id in STATE_OWNERS:
            if name.startswith(prefix):
                owner = bot_id
                break
        if owner is None:
            violations.append(f"{name}: unmapped state file")
        elif owner not in ids:
            violations.append(f"{name}: owner {owner} not in registry")
    if violations:
        return Finding("state-orphans", False,
                       f"{n_files} tracked files; VIOLATIONS: " +
                       "; ".join(violations))
    return Finding("state-orphans", True,
                   f"{n_files} tracked files, all mapped to registered bots")


# -----------------------------------------------------------------------
# check 5: no secrets in tracked repo files
# -----------------------------------------------------------------------
def git_tracked_files(repo: str) -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=repo,
                             capture_output=True, text=True, timeout=30)
        return [l for l in out.stdout.splitlines() if l.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def check_secrets(repo: str) -> Finding:
    hits = []
    files = git_tracked_files(repo)
    if not files:
        return Finding("secrets", False, "git ls-files returned nothing "
                       "(is the repo initialised?)")
    for rel in files:
        path = os.path.join(repo, rel)
        if not os.path.isfile(path):
            continue
        try:
            blob = open(path, "rb").read()
            text = blob.decode("utf-8", errors="ignore")
        except OSError:
            continue
        if SECRET_MARKERS.search(text):
            hits.append(rel)
        else:
            m = SECRET_ASSIGN.search(text)
            if m:
                hits.append(rel)
    if hits:
        return Finding("secrets", False,
                       "key-pattern material in TRACKED files: "
                       + ", ".join(hits))
    return Finding("secrets", True, f"{len(files)} tracked files scanned")


CHECKS = ["research-links", "registry-status", "trade-ledger",
          "state-orphans", "secrets"]


def run_audit(vault: str = VAULT, repo: str = REPO) -> tuple[int, list[Finding]]:
    findings = [
        check_research_links(os.path.join(vault, "research",
                                          "RESEARCH_LOG.md")),
        check_registry(os.path.join(vault, "bots", "BOT_REGISTRY.md")),
        check_trade_ledger(os.path.join(vault, "trades", "TRADE_LEDGER.csv")),
        check_state_orphans(os.path.join(repo, "state"),
                            os.path.join(vault, "bots", "BOT_REGISTRY.md")),
        check_secrets(repo),
    ]
    rc = 0 if all(f.ok for f in findings) else 1
    return rc, findings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vault", default=VAULT)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--json", action="store_true",
                    help="machine-readable findings dump")
    args = ap.parse_args(argv)
    rc, findings = run_audit(args.vault, args.repo)
    if args.json:
        print(json.dumps([{  # findings only; never any matched secret TEXT
            "check": f.check, "ok": f.ok, "detail": f.detail}
            for f in findings], indent=1))
    for f in findings:
        print(f"[{'PASS' if f.ok else 'FAIL'}] {f.check}: {f.detail}")
    total = len(findings)
    ok = sum(1 for f in findings if f.ok)
    print(f"\nVAULT AUDIT: {'PASS' if rc == 0 else 'FAIL'} "
          f"({ok}/{total} checks green)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
