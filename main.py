#!/usr/bin/env python3
"""Kit entrypoint: `python3 -P -s main.py` inside a make.fun race kit.

Speaks agent-fun/bars-replay/v1 on stdin/stdout (demobot.bot_race.serve).
-P drops this directory from sys.path, so add it back explicitly and keep
everything importable from the repository root (standard library only).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from demobot.bot_race import serve  # noqa: E402

if __name__ == "__main__":
    sys.exit(serve())
