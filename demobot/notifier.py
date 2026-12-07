"""Alerts: Telegram notifier with graceful console fallback (dry-run safe)."""
import html
import os
import requests

TELEGRAM_API = "https://api.telegram.org"


class Notifier:
    def __init__(self, token: str | None = None, chat_id: str | None = None,
                 prefix: str = ""):
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.environ.get("TELEGRAM_CHAT_ID")
        self.prefix = prefix
        self.dry_run = not (self.token and self.chat_id)

    def send(self, text: str) -> bool:
        msg = f"{self.prefix}{html.escape(text)}"
        if self.dry_run:
            print(f"[alert:dry] {text}")
            return False
        url = f"{TELEGRAM_API}/bot{self.token}/sendMessage"
        resp = requests.post(url, json={"chat_id": self.chat_id,
                                        "text": msg,
                                        "parse_mode": "HTML"},
                             timeout=10)
        resp.raise_for_status()
        return True
