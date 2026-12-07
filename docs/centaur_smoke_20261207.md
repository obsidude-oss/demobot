# Centaur API smoke test — 2026-12-07
Key stored OUTSIDE repo at ../secrets/centaur.env (chmod 600). Header: x-api-key.

| Endpoint | Status | Notes |
|---|---|---|
| GET /v2/feed (limit 3) | 200 | keys: success,data,requestId |
| GET /v2/signals/leaders-book | 200 | 78,952 chars payload; coverage 175/175 assets; calculationAt 2026-12-07T05:36Z |

Auth model: secret key, server-side only (never browser/NEXT_PUBLIC). Base: https://api.centaur.io/v2
Next: centaur_client.py ( leaders-book + feed readers ), CopyCat TG rule engine on PaperBroker.
