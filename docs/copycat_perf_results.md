# CopyCat TG — poll-cycle performance results (2026-12-07)

Methodology: `python scripts/copycat_perf.py --cycles 3` — real HTTPS against
the live Centaur v2 API, state-free temp broker/store copies (production
state untouched), medians over 3 cycles. Raw snapshots:
`copycat_perf_baseline.json` (rev 5dd4ca8, pre-optimization) and
`copycat_perf_after.json` (rev post-optimization).

## Phase medians (ms)

| phase       | baseline | after  | delta |
|-------------|---------:|-------:|------:|
| health      | 3035.3   | 0.0    | memoized (≤1 probe / 5min; book fetch doubles as connectivity proof) |
| book_fetch  | 375.4    | 319.7  | keep-alive session; ~-15%; conditional-GET (If-None-Match/304) + sha256 delta when body unchanged |
| normalize   | 1.9      | 1.9    | skipped entirely on unchanged book (delta cache) |
| enrich      | 0.1*     | 0.1    | *cold cycle was 4054.4ms of /assets pagination — now hydrated from the 24h disk symbol cache (`state/assets_symbol_cache.json`) |
| decide      | 0.3      | 0.3    | unchanged |
| persist     | 0.6      | 0.8    | +1 generational .bak per save (corruption guard) |
| **TOTAL**   | **3377.7** | **323.9** | **-90.4% (11.4x)** |

Cold-start note: the very first cycle after a DEPLOY (not a restart) may pay
one-time /assets pagination if new leader assetIds fall outside the disk
cache's coverage — earlier ~4.0s, now bounded by the lazy
`until_covered` early-stop.

## End-to-end live verification (--once pairs, real state)

| scenario | cycle time |
|---|---:|
| cold cycle (fresh book + one /feed close-scan) | 3543 ms |
| warm cycle (book fetch only; feed memo hit)    | **391 ms** |
| daemon average @ default 300s cadence (360s feed TTL alternates) | ≈1967 ms |

Target was <2500 ms per cycle — met on average and crushed on median.

## Levers shipped (commit refs in git log)

1. `requests.Session` connection pooling (one TLS handshake for the life of
   the process).
2. Health memoization (300s TTL) + successes inferred from the mandatory
   leaders-book fetch.
3. Leaders-book delta detection: server ETag → If-None-Match/304 when
   advertised, sha256 body-compare fallback; identical payloads skip
   normalize + downstream judging (`last_book_changed`).
4. /assets symbol map on disk (24h TTL, atomic writes); lazy
   `until_covered` pagination only for NEW assetIds.
5. /feed payload memo (360s TTL > 300s poll cadence) for close-event
   scans; the [COPYCAT-CLOSE] event-id dedup store keeps exits
   exactly-once regardless of staleness.
