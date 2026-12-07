# CopyCat Alpha — design note (1 page)

Layer: `demobot/copycat_alpha.py` · Config: `copycat_alpha.toml` ·
Truth report: `scripts/copycat_pnl.py`. The daemon activates the layer on
its next operator restart; the running process is untouched.

## Hypotheses and how each rule is tested honestly

**H1 — Consistency weight 0.35.** Leaders whose open book is mostly green
(share of priced positions with `openReturnPercent > 0`) are more likely to
keep producing winning setups than streaky ones. *Why honest:* the share is
computed purely from the CURRENT leaders-book snapshot (`win_rate` in
`centaur_client.py`); no future data, no survivorship backfill — it is the
same information a human copier sees at decision time.

**H2 — Conviction weight 0.20.** A leader who concentrates (this position's
`openPrice` above their book-wide mean `openPrice`) is signaling stronger
conviction than a token allocation. *Why honest:* uses only open-time
information (`openPrice`), never the current price. *Known distortion:*
the Centaur payload exposes no position SIZE, so notional-at-open assumes
equal unit counts across the leader's book — a cheap asset mechanically
scores higher. Logged as an assumption, calibrated later vs realized.

**H3 — Recency weight 0.15.** Freshly opened positions carry more of the
signal the leader acted on than week-old ones. Linear decay to 0 at 168h;
unreadable timestamps score a neutral 0.5 instead of being punished.

**H4 — Confluence weight 0.20.** An asset appearing in `data.confluence[]`
groups has independent confirmation. Breadth capped: 1 group = 0.5,
≥2 = 1.0, none = 0.0. Membership read straight from the raw payload each
cycle — no historical overlay.

**H5 — Volatility sanity weight 0.10.** `|currentPrice/openPrice − 1|`
above 0.50 decays toward 0: entering after a huge already-realized move is
chasing. Uses the same snapshot prices everyone sees; stale-priced rows
are handled by H-filters upstream.

**H6 — Top-K scarcity.** Copying only the K=5 best-scoring candidates per
cycle (instead of everything that passes filters) forces the signal to be
scarce and comparable; ties break deterministically (leader rank, asset id).

## Exit ladder (per OUR position, from OUR fill price)

Hard stop −3% → take-profit +6% → trailing stop 2.5% (armed at +3%,
high-water tracked in `state/copycat_alpha.json`) → 72h time-stop when
|unrealized| ≤ 0.5%. Priority is strict (stop beats TP beats trail beats
time), each branch unit-tested AT its exact boundary. Evaluation happens
every cycle from Centaur `currentPrice`, only when
`priceStatus == "available"`.

## Why the measurement is conservative

* **Stale skip:** a position with `priceStatus != "available"` is HELD, not
  exited — we never pretend to fill off a dead quote. Downside: we may ride
  through a gap; that is disclosed behavior, not hidden loss.
* **Fill realism:** exits fill at Centaur `currentPrice`, a conservative
  stand-in for achievable price — every exit alert carries
  `slippage logged vs realized later`.
* **No lookahead anywhere:** entries use the current snapshot; exits use
  current marks against entries recorded at fill time by PaperBroker.
* **Win-rate reporting** (`scripts/copycat_pnl.py`) pairs fills FIFO per
  symbol, so closed-trade statistics come only from real completed
  round-trips, and open positions contribute only unrealized marks.

## Limitations (stated, not hidden)

1. Leader returns are THEIR entries: we enter later at `currentPrice`, so
   realized outcomes will systematically lag leader book returns; the
   design optimizes selection, not replication fidelity.
2. Slippage is unknown; `currentPrice` fills are assumed. `copycat_pnl.py`
   keeps assumed fills alongside realized PnL so the assumption can be
   audited once real fills exist.
3. Conviction is a price-proxy (no size data) — see H2.
4. Copying has inherent lag (poll interval); fast reversals between polls
   are invisible to us.
5. Concentration limits live in TWO layers: this layer only gates NEW
   entries at the heat cap (mirrored from the optimizer's module when
   importable, else 0.35) and deliberately never evicts — eviction belongs
   to the optimizer, so over-heat positions are sold by exactly one owner.
