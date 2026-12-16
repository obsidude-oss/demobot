"""Hawkes self-exciting point-process layer — endogeneity as a regime dimension.

A univariate Hawkes process with exponential kernel has intensity

    lambda(t) = mu + sum_i alpha * exp(-beta * (t - t_i))   for t_i < t

where mu is the immigrant (background) rate, alpha the per-event excitation
and beta the decay speed.  The BRANCHING RATIO n = alpha / beta is the share
of events that are offspring of earlier events (Hawkes 1971; Ogata 1988):

    n < 0.3   EXOGENOUS   — mostly Poisson; mean-reversion friendly
    0.3 - 0.6   MIXED     — both flows present
    0.6 - 0.85  CASCADE   — trade cascades dominate; MR must sleep
    > 0.85      CRITICAL  — near self-sustaining; step aside entirely

HONEST LIMITATIONS (kept true everywhere):
  * Binance aggTrades pages cap at 1000 trades; we cap the event feed at
    ~2000 trades.  For liquid symbols 120 minutes holds FAR more trades than
    that, so the fitted window is effectively "the most recent ~2000 trades",
    not 120 minutes — the 500-trade pages make this worse.  A truncated
    window biases T (and therefore mu = background per unit time) and can
    inflate the branching ratio when the tail of a burst is all we see.
    Treat fits on <100 events as noise; the scan only fits when >= 100
    events are available (MIN_EVENTS).
  * Exponential kernel ONLY — no power-law / double-exponential kernels,
    so long-memory (roughly 1/t) excitation is systematically under-fit.
  * MLE here is unprofiled Nelder-Mead on the raw log-likelihood; it is not
    robust to stale windows (a burst that ended 90 minutes ago still sits
    in the likelihood and drags alpha/beta).  Re-fit often; never trade a
    single stale fit.
  * The multivariate layer (multivariate_branching) is an APPROXIMATION:
    bucketed exponentially-weighted lagged cross-correlation of event-count
    residuals, NOT full multivariate MLE.  It ignores within-bucket timing
    and higher lags beyond max_lag; read A[i][j] as a directional influence
    proxy, not a calibrated Hawkes coupling.

Owner directive: additive layer for regime detection feeding the MR fleet
(CASCADE/CRITICAL -> MR entries sleep).  Never touches bot state or the
copycat daemon.  Consumers:
  * scripts/hawkes_scan.py — 8-symbol live endogeneity table + CSV snapshot
  * demobot/fleet_hook_hawkes.py — endogeneity_verdict() for grid_mr_runner
"""
import math
import random
import time

from demobot.market_data import BINANCE, _get

MIN_EVENTS = 100          # below this a fit is noise (see docstring caveat)
DEFAULT_CAP = 2000        # max aggTrade events pulled for one symbol
EXOGENOUS = "EXOGENOUS"
MIXED = "MIXED"
CASCADE = "CASCADE"
CRITICAL = "CRITICAL"


# --------------------------------------------------------------------------
# 1) UNIVARIATE HAWKES — intensity, log-likelihood, MLE fit
# --------------------------------------------------------------------------
def intensity_at(events, t, mu, alpha, beta):
    """lambda(t) = mu + sum_i alpha*exp(-beta*(t - t_i)) over events t_i < t.

    `events` may be unsorted (sorted copy used).  Events at/after t are
    excluded (causality).  Degenerate params (mu <= 0, alpha < 0, beta <= 0)
    return 0.0 rather than a nonsense number.
    """
    if mu is None or not (mu > 0) or not (alpha >= 0) or not (beta > 0):
        return 0.0
    s = 0.0
    for ti in sorted(events):
        if ti >= t:
            break
        s += alpha * math.exp(-beta * (t - ti))
    return mu + s


def log_likelihood(events, T, mu, alpha, beta):
    """Exact Hawkes log-likelihood on [0, T], O(n) recursive form (Ogata 1978):

        LL = -mu*T + sum_i log(mu + alpha*A_i)
             - (alpha/beta) * sum_i (1 - exp(-beta*(T - t_i)))
        A_i = sum_{j<i} exp(-beta*(t_i - t_j)),
        A_i = exp(-beta*(t_i - t_{i-1})) * (A_{i-1} + 1)

    Events after T are ignored; events must be >= 0.  Returns None for
    invalid inputs or a non-positive intensity along the path (bad params).
    """
    if not events or T is None or not (T > 0):
        return None
    if not (mu > 0) or not (alpha >= 0) or not (beta > 0):
        return None
    evs = sorted(e for e in events if 0.0 <= e <= T)
    if not evs:
        return None
    ll = -mu * T
    A = 0.0
    prev = None
    exp_sum = 0.0
    for t_i in evs:
        if prev is not None:
            A = math.exp(-beta * (t_i - prev)) * (A + 1.0)
        lam = mu + alpha * A
        if lam <= 0.0:
            return None
        ll += math.log(lam)
        exp_sum += 1.0 - math.exp(-beta * (T - t_i))
        prev = t_i
    ll -= (alpha / beta) * exp_sum
    return ll


def _logistic(x):
    if x >= 0:
        z = math.exp(-x) if x < 30 else 0.0
        return 1.0 / (1.0 + z)
    z = math.exp(x) if x > -30 else 0.0
    return z / (1.0 + z)


def _nelder_mead(f, x0, max_iter=400, tol=1e-9, step=None):
    """Hand-rolled Nelder-Mead (no scipy).  f: callable list->float."""
    n = len(x0)
    step = step or [0.25] * n
    pts = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += step[i]
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda k: vals[k])
        pts = [pts[k] for k in order]
        vals = [vals[k] for k in order]
        if (abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + tol)
                and all(max(abs(pts[k][i] - pts[0][i]) for k in range(n + 1))
                        <= 1e-8 for i in range(n))):
            break
        cen = [sum(p[i] for p in pts[:-1]) / n for i in range(n)]
        xr = [cen[i] + 1.0 * (cen[i] - pts[-1][i]) for i in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [cen[i] + 2.0 * (cen[i] - pts[-1][i]) for i in range(n)]
            fe = f(xe)
            if fe < fr:
                pts[-1], vals[-1] = xe, fe
            else:
                pts[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [cen[i] + 0.5 * (pts[-1][i] - cen[i]) for i in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for k in range(1, n + 1):
                    pts[k] = [pts[0][i] + 0.5 * (pts[k][i] - pts[0][i])
                              for i in range(n)]
                    vals[k] = f(pts[k])
    best = min(range(len(vals)), key=lambda k: vals[k])
    return pts[best], vals[best]


def fit_mle(events, T, min_events=MIN_EVENTS, max_iter=400):
    """Maximum-likelihood fit of (mu, alpha, beta) on [0, T].

    Unconstrained Nelder-Mead on the transformed space
        mu = exp(u),  beta = exp(w),  alpha = beta * sigmoid(v) * 0.999
    which enforces the stationarity box mu > 0, 0 < alpha < beta by
    construction.  Initial point by moment matching: background rate
    mu0 = (n/T) * (1 - b0) with b0 = 0.4 assumed branching, decay
    beta0 = 1 / median inter-arrival (clipped).

    Returns ((mu, alpha, beta, LL), reason) — params tuple None (with a
    human reason) for short (< min_events), degenerate or non-converging
    series.  Events outside [0, T] are ignored.
    """
    evs = sorted(events or [])
    if not evs or T is None or not (T > 0):
        return (None, "no events in window" if not evs else "T <= 0")
    if len(evs) < 2 or evs[-1] - evs[0] <= 0.0:
        return (None, f"degenerate series ({len(evs)} events, zero span)")
    evs = [e for e in evs if 0.0 <= e <= T]
    n = len(evs)
    if n < min_events:
        return (None, f"too few events: {n} < {min_events} (fit is noise)")
    dts = [b - a for a, b in zip(evs, evs[1:]) if b > a]
    if not dts:
        return (None, "degenerate series (no distinct event times)")
    dts.sort()
    median_dt = dts[len(dts) // 2]
    rate = n / T
    b0 = 0.4
    mu0 = max(rate * (1.0 - b0), 1e-6)
    beta0 = min(max(1.0 / median_dt, 1e-3), 1e3)
    alpha0 = 0.999 * b0 * beta0
    x0 = [math.log(mu0),
          math.log(alpha0 / (beta0 * (1.0 - alpha0 / beta0)) + 1e-9)
          if 0 < alpha0 / beta0 < 1 else 0.0,
          math.log(beta0)]

    def neg_ll(p):
        u, v, w = p
        mu = math.exp(max(min(u, 30.0), -30.0))
        beta = math.exp(max(min(w, 30.0), -30.0))
        alpha = beta * _logistic(v) * 0.999
        ll = log_likelihood(evs, T, mu, alpha, beta)
        return -ll if ll is not None else float("inf")

    try:
        xbest, fbest = _nelder_mead(neg_ll, x0, max_iter=max_iter)
    except (OverflowError, ValueError) as e:
        return (None, f"optimizer blew up: {e!r}")
    if not math.isfinite(fbest):
        return (None, "optimizer never found a finite likelihood")
    u, v, w = xbest
    mu = math.exp(max(min(u, 30.0), -30.0))
    beta = math.exp(max(min(w, 30.0), -30.0))
    alpha = beta * _logistic(v) * 0.999
    ll = log_likelihood(evs, T, mu, alpha, beta)
    if ll is None:
        return (None, "fitted params produced an invalid likelihood")
    return ((mu, alpha, beta, ll), "")


# --------------------------------------------------------------------------
# 2) BRANCHING RATIO -> endogeneity regime
# --------------------------------------------------------------------------
def branching_ratio(alpha, beta):
    """n = alpha / beta — share of events that are offspring (None if bad)."""
    try:
        a, b = float(alpha), float(beta)
    except (TypeError, ValueError):
        return None
    if not (b > 0) or not (a >= 0) or not math.isfinite(a) \
            or not math.isfinite(b):
        return None
    return a / b


def classify_endogeneity(n):
    """Branching ratio -> regime label.

    Boundaries (lower edge inclusive, per spec "0.3-0.6 MIXED",
    "0.6-0.85 CASCADE", ">0.85 CRITICAL"):
        n <  0.3            EXOGENOUS
        0.3 <= n <  0.6     MIXED
        0.6 <= n <= 0.85    CASCADE
        n  > 0.85           CRITICAL
    """
    if n is None or not isinstance(n, (int, float)) \
            or not math.isfinite(n) or n < 0:
        return None
    if n < 0.3:
        return EXOGENOUS
    if n < 0.6:
        return MIXED
    if n <= 0.85:
        return CASCADE
    return CRITICAL


def mr_override_for(label):
    """Verdict for the MR fleet: CASCADE/CRITICAL -> sleep, else active."""
    return "sleep" if label in (CASCADE, CRITICAL) else "active"


# --------------------------------------------------------------------------
# 3) OGATA THINNING SIMULATOR
# --------------------------------------------------------------------------
def simulate_hawkes(mu, alpha, beta, T, seed=42):
    """Simulate a univariate exponential Hawkes process on [0, T) via Ogata
    (1981) thinning with a decaying majorant.  Deterministic under `seed`.
    Returns an ascending list of event times.  Invalid params (mu <= 0,
    alpha <= 0, alpha >= beta, T <= 0) return [] — non-stationary or dead
    processes are refused, not approximated.
    """
    if not (mu > 0) or not (alpha > 0) or not (beta > 0) \
            or alpha >= beta or not (T > 0):
        return []
    rng = random.Random(seed)
    events = []
    t = 0.0
    A = 0.0                       # decayed excitation carrier at time t
    while True:
        lam_bar = mu + alpha * A  # majorant: intensity decays until next ev
        if lam_bar <= 0.0:
            break
        dt = rng.expovariate(lam_bar)
        t_next = t + dt
        if t_next >= T:
            break
        A *= math.exp(-beta * dt)
        if rng.random() < (mu + alpha * A) / lam_bar:
            events.append(t_next)
            A += 1.0
        t = t_next
    return events


# --------------------------------------------------------------------------
# 4) EVENT FEED — Binance aggTrades timestamps (keyless, paginated)
# --------------------------------------------------------------------------
def fetch_trade_events(symbol: str, minutes: int = 120,
                       cap: int = DEFAULT_CAP, _get=_get) -> list:
    """Timestamps (seconds, ascending) of aggTrades in the last `minutes`.

    Paginates /api/v3/aggTrades backwards by trade id (limit=1000/page)
    until the window cutoff is reached, the `cap` of events is exceeded or
    MAX_PAGES is hit.  Dedupes by trade id.  NOTE the cap caveat in the
    module docstring: on liquid symbols this returns the most recent `cap`
    trades, not the full window — fits on such truncated feeds are biased
    and the scan only trusts >= MIN_EVENTS events.
    """
    cutoff_ms = (time.time() - minutes * 60.0) * 1000.0
    by_id = {}
    first_id = None
    oldest_ts = None
    for _ in range(8):                                    # MAX_PAGES
        if oldest_ts is not None and oldest_ts <= cutoff_ms:
            break
        params = {"symbol": symbol, "limit": 1000}
        if first_id is not None:
            params["fromId"] = max(1, first_id - 1000)
        data = _get(f"{BINANCE}/api/v3/aggTrades", params) or []
        if not data:
            break
        for t in data:
            try:
                by_id[int(t["a"])] = float(t["T"])
            except (KeyError, TypeError, ValueError):
                continue
        first_id = min(int(t["a"]) for t in data if "a" in t) \
            if any("a" in t for t in data) else first_id
        oldest_ts = min((float(t["T"]) for t in data if "T" in t),
                        default=oldest_ts)
        if len(by_id) >= cap * 2:
            break
    ts = sorted(set(ms for ms in by_id.values() if ms >= cutoff_ms))
    return [ms / 1000.0 for ms in ts[-cap:]]


# --------------------------------------------------------------------------
# 5) MULTIVARIATE (SIMPLIFIED, APPROXIMATE) — cross-excitation matrix
# --------------------------------------------------------------------------
def multivariate_branching(events_by_symbol: dict, decays: dict | None = None,
                           buckets: int = 100, max_lag: int = 5,
                           min_events: int = 20) -> dict | None:
    """APPROXIMATE pairwise cross-excitation A[i][j] between symbols.

    Method (documented approximation, NOT multivariate MLE):
      1. Bin all symbols onto one common window of `buckets` equal slots.
      2. r[i][k] = counts[i][k] - mean_i (event-count residuals).
      3. A[i][j] = exponentially-weighted lagged regression slope of
         r[i] on r[j]: for lag l = 0..max_lag,
             c_l = cov(r_i[k+l], r_j[k]) / var_j
             w_l = exp(-beta_j * l * dt)     (decay of the SOURCE symbol j)
         A[i][j] = max(0, sum_l w_l*c_l / sum_l w_l), diagonal set to 0.
         Lag 0 (weight 1.0) is SAME-BUCKET co-movement — symmetric by
         construction, and on trade tape the dominant term because bucket
         dt (minutes) dwarfs propagation latency (seconds).  Directional
         (driver/follower) information therefore lives in the lag >= 1
         terms; treat the direction as weak evidence when the lag>=1
         contribution is small relative to lag 0.
      4. contagion[i] = cross-intensity share of symbol i:
             cross_i = sum_{j != i} A[i][j] * mean_j   (expected extra
             counts in i induced by others, in units of counts/bucket)
             contagion[i] = cross_i / mean_i, clipped to [0, 0.99].
      5. driver  = symbol whose events induce the most counts elsewhere;
         follower = symbol with the highest contagion score.

    `decays` maps symbol -> beta (from univariate fits); symbols without a
    decay default to beta = 1/dt (memory ~ one bucket).  Returns None for
    fewer than 2 usable symbols or degenerate windows.  Read A as a
    directional influence proxy: it ignores within-bucket timing and lags
    beyond max_lag.
    """
    if not events_by_symbol or len(events_by_symbol) < 2:
        return None
    syms = sorted(events_by_symbol)
    # non-finite event times (NaN/inf junk) are dropped, not crashed on
    all_ev = [e for evs in events_by_symbol.values()
              for e in (evs or []) if isinstance(e, (int, float))
              and math.isfinite(e)]
    if not all_ev:
        return None
    t0, t1 = min(all_ev), max(all_ev)
    if t1 - t0 <= 0:
        return None
    dt = (t1 - t0) / buckets
    usable = [s for s in syms
              if sum(1 for e in (events_by_symbol[s] or [])
                     if isinstance(e, (int, float)) and math.isfinite(e))
              >= min_events]
    if len(usable) < 2:
        return None
    counts = {}
    for s in usable:
        c = [0.0] * buckets
        for e in events_by_symbol[s]:
            if not isinstance(e, (int, float)) or not math.isfinite(e):
                continue
            k = int((e - t0) / dt)
            if 0 <= k < buckets:
                c[k] += 1.0
        counts[s] = c
    means = {s: sum(c) / buckets for s, c in counts.items()}
    if any(m <= 0 for m in means.values()):
        return None
    resid = {s: [x - means[s] for x in counts[s]] for s in usable}
    decays = decays or {}

    def var(xs):
        m = sum(xs) / len(xs)
        return sum((x - m) ** 2 for x in xs), m

    A = {s: {s2: 0.0 for s2 in usable} for s in usable}
    for i in usable:
        for j in usable:
            if i == j:
                continue
            vj, _ = var(resid[j])
            if vj <= 0:
                continue
            beta_j = decays.get(j)
            if not beta_j or beta_j <= 0:
                beta_j = 1.0 / dt
            num = den = 0.0
            for lag in range(0, max_lag + 1):
                w = math.exp(-beta_j * lag * dt)
                cov = sum(resid[i][k + lag] * resid[j][k]
                          for k in range(buckets - lag))
                num += w * (cov / vj)
                den += w
            A[i][j] = max(0.0, num / den) if den > 0 else 0.0
    contagion = {}
    for i in usable:
        cross = sum(A[i][j] * means[j] for j in usable if j != i)
        contagion[i] = min(0.99, max(0.0, cross / means[i]))
    # outgoing influence: expected counts symbol j induces in the others
    out_impact = {j: sum(A[i][j] * means[j] for i in usable if i != j)
                  for j in usable}
    driver = max(out_impact, key=out_impact.get)
    follower = max(contagion, key=contagion.get)
    return {"A": A, "contagion": contagion, "driver": driver,
            "follower": follower, "buckets": buckets, "dt": dt,
            "means": means}
