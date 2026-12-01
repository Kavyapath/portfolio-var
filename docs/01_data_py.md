# 01 — `src/data.py`: prices, log returns, implied volatility, caching

This module is the project's only point of contact with the outside world. It fetches market data
through **Alpaca's market-data API** (`data.alpaca.markets`) — not Yahoo Finance/`yfinance` — using
the same paper-trading credentials this user's other projects (`hmm_neural_network_strategy`,
`iv-surface-app`) already use. Everything above it (`var.py`, `ou.py`, `main.py`) works on plain
`pandas` Series/DataFrames, so none of the rest of the code needs to know anything about Alpaca,
caching, or option chains — only this module does.

Alpaca's options endpoint returns raw bid/ask **quotes**, not implied volatility directly (unlike
yfinance, which shipped a pre-computed `impliedVolatility` column). So this module now also carries
its own small Black-Scholes pricer and a bisection-based IV inverter (`scipy.optimize.brentq`) to turn
a quoted mid-price back into an implied volatility — this is new relative to the yfinance version and
is the main added complexity.

## Full source

```python
"""Market-data layer: price history (with a local parquet cache), log returns and implied volatility.

All prices are daily closes, split/dividend-adjusted (``adjustment=all``), fetched through Alpaca's
market-data API (``data.alpaca.markets``) rather than Yahoo Finance. Alpaca's options-snapshot endpoint
returns bid/ask quotes, not implied volatility directly, so the ATM IV here is computed locally by
inverting the quote midpoint through Black-Scholes.

Credentials: reads ``ALPACA_API_KEY_ID`` / ``ALPACA_API_SECRET_KEY`` from the environment first; if
unset, falls back to the same paper-trading keys this user's other projects already use
(``C:\\Users\\User\\.secrets\\alpaca_paper.env``, then
``..\\hmm_neural_network_strategy\\.streamlit\\secrets.toml``), so nothing extra needs to be configured
on this machine. Paper-account keys are fine - this module only ever reads market data, never trades.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from scipy.optimize import brentq
from scipy.stats import norm

console = Console()

TRADING_DAYS_PER_YEAR = 252
CACHE_MAX_AGE_SECONDS = 24 * 60 * 60  # re-download when the cache file is older than one day
MIN_OVERLAP_ROWS = 30
TARGET_EXPIRY_DAYS = 30

DATA_BASE = "https://data.alpaca.markets"
STOCK_FEED = "iex"           # free tier for stock bars/trades
OPTIONS_FEED = "indicative"  # free tier for option quotes; "opra" needs a signed real-time agreement

_SECRETS_CANDIDATES = (
    Path(r"C:\Users\User\.secrets\alpaca_paper.env"),
    Path(__file__).resolve().parent.parent.parent.parent
    / "hmm_neural_network_strategy" / ".streamlit" / "secrets.toml",
)

_OCC_SYMBOL_RE = re.compile(r"^[A-Z]+(?P<date>\d{6})(?P<cp>[CP])(?P<strike>\d{8})$")


def _load_alpaca_env() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET_KEY")
    if key and secret:
        return key, secret

    for secrets_file in _SECRETS_CANDIDATES:
        if not secrets_file.exists():
            continue
        for line in secrets_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k in ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"):
                os.environ.setdefault(k, v)
        key = os.environ.get("ALPACA_API_KEY_ID")
        secret = os.environ.get("ALPACA_API_SECRET_KEY")
        if key and secret:
            return key, secret

    raise RuntimeError(
        "ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY not available - set them in the environment, "
        f"or make sure they're in one of: {', '.join(str(p) for p in _SECRETS_CANDIDATES)}."
    )


def _alpaca_get(path: str, params: dict, attempts: int = 6, delay: float = 5.0) -> dict:
    key, secret = _load_alpaca_env()
    url = f"{DATA_BASE}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
    })
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate limited - back off and retry
                last_err = e
                time.sleep(min(delay * (attempt + 1), 30))
                continue
            raise RuntimeError(f"Alpaca API error {e.code} for {path}: "
                                f"{e.read().decode()[:300]}") from e
        except urllib.error.URLError as e:
            last_err = e
            time.sleep(min(delay * (attempt + 1), 30))
    assert last_err is not None
    raise RuntimeError(f"Alpaca API request to {path} failed after retries: {last_err}")


def _cache_path(ticker: str, lookback_days: int, cache_dir: Path) -> Path:
    safe = ticker.upper().replace("/", "_").replace("^", "IDX_")
    return Path(cache_dir) / f"{safe}_{lookback_days}.parquet"


def _cache_is_fresh(path: Path, max_age_seconds: float = CACHE_MAX_AGE_SECONDS) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < max_age_seconds


def _fetch_daily_bars(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Raw daily adjusted-close bars for ``ticker`` between ``start`` and ``end`` (ISO dates)."""
    rows: list[dict] = []
    page_token = None
    while True:
        params = {
            "timeframe": "1Day", "start": start, "end": end,
            "limit": 10000, "adjustment": "all", "feed": STOCK_FEED,
        }
        if page_token:
            params["page_token"] = page_token
        data = _alpaca_get(f"/v2/stocks/{ticker}/bars", params)
        rows.extend(data.get("bars") or [])
        page_token = data.get("next_page_token")
        if not page_token:
            break
    if not rows:
        raise ValueError(
            f"No price data returned for ticker '{ticker}' "
            "(bad/delisted symbol, feed entitlement, or Alpaca unreachable)."
        )
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["t"]).dt.tz_convert(None).dt.normalize()
    df = df.set_index("Date")[["c"]].rename(columns={"c": "Close"}).sort_index()
    return df[~df.index.duplicated(keep="last")].dropna()


def get_price_history(ticker: str, lookback_days: int, cache_dir: Path) -> pd.DataFrame:
    """Return the last ``lookback_days`` trading days of daily adjusted closes for ``ticker``.
    ...
    """
    if lookback_days < 2:
        raise ValueError("lookback_days must be >= 2")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(ticker, lookback_days, cache_dir)

    if _cache_is_fresh(path):
        try:
            cached = pd.read_parquet(path)
            if not cached.empty and "Close" in cached.columns:
                return cached
        except Exception as exc:  # corrupted cache -> fall through to re-download
            console.print(f"[yellow]Cache read failed for {ticker} ({exc}); re-downloading.[/yellow]")

    calendar_days = int(math.ceil(lookback_days * 365 / TRADING_DAYS_PER_YEAR)) + 15
    start = (datetime.now() - timedelta(days=calendar_days)).strftime("%Y-%m-%d")
    end = datetime.now().strftime("%Y-%m-%d")
    try:
        df = _fetch_daily_bars(ticker, start, end)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not download price data for ticker '{ticker}': {exc}") from exc

    df = df.iloc[-(lookback_days + 1):]
    if df.empty:
        raise ValueError(f"No usable close prices for ticker '{ticker}'.")

    try:
        df.to_parquet(path)
    except Exception as exc:  # caching is best-effort (e.g. pyarrow missing)
        console.print(f"[yellow]Could not write cache for {ticker}: {exc}[/yellow]")
    return df


def log_returns(prices: pd.Series) -> pd.Series:
    """Natural log returns r_t = ln(P_t / P_{t-1}); the first (undefined) observation is dropped."""
    prices = pd.Series(prices, dtype=float)
    return np.log(prices / prices.shift(1)).dropna()


def historical_volatility(prices: pd.Series) -> float:
    """Annualized historical volatility sigma_annual = std(r_t, ddof=1) * sqrt(252)."""
    r = log_returns(prices)
    if len(r) < 2:
        raise ValueError("Need at least 3 prices to compute historical volatility.")
    return float(r.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))


def _spot_price(ticker: str) -> float:
    data = _alpaca_get(f"/v2/stocks/{ticker}/trades/latest", {"feed": STOCK_FEED})
    trade = data.get("trade")
    price = trade.get("p") if trade else None
    if not price or not np.isfinite(price) or price <= 0:
        raise ValueError(f"no spot price available for '{ticker}'")
    return float(price)


def _parse_occ_symbol(symbol: str) -> tuple[date, str, float]:
    """Decodes an OCC option symbol (e.g. "AAPL261127C00180000") into (expiry, 'C'|'P', strike)."""
    m = _OCC_SYMBOL_RE.match(symbol)
    if not m:
        raise ValueError(f"unrecognized option symbol format: {symbol!r}")
    exp = datetime.strptime(m.group("date"), "%y%m%d").date()
    strike = int(m.group("strike")) / 1000.0
    return exp, m.group("cp"), strike


def _quote_mid(snapshot: dict) -> float | None:
    quote = snapshot.get("latestQuote") or {}
    bp, ap = quote.get("bp"), quote.get("ap")
    if not (bp and ap and bp > 0 and ap > 0 and ap >= bp):
        return None
    return (float(bp) + float(ap)) / 2.0


def _bs_price(cp: str, spot: float, strike: float, t_years: float, rate: float, sigma: float) -> float:
    """Black-Scholes European call/put price (no dividends)."""
    if t_years <= 0 or sigma <= 0:
        intrinsic = max(spot - strike, 0.0) if cp == "C" else max(strike - spot, 0.0)
        return intrinsic
    vol_sqrt_t = sigma * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma**2) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if cp == "C":
        return spot * norm.cdf(d1) - strike * math.exp(-rate * t_years) * norm.cdf(d2)
    return strike * math.exp(-rate * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def _implied_vol_from_price(
    price: float, cp: str, spot: float, strike: float, t_years: float, rate: float
) -> float:
    """Inverts a Black-Scholes price to implied volatility via bisection (``scipy.optimize.brentq``).

    Returns ``nan`` if the price falls outside the no-arbitrage range for the given strike/maturity,
    or the solver otherwise fails to bracket a root.
    """
    intrinsic = max(spot - strike, 0.0) if cp == "C" else max(strike - spot, 0.0)
    if price <= intrinsic:
        return float("nan")

    def objective(sigma: float) -> float:
        return _bs_price(cp, spot, strike, t_years, rate, sigma) - price

    try:
        lo, hi = objective(1e-4), objective(5.0)
        if lo * hi > 0:
            return float("nan")
        return float(brentq(objective, 1e-4, 5.0, xtol=1e-6, maxiter=200))
    except Exception:
        return float("nan")


def _fetch_option_snapshots(ticker: str, exp_gte: date, exp_lte: date,
                             strike_low: float, strike_high: float) -> dict[str, dict]:
    snapshots: dict[str, dict] = {}
    page_token = None
    while True:
        params = {
            "feed": OPTIONS_FEED,
            "expiration_date_gte": exp_gte.isoformat(),
            "expiration_date_lte": exp_lte.isoformat(),
            "strike_price_gte": f"{strike_low:.4f}",
            "strike_price_lte": f"{strike_high:.4f}",
            "limit": 1000,
        }
        if page_token:
            params["page_token"] = page_token
        data = _alpaca_get(f"/v1beta1/options/snapshots/{ticker}", params)
        snapshots.update(data.get("snapshots") or {})
        page_token = data.get("next_page_token")
        if not page_token:
            break
    return snapshots


def get_implied_volatility(
    ticker: str,
    fallback_prices: pd.Series | None = None,
    lookback_days: int = 504,
    cache_dir: Path | None = None,
    risk_free_rate: float = 0.0,
) -> tuple[float, str]:
    """At-the-money ~30-day implied volatility (annualized) for ``ticker``. ..."""
    try:
        spot = _spot_price(ticker)
        today = datetime.now(timezone.utc).date()
        exp_gte = today + timedelta(days=20)
        exp_lte = today + timedelta(days=45)
        snapshots = _fetch_option_snapshots(
            ticker, exp_gte, exp_lte, spot * 0.85, spot * 1.15
        )
        if not snapshots:
            raise ValueError("no listed option contracts in the 20-45 day window")

        contracts: list[dict] = []
        for symbol, snap in snapshots.items():
            try:
                exp, cp, strike = _parse_occ_symbol(symbol)
            except ValueError:
                continue
            mid = _quote_mid(snap)
            if mid is None or mid <= 0:
                continue
            contracts.append({"exp": exp, "cp": cp, "strike": strike, "mid": mid})
        if not contracts:
            raise ValueError("no contracts with a valid two-sided quote")

        expiries = sorted({c["exp"] for c in contracts})
        expiry = min(expiries, key=lambda e: abs((e - today).days - TARGET_EXPIRY_DAYS))
        t_years = max((expiry - today).days, 1) / 365.0

        ivs = []
        for cp in ("C", "P"):
            pool = [c for c in contracts if c["exp"] == expiry and c["cp"] == cp]
            if not pool:
                continue
            best = min(pool, key=lambda c: abs(c["strike"] - spot))
            iv = _implied_vol_from_price(best["mid"], cp, spot, best["strike"], t_years, risk_free_rate)
            if np.isfinite(iv) and iv > 0:
                ivs.append(iv)
        if not ivs:
            raise ValueError("ATM call/put quotes did not invert to a valid implied volatility")
        iv = float(np.mean(ivs))
        if not np.isfinite(iv) or iv <= 0:
            raise ValueError(f"non-positive implied volatility ({iv})")
        return iv, "implied"
    except Exception as exc:
        console.print(
            f"[bold yellow]WARNING[/bold yellow] [cyan]{ticker}[/cyan]: implied volatility unavailable "
            f"({type(exc).__name__}: {exc}). Falling back to annualized historical volatility."
        )

    if fallback_prices is None:
        fallback_prices = get_price_history(ticker, lookback_days, cache_dir or Path("cache"))["Close"]
    return historical_volatility(fallback_prices), "historical_fallback"


def fetch_histories(
    tickers: list[str], lookback_days: int, cache_dir: Path
) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Fetch each ticker independently. ..."""
    good: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    for t in tickers:
        try:
            s = get_price_history(t, lookback_days, cache_dir)["Close"].rename(t)
            if len(s) < MIN_OVERLAP_ROWS:
                errors[t] = f"short history: only {len(s)} rows (< {MIN_OVERLAP_ROWS})"
            else:
                good[t] = s
        except Exception as exc:
            errors[t] = str(exc)
    return good, errors


def align_prices(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Align close series on dates: outer-join, forward-fill gaps of <= 3 days, then drop NaN rows. ..."""
    if not series:
        raise ValueError("No price series to align.")
    panel = pd.concat(series, axis=1).sort_index()
    panel = panel.ffill(limit=3).dropna(how="any")
    if len(panel) < MIN_OVERLAP_ROWS:
        starts = {t: s.dropna().index.min() for t, s in series.items()}
        latest = max(starts.values())
        offenders = [t for t, st in starts.items() if st == latest]
        lengths = ", ".join(f"{t}={len(s.dropna())}" for t, s in series.items())
        raise ValueError(
            f"Only {len(panel)} overlapping price rows (< {MIN_OVERLAP_ROWS}). "
            f"Short-history ticker(s): {', '.join(offenders)} (rows per ticker: {lengths})."
        )
    return panel


def build_price_panel(tickers: list[str], lookback_days: int, cache_dir: Path) -> pd.DataFrame:
    """Aligned adjusted-close DataFrame (columns = tickers, index = common trading dates). ..."""
    good, errors = fetch_histories(tickers, lookback_days, cache_dir)
    if errors:
        detail = "; ".join(f"{t}: {msg}" for t, msg in errors.items())
        raise ValueError(f"Failed to load ticker(s) {', '.join(errors)} -> {detail}")
    return align_prices(good)[list(tickers)]


def synthetic_price_panel(
    tickers: list[str], n_days: int, seed: int | None = 0
) -> pd.DataFrame:
    """Offline demo data: correlated prices where each log-price is an OU process plus a small trend."""
    rng = np.random.default_rng(seed)
    k = len(tickers)
    corr = np.full((k, k), 0.4) + 0.6 * np.eye(k)
    chol = np.linalg.cholesky(corr)
    dt = 1 / TRADING_DAYS_PER_YEAR
    thetas = rng.uniform(2.0, 12.0, k)
    sigmas = rng.uniform(0.2, 0.45, k)
    mus = np.log(rng.uniform(50, 400, k))
    x = mus + rng.normal(0, 0.05, k)
    out = np.empty((n_days + 1, k))
    out[0] = x
    for t in range(1, n_days + 1):
        z = chol @ rng.standard_normal(k)
        decay = np.exp(-thetas * dt)
        sd = sigmas * np.sqrt((1 - decay**2) / (2 * thetas))
        x = mus + (x - mus) * decay + sd * z
        out[t] = x
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days + 1, name="Date")
    return pd.DataFrame(np.exp(out), index=idx, columns=tickers)
```

## Line-by-line walkthrough

### Imports and module constants (lines 1–51)

- `from __future__ import annotations` — lets type hints like `pd.Series | None` be written
  without quoting, even on Python versions before that syntax was native.
- `json`, `urllib.error/parse/request` — Alpaca is called with plain `urllib` (no third-party HTTP
  client / no official `alpaca-py` SDK dependency); the project talks HTTP directly, the same way
  the sibling projects (`hmm_neural_network_strategy/real_data.py`,
  `iv-surface-app/alpaca_data.py`) already do, for consistency and to avoid one more dependency.
- `re` — compiles `_OCC_SYMBOL_RE`, used to decode option contract symbols like
  `"AAPL261127C00180000"`.
- `time` — `time.sleep` for rate-limit backoff and `time.time()` for cache freshness.
- `date, datetime, timedelta, timezone` — date arithmetic for cache windows and option-expiry
  selection; `timezone` specifically because Alpaca's clock is UTC and "today" for expiry-window
  math must be computed in UTC to avoid an off-by-one-day error near midnight.
- `Path` — all filesystem paths are `pathlib.Path`.
- `scipy.optimize.brentq` — the bisection root-finder used to invert a Black-Scholes price into an
  implied volatility (no closed form exists for this inversion).
- `scipy.stats.norm` — `norm.cdf` for the Black-Scholes formula itself.
- `console = Console()` — shared `rich` console for warnings.
- `TRADING_DAYS_PER_YEAR = 252`, `MIN_OVERLAP_ROWS = 30`, `TARGET_EXPIRY_DAYS = 30` — unchanged
  from before.
- `DATA_BASE = "https://data.alpaca.markets"` — Alpaca's market-data host (distinct from
  `paper-api.alpaca.markets`, which is for order/account management and isn't used here at all,
  since this module never trades).
- `STOCK_FEED = "iex"` — the free-tier feed entitlement for stock trades/bars; `"sip"` would give
  full-exchange consolidated data but needs a paid subscription.
- `OPTIONS_FEED = "indicative"` — the free-tier feed for option quotes; Alpaca's `"opra"` feed
  (real NBBO) needs a signed market-data agreement this paper account doesn't have.
- `_SECRETS_CANDIDATES` — an ordered tuple of fallback credential files: first
  `C:\Users\User\.secrets\alpaca_paper.env` (the same file `hmm_neural_network_strategy` and
  `AIStrategy/live_signal/alpaca_adapter.py` already read), then this user's
  `hmm_neural_network_strategy/.streamlit/secrets.toml`. Both are tried only if the environment
  variables aren't already set, so nothing new needs to be configured — the key this user is
  "already using in HHMStrategy/HMM" is picked up automatically.
- `_OCC_SYMBOL_RE` — a regex matching the OCC option symbol format: ticker, 6-digit date (`YYMMDD`),
  `C` or `P`, then an 8-digit strike (in thousandths of a dollar).

### `_load_alpaca_env` (lines 54–79)

Credential resolution, in priority order:
1. **Environment variables** `ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY` — checked first, so a
   real `.env`/shell export always wins.
2. **Fallback files** — for each candidate path in `_SECRETS_CANDIDATES`, if it exists, the function
   parses it line-by-line as simple `KEY = "value"` / `KEY=value` pairs (strips quotes and
   whitespace, skips blanks and `#` comments — this one small parser handles both the `.env` style
   and the TOML-ish `secrets.toml` style, since neither file needs real TOML/dotenv semantics for
   just two flat keys). `os.environ.setdefault` only fills in variables that aren't already set, so
   it never silently overwrites a real environment value with a stale file value. It stops at the
   first file that supplies both keys.
3. **Hard failure** — if no source provides both values, raises `RuntimeError` naming exactly which
   two environment variables are missing and which files were checked, so a misconfigured machine
   fails with an actionable message instead of a cryptic 401 three calls later.

### `_alpaca_get` (lines 82–105)

The one HTTP primitive every Alpaca call in this module goes through.
- Fetches credentials via `_load_alpaca_env()` on every call (cheap — just a couple of dict/env
  lookups once cached in `os.environ`) and sends them as the `APCA-API-KEY-ID` /
  `APCA-API-SECRET-KEY` headers Alpaca's API requires.
- Builds the URL by urlencoding `params` onto the path — every Alpaca endpoint here is a `GET`
  with query parameters, no POST body.
- **Retry loop**: on an `HTTPError` with code `429` (rate limited), sleeps
  `min(delay*(attempt+1), 30)` seconds (linear backoff capped at 30s) and retries, up to `attempts`
  times (default 6). Any other `HTTPError` status is immediately re-raised as a `RuntimeError`
  carrying the status code and the first 300 characters of the response body — enough to diagnose a
  bad symbol or auth failure without flooding the console.
- A `URLError` (DNS failure, connection refused, timeout) is treated the same as a rate limit —
  retried with backoff — since it's usually transient.
- If every attempt is exhausted, raises `RuntimeError` wrapping `last_err`.

### `_cache_path` / `_cache_is_fresh` (lines 108–114)

Unchanged from the yfinance version: a deterministic `cache/{TICKER}_{lookback_days}.parquet`
filename, sanitized for Windows-illegal characters, and a time-based (not content-based)
freshness check — a file is considered stale after `CACHE_MAX_AGE_SECONDS` (one day).

### `_fetch_daily_bars` (lines 117–141)

The raw Alpaca bars call, factored out from `get_price_history` so the pagination logic is testable
and readable on its own.
- Calls `/v2/stocks/{ticker}/bars` with `timeframe="1Day"`, `adjustment="all"` (Alpaca's own
  split+dividend adjustment, the equivalent of yfinance's `auto_adjust=True`), and `feed="iex"`.
- **Pagination**: Alpaca returns at most `limit` (10,000) bars per call plus a `next_page_token`;
  the `while True` loop keeps requesting with that token until none comes back, accumulating every
  bar in `rows`. For the lookback windows this project uses (hundreds to low thousands of days),
  a single page is almost always enough, but the loop handles longer windows correctly regardless.
- **Empty-result guard** — if Alpaca returns no bars at all, raises `ValueError` naming the ticker
  (bad symbol, feed entitlement issue, or an unreachable API) — this is the project's "handle bad
  tickers" mechanism, now sourced from Alpaca instead of Yahoo.
- **Shaping**: `pd.to_datetime(df["t"]).dt.tz_convert(None).dt.normalize()` converts Alpaca's ISO-8601
  UTC timestamp column `t` to a tz-naive, time-of-day-stripped `Date` index (Alpaca bars are always
  tz-aware UTC, unlike yfinance's sometimes-exchange-local index, so this is a `tz_convert` rather
  than the old `tz_localize`). `[["c"]].rename(columns={"c": "Close"})` keeps only the close price
  and renames it to the `"Close"` column name every downstream function expects — this is exactly
  the compatibility seam that lets `var.py`/`ou.py`/`main.py` not care which data source is behind
  this module. Duplicate dates are collapsed (`keep="last"`) and the frame is sorted and `dropna()`'d.

### `get_price_history` (lines 144–192)

The cached, public entry point — same signature and same contract as the yfinance version, so no
caller anywhere in the project needed to change.
- **Guard clause** (`lookback_days < 2`) — unchanged.
- **Cache hit path** — unchanged: reused only if the parquet file is fresh, non-empty, and still has
  a `Close` column; a corrupted cache falls through to re-download rather than crashing.
- **Calendar-day window** — unchanged arithmetic (`lookback_days * 365/252 + 15`), but now also
  computes an explicit `end` (today's date) since Alpaca's `/bars` endpoint takes a `start`/`end`
  pair rather than yfinance's open-ended `start=` (Alpaca will otherwise reject a request whose
  implicit end is "the future" in some edge cases around market hours).
- **The actual download** — delegates to `_fetch_daily_bars`; a `ValueError` from that function
  (bad ticker) is re-raised as-is, while any *other* exception (network layer, JSON decode, etc.)
  is wrapped into a `ValueError` naming the ticker — so callers still only ever need to catch one
  exception type per ticker, exactly as before.
- **Truncation and empty-guard** — `.iloc[-(lookback_days+1):]` keeps exactly enough rows for
  `lookback_days` returns; an empty-after-truncation guard raises a clear error.
- **Cache write** — best-effort, wrapped in `try/except`, unchanged.

### `log_returns` / `historical_volatility` (lines 195–206)

Byte-identical to the yfinance version — these never touched any data-source-specific code; they
operate on whatever `Close` series they're handed.

### `_spot_price` (lines 209–215)

Replaces the old `_spot_price(tk: yf.Ticker)`. Calls Alpaca's `/v2/stocks/{ticker}/trades/latest`
with `feed="iex"` and reads the `trade.p` (price) field. Raises `ValueError` if there's no trade
object or the price is missing/non-finite/non-positive — a single, simpler check than the old
two-tier `fast_info` → `history(period="5d")` fallback, since Alpaca's latest-trade endpoint is a
single reliable call rather than a client library whose shape has changed across versions.

### `_parse_occ_symbol` (lines 218–225)

New. Alpaca identifies option contracts by their OCC symbol — e.g. `AAPL261127C00180000` means
AAPL, expiring 2026-11-27, Call, strike $180.00 (the last 8 digits are the strike in thousandths of
a dollar, so `00180000 / 1000 = 180.0`). `_OCC_SYMBOL_RE` captures the three pieces positionally;
`datetime.strptime(..., "%y%m%d")` parses the 6-digit date. Raises `ValueError` on anything that
doesn't match the expected shape, which `get_implied_volatility` treats as "skip this contract"
rather than a hard failure.

### `_quote_mid` (lines 228–233)

New. Given one Alpaca option snapshot dict, pulls `latestQuote.bp` (bid price) and `.ap` (ask
price). Returns `None` (meaning "not usable") unless both are positive numbers and the market isn't
crossed (`ap >= bp`) — this filters out the empty/degenerate quotes that Alpaca's free "indicative"
feed returns for contracts nobody is actually trading. Otherwise returns the simple midpoint
`(bp + ap) / 2`.

### `_bs_price` (lines 236–246)

New — a from-scratch Black-Scholes European option pricer (no dividend yield term, since none of
this project's instruments pay a dividend adjustment relevant at option-pricing precision).
- **Degenerate case** (`t_years <= 0` or `sigma <= 0`): returns the pure intrinsic value
  (`max(S-K, 0)` for a call, `max(K-S, 0)` for a put) rather than dividing by a zero `vol_sqrt_t`.
- **Normal case**: the standard formulas
  `d1 = (ln(S/K) + (r + 0.5*sigma^2)*T) / (sigma*sqrt(T))`, `d2 = d1 - sigma*sqrt(T)`,
  `Call = S*N(d1) - K*e^{-rT}*N(d2)`, `Put = K*e^{-rT}*N(-d2) - S*N(-d1)`.

### `_implied_vol_from_price` (lines 249–270)

New — the actual IV inversion, since Alpaca gives a price, not a volatility.
- **No-arbitrage pre-check**: if the quoted `price` is at or below the option's intrinsic value,
  there's no volatility that could produce that price under Black-Scholes (any positive time value
  only ever adds to intrinsic value) — returns `nan` immediately rather than feeding a hopeless
  bracket to the solver.
- **Bracketing**: evaluates the pricing-error function `objective(sigma) = BS_price(sigma) - price`
  at `sigma=1e-4` and `sigma=5.0` (0.01% and 500% annualized vol — a generous bracket). If both
  evaluations have the same sign (`lo*hi > 0`), no root exists in that bracket, so it gives up and
  returns `nan` rather than letting `brentq` raise.
- **Solve**: `brentq(objective, 1e-4, 5.0, xtol=1e-6, maxiter=200)` — Brent's method, which combines
  bisection with faster interpolation steps, reliably finds the unique root (Black-Scholes price is
  monotonic increasing in `sigma`, so the root is unique when one exists in the bracket).
- Any unexpected exception from the solver is also caught and turned into `nan` — IV inversion
  failing for one contract should never crash the whole pipeline.

### `_fetch_option_snapshots` (lines 273–293)

New — the paginated Alpaca options-chain call. Hits
`/v1beta1/options/snapshots/{ticker}` filtered by `expiration_date_gte/lte` and
`strike_price_gte/lte`, with the same `next_page_token` pagination pattern as `_fetch_daily_bars`.
Returns the raw `{occ_symbol: snapshot_dict}` mapping Alpaca sends back; parsing/filtering is left
to the caller (`get_implied_volatility`) so this function stays a thin, testable HTTP wrapper.

### `get_implied_volatility` (lines 296–384)

The public implied-volatility function — same name, same two-element return tuple
(`(iv, "implied")` or `(hist_vol, "historical_fallback")`) as the yfinance version, but a
substantially different implementation since Alpaca requires building the "ATM call+put IV" from
raw quotes rather than reading a ready-made column.

- **New parameter**: `risk_free_rate: float = 0.0` — needed by the Black-Scholes inversion (it
  wasn't needed before, since yfinance's IV was already computed server-side). `main.py` passes
  `cfg.risk_free_rate` here so the IV inversion is discounted consistently with the rest of the
  pipeline's risk-free-rate usage (the Monte Carlo VaR drift in `var.py`).
- **Happy path** (inside the `try`):
  1. `_spot_price(ticker)` — current price, needed both to pick ATM strikes and as the Black-Scholes
     spot.
  2. **Expiry window**: `today + 20` to `today + 45` calendar days — a window that reliably contains
     at least one expiry near the 30-day target without pulling the entire chain (Alpaca's options
     universe can have many expiries per underlying).
  3. **Strike window**: `spot * 0.85` to `spot * 1.15` — ±15% of spot, comfortably bracketing the
     at-the-money strike while keeping the response small (this mirrors the strike-window pattern
     already used in `iv-surface-app/alpaca_data.py` for the same reason).
  4. `_fetch_option_snapshots(...)` — the raw snapshot dict; `if not snapshots: raise ValueError(...)`
     if the underlying has no listed contracts in that window at all (e.g. a ticker with no options
     market).
  5. **Parse and filter**: for each `(symbol, snapshot)`, decode the OCC symbol (skip on failure)
     and compute its quote midpoint via `_quote_mid` (skip if `None` or non-positive). Surviving
     contracts are collected into a flat list of `{exp, cp, strike, mid}` dicts. `if not contracts:
     raise ValueError(...)` if nothing survived this filter.
  6. **Pick the expiry**: `min(expiries, key=lambda e: abs((e - today).days - TARGET_EXPIRY_DAYS))`
     — the expiry whose calendar-day distance from today is closest to 30, exactly like the old
     `_closest_expiry` helper, just operating on the expiries actually present in the filtered
     contract list instead of a separate API call.
  7. **Pick ATM strikes and invert to IV**: for each option type `"C"` and `"P"` independently,
     filters to that expiry+type, takes the contract with `min(..., key=lambda c: abs(c["strike"] -
     spot))` (closest strike to spot — the "at the money" selection), and inverts its mid price to
     IV via `_implied_vol_from_price`. Only finite, positive IVs are kept in `ivs`. This naturally
     handles the case where only the call or only the put has a usable quote at that expiry — the
     final average is over whichever of `{call IV, put IV}` actually computed successfully, rather
     than requiring both (a case the yfinance version didn't need to handle, since a Yahoo chain
     either had both sides' IV or the whole lookup was abandoned).
  8. `if not ivs: raise ValueError(...)` if neither side produced a usable IV; otherwise
     `iv = mean(ivs)` and a final finite/positive sanity check before returning `(iv, "implied")`.
- **Except branch** — identical pattern to the yfinance version: catches any exception from the
  entire happy path in one place, prints a `rich` warning naming the ticker and the exception
  type/message, and falls through (no `return` inside `except`) to the fallback code below it.
- **Fallback** — unchanged: uses `fallback_prices` if supplied (avoiding a second price download),
  otherwise calls `get_price_history` itself, and returns
  `(historical_volatility(fallback_prices), "historical_fallback")`.

### `fetch_histories`, `align_prices`, `build_price_panel`, `synthetic_price_panel` (lines 387–475)

Byte-identical to the yfinance version — none of these ever called into yfinance directly; they
only call `get_price_history`/`align_prices`, which is where the data-source swap is fully
contained. See the earlier description of each (batch per-ticker fetch with per-ticker error
isolation; outer-join + limited forward-fill + dropna alignment with an actionable short-history
error message; strict all-or-nothing wrapper; and the network-free synthetic OU price generator
for `--offline-demo`).

## What changed vs. the original yfinance version

| Aspect | yfinance (before) | Alpaca (now) |
|---|---|---|
| Price bars | `yf.Ticker(t).history(...)` | `GET /v2/stocks/{t}/bars` (paginated, `adjustment=all`, `feed=iex`) |
| Spot price | `fast_info` → 5-day history fallback | `GET /v2/stocks/{t}/trades/latest` |
| Option chain | `tk.options` + `tk.option_chain(expiry)` | `GET /v1beta1/options/snapshots/{t}` (paginated, filtered by expiry/strike window) |
| Implied vol | Read directly from Yahoo's `impliedVolatility` column | Quote midpoint inverted to IV via a local Black-Scholes pricer + `scipy.optimize.brentq` |
| Credentials | None needed | `ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY`, env-first, falling back to this user's existing paper-trading secrets files |
| Dependency | `yfinance` | `scipy` only (already a dependency for `ou.py`); no new package |
| Public function signatures | — | Unchanged, except `get_implied_volatility` gained an optional `risk_free_rate` parameter |

Every other module (`var.py`, `ou.py`, `simulate.py`, `report.py`, `main.py`, `app.py`, both test
files) is unaffected — this was deliberately kept to a single-module swap.
