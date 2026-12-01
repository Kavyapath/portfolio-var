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

    Data are cached at ``cache_dir/{TICKER}_{lookback_days}.parquet``; the cache is reused when the
    file is less than one day old (file-modification timestamp), otherwise it is re-downloaded.

    ``lookback_days`` is in *trading* days. We request ``lookback_days * 365/252 + 15`` calendar days
    from Alpaca and keep the final ``lookback_days + 1`` rows (``+1`` so that there are exactly
    ``lookback_days`` returns).

    Returns:
        DataFrame with a tz-naive ``DatetimeIndex`` named ``Date`` and a ``Close`` column.

    Raises:
        ValueError: if Alpaca returns no data (bad, delisted or unreachable ticker).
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
    """At-the-money ~30-day implied volatility (annualized) for ``ticker``.

    Procedure:
        1. get the current spot via Alpaca's latest-trade endpoint;
        2. pull every listed option contract expiring 20-45 calendar days out, strikes within +-15% of
           spot, via Alpaca's options-snapshot endpoint (``/v1beta1/options/snapshots/{ticker}``);
        3. pick the expiry whose calendar-day distance from today is closest to 30 days;
        4. among that expiry's contracts, take the call and the put with strike closest to spot and a
           valid two-sided quote;
        5. invert each quote's bid/ask midpoint to Black-Scholes implied volatility and average the
           call and put IV (if only one side has a valid quote, use that one alone).

    Alpaca's free "indicative" options feed quotes contracts nobody is necessarily trading, so quotes
    with no bid, no ask, or a crossed/degenerate market are skipped (see ``_quote_mid``); an IV
    inversion that falls outside the no-arbitrage price range for its strike is also skipped
    (see ``_implied_vol_from_price``).

    On *any* failure (no listed contracts, no valid quotes, network error) a rich warning is printed
    and the annualized historical volatility ``std(log_returns) * sqrt(252)`` is returned.

    Args:
        ticker: symbol.
        fallback_prices: optional close-price series to use for the historical fallback (avoids a
            second download); if omitted, ``get_price_history`` is called.
        lookback_days, cache_dir: used only when ``fallback_prices`` is None.
        risk_free_rate: annual rate used to discount strikes in the Black-Scholes inversion.

    Returns:
        ``(iv, "implied")`` or ``(hist_vol, "historical_fallback")``.
    """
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
    """Fetch each ticker independently.

    Returns:
        ``(series_by_ticker, errors_by_ticker)`` — tickers that failed (empty data, network error) or
        have fewer than ``MIN_OVERLAP_ROWS`` rows are reported in ``errors`` instead of raising.
    """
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
    """Align close series on dates: outer-join, forward-fill gaps of <= 3 days, then drop NaN rows.

    After forward-filling small holidays/halts, dropping remaining NaN rows is equivalent to an inner
    join on the dates where every ticker trades.

    Raises:
        ValueError: if fewer than ``MIN_OVERLAP_ROWS`` overlapping rows remain; names the tickers with
            the shortest histories as the likely culprits.
    """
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
    """Aligned adjusted-close DataFrame (columns = tickers, index = common trading dates).

    Raises:
        ValueError: naming any ticker with empty/missing data, or the short-history ticker(s) if fewer
            than ~30 overlapping rows remain.
    """
    good, errors = fetch_histories(tickers, lookback_days, cache_dir)
    if errors:
        detail = "; ".join(f"{t}: {msg}" for t, msg in errors.items())
        raise ValueError(f"Failed to load ticker(s) {', '.join(errors)} -> {detail}")
    return align_prices(good)[list(tickers)]


def synthetic_price_panel(
    tickers: list[str], n_days: int, seed: int | None = 0
) -> pd.DataFrame:
    """Offline demo data: correlated prices where each log-price is an OU process plus a small trend.

    Used by ``main.py --offline-demo`` so the full pipeline can be exercised without network access.
    """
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
