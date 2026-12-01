"""CLI entrypoint: implied-volatility portfolio VaR.

Examples:
    python main.py                                   # uses portfolio.yaml
    python main.py --tickers AAPL MSFT --amounts 5000 5000 --lookback-days 400 --n-paths 2000
    python main.py --config my_portfolio.yaml --confidence 0.975 --horizons 1 5 10 --seed 7
    python main.py --offline-demo                    # synthetic data, no network needed

Educational risk analysis tool — NOT investment advice.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rich.console import Console

from src import data, report, var

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "portfolio.yaml"
CACHE_DIR = ROOT / "cache"
REPORTS_DIR = ROOT / "reports"


@dataclass
class Config:
    tickers: list[str]
    amounts: list[float]
    confidence_levels: list[float] = field(default_factory=lambda: [0.95, 0.99])
    horizons: list[int] = field(default_factory=lambda: [1, 10])
    lookback_days: int = 504
    n_paths: int = 10_000
    risk_free_rate: float = 0.04
    seed: int | None = None

    def validate(self) -> None:
        if not self.tickers:
            raise ValueError("No tickers given.")
        if len(self.tickers) != len(self.amounts):
            raise ValueError(f"{len(self.tickers)} tickers but {len(self.amounts)} amounts.")
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("Duplicate tickers in portfolio.")
        if any(a < 0 for a in self.amounts) or sum(self.amounts) <= 0:
            raise ValueError("Amounts must be non-negative with a positive total.")
        if any(not 0.5 < c < 1 for c in self.confidence_levels):
            raise ValueError("Confidence levels must be in (0.5, 1), e.g. 0.95.")
        if any(h < 1 for h in self.horizons):
            raise ValueError("Horizons must be positive integers (trading days).")
        if self.lookback_days < 60:
            raise ValueError("lookback_days must be at least 60.")
        if self.n_paths < 100:
            raise ValueError("n_paths must be >= 100.")


def load_yaml_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {path} must contain a mapping.")
    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Implied-vol portfolio VaR analysis (educational, not advice)."
    )
    p.add_argument("--tickers", nargs="+", help="Ticker symbols, e.g. AAPL MSFT NVDA")
    p.add_argument("--amounts", nargs="+", type=float, help="Dollar amount per ticker (same order)")
    p.add_argument("--config", type=Path, default=None,
                   help="YAML config (default portfolio.yaml when --tickers/--amounts are omitted)")
    p.add_argument("--confidence", nargs="+", type=float, default=None, help="default 0.95 0.99")
    p.add_argument("--horizons", nargs="+", type=int, default=None, help="trading days, default 1 10")
    p.add_argument("--lookback-days", type=int, default=None, help="trading days of history (default 504)")
    p.add_argument("--n-paths", type=int, default=None, help="Monte Carlo VaR paths (default 10000)")
    p.add_argument("--rf-rate", type=float, default=None, help="annual risk-free rate (default 0.04)")
    p.add_argument("--seed", type=int, default=None, help="random seed")
    p.add_argument("--no-html", action="store_true", help="skip writing the HTML report")
    p.add_argument("--offline-demo", action="store_true",
                   help="use synthetic prices (no network); IV falls back to historical vol")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    """Merge YAML config (if used) with CLI overrides; CLI values win."""
    cfg: dict = {}
    config_path = args.config
    if config_path is None and not (args.tickers and args.amounts):
        config_path = DEFAULT_CONFIG
    if config_path is not None:
        if not Path(config_path).exists():
            raise ValueError(f"Config file not found: {config_path}")
        cfg = load_yaml_config(Path(config_path))

    overrides = {
        "tickers": args.tickers, "amounts": args.amounts, "confidence_levels": args.confidence,
        "horizons": args.horizons, "lookback_days": args.lookback_days, "n_paths": args.n_paths,
        "risk_free_rate": args.rf_rate, "seed": args.seed,
    }
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if "tickers" not in cfg or "amounts" not in cfg:
        raise ValueError("Provide --tickers and --amounts, or a config file with 'tickers' and 'amounts'.")
    known = set(Config.__dataclass_fields__)
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    cfg["tickers"] = [str(t).upper().strip() for t in cfg["tickers"]]
    cfg["amounts"] = [float(a) for a in cfg["amounts"]]
    config = Config(**cfg)
    config.validate()
    return config


def run_pipeline(cfg: Config, console: Console | None = None, offline_demo: bool = False) -> dict:
    """Full VaR analysis. Bad tickers are skipped with a message; raises only if nothing usable remains.

    Returns:
        dict with ``var_results``, ``skipped`` ({ticker: reason}), ``prices`` (aligned panel) and ``config``.
    """
    console = console or Console()
    amounts_in = dict(zip(cfg.tickers, cfg.amounts))
    skipped: dict[str, str] = {}

    # ---- 1. prices -----------------------------------------------------------------------------
    if offline_demo:
        console.print("[bold yellow]Offline demo mode: using synthetic prices, not market data.[/bold yellow]")
        prices = data.synthetic_price_panel(cfg.tickers, cfg.lookback_days, seed=cfg.seed or 0)
    else:
        with console.status("Downloading price history..."):
            good, errors = data.fetch_histories(cfg.tickers, cfg.lookback_days, CACHE_DIR)
        for t, msg in errors.items():
            console.print(f"[bold red]Skipping {t}[/bold red]: {msg}")
        skipped.update(errors)
        if not good:
            raise RuntimeError("All tickers failed to load; nothing to analyze.")
        try:
            prices = data.align_prices(good)
        except ValueError as exc:
            # Drop the shortest-history ticker(s) one at a time until the overlap is long enough.
            console.print(f"[bold red]Alignment problem[/bold red]: {exc}")
            remaining = dict(good)
            while True:
                shortest = min(remaining, key=lambda t: len(remaining[t]))
                skipped[shortest] = "history too short to overlap with the rest of the portfolio"
                console.print(f"[yellow]Dropping {shortest} (shortest history) and retrying.[/yellow]")
                del remaining[shortest]
                if not remaining:
                    raise RuntimeError("No tickers with sufficient overlapping history.") from exc
                try:
                    prices = data.align_prices(remaining)
                    break
                except ValueError:
                    continue
    tickers = [t for t in cfg.tickers if t in prices.columns]
    prices = prices[tickers]
    log_ret = np.log(prices / prices.shift(1)).dropna()

    # ---- 2. implied vols -------------------------------------------------------------------------
    iv: dict[str, float] = {}
    iv_src: dict[str, str] = {}
    for t in tickers:
        if offline_demo:
            iv[t], iv_src[t] = data.historical_volatility(prices[t]), "historical_fallback"
            continue
        with console.status(f"Fetching option chain for {t}..."):
            iv[t], iv_src[t] = data.get_implied_volatility(
                t, fallback_prices=prices[t], risk_free_rate=cfg.risk_free_rate
            )
    iv_series = pd.Series(iv)

    # ---- 3. VaR ------------------------------------------------------------------------------------
    amounts = {t: amounts_in[t] for t in tickers}
    weights = var.compute_weights(amounts)
    portfolio_value = float(sum(amounts.values()))
    if skipped:
        console.print(f"[yellow]Portfolio re-normalized over {tickers}: value {portfolio_value:,.2f}[/yellow]")
    var_results = var.run_full_var_analysis(
        prices, log_ret, weights, iv_series, portfolio_value, cfg.confidence_levels, cfg.horizons,
        cfg.n_paths, cfg.risk_free_rate, cfg.seed, iv_sources=iv_src,
    )

    return {"var_results": var_results, "skipped": skipped, "prices": prices, "config": cfg}


def main(argv: list[str] | None = None) -> int:
    console = Console()
    args = parse_args(argv)
    try:
        cfg = build_config(args)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        console.print(f"[bold red]Invalid configuration:[/bold red] {exc}")
        return 2

    console.print(f"[bold]Portfolio:[/bold] {dict(zip(cfg.tickers, cfg.amounts))}")
    try:
        res = run_pipeline(cfg, console, offline_demo=args.offline_demo)
    except Exception as exc:
        console.print(f"[bold red]Analysis failed:[/bold red] {exc}")
        return 1

    report.build_rich_console_report(res["var_results"], console)
    if not args.no_html:
        path = report.build_html_report(res["var_results"], REPORTS_DIR)
        console.print(f"[bold green]HTML report written:[/bold green] {path}")
    if res["skipped"]:
        console.print(f"[yellow]Skipped tickers:[/yellow] {res['skipped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
