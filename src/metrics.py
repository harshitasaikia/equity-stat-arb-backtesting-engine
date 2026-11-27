"""Performance and risk metrics.

Conventions
-----------
* Inputs are DAILY simple returns r_t (as produced by the backtester).
* Annualisation uses P = 252 trading days per year.
* The annual risk-free rate rf is converted to a daily rate GEOMETRICALLY:
      rf_daily = (1 + rf)^(1/P) - 1
  and that same daily rate is used everywhere (Sharpe, Sortino, alpha/beta).
* Standard deviations are sample standard deviations (divide by n - 1).

Robustness
----------
Empty input, too few observations or zero volatility never crash and never
return a misleading number: the metric is NaN and a warning is logged.

In-sample vs out-of-sample
--------------------------
``in_out_sample_table`` puts training-period and test-period metrics in
separate columns. Only the TEST column is a genuine out-of-sample result:
the pairs and hedge ratios were chosen using the training period, so
training-period performance is flattered by construction.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from config.settings import TRADING_DAYS_PER_YEAR
from src.backtester import BacktestResult

logger = logging.getLogger(__name__)

IN_SAMPLE_COLUMN = "In-sample (train, used for fitting)"
OUT_OF_SAMPLE_COLUMN = "Out-of-sample (test, genuine)"

NAN = float("nan")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_returns(returns: pd.Series, name: str = "returns") -> pd.Series:
    if not isinstance(returns, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(returns).__name__}.")
    if returns.isna().any():
        raise ValueError(f"{name} contains NaN; returns must be complete.")
    return returns.astype(float)


def _enough(returns: pd.Series, minimum: int, metric: str) -> bool:
    if len(returns) < minimum:
        logger.warning("%s: need at least %d observation(s), got %d; returning NaN.", metric, minimum, len(returns))
        return False
    return True


def daily_risk_free(rf_annual: float, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Convert an annual risk-free rate to a daily rate.

    Formula:
        rf_daily = (1 + rf_annual)^(1/P) - 1
    Example: 5% a year -> about 0.0194% a day; compounding 252 such days gives back 5%.
    """
    if rf_annual <= -1:
        raise ValueError(f"rf_annual must be > -100%, got {rf_annual}.")
    return (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0


# ---------------------------------------------------------------------------
# Return and risk metrics
# ---------------------------------------------------------------------------

def total_return(returns: pd.Series) -> float:
    """Cumulative return over the whole period.

    Formula:
        TR = prod_t (1 + r_t) - 1
    """
    returns = _clean_returns(returns)
    if not _enough(returns, 1, "total_return"):
        return NAN
    return float(np.prod(1.0 + returns.to_numpy()) - 1.0)


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compound annual growth rate: the constant yearly return giving the same result.

    Formula:
        CAGR = (1 + TR)^(P / n) - 1        n = number of daily returns
    """
    returns = _clean_returns(returns)
    if not _enough(returns, 1, "cagr"):
        return NAN
    growth = 1.0 + total_return(returns)
    if growth <= 0:
        logger.warning("cagr: the portfolio lost 100%% or more; returning NaN.")
        return NAN
    return float(growth ** (periods_per_year / len(returns)) - 1.0)


def annualized_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualised standard deviation of daily returns.

    Formula:
        vol = std(r) * sqrt(P)        (sample std)
    """
    returns = _clean_returns(returns)
    if not _enough(returns, 2, "annualized_volatility"):
        return NAN
    return float(returns.std(ddof=1) * math.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, rf_annual: float = 0.0, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> float:
    """Annualised Sharpe ratio: average excess return per unit of total volatility.

    Formula:
        e_t = r_t - rf_daily
        Sharpe = mean(e) / std(e) * sqrt(P)
    NaN (with a warning) if fewer than 2 returns or std(e) == 0.
    """
    returns = _clean_returns(returns)
    if not _enough(returns, 2, "sharpe_ratio"):
        return NAN
    excess = returns - daily_risk_free(rf_annual, periods_per_year)
    std = excess.std(ddof=1)
    if not std > 1e-15:
        logger.warning("sharpe_ratio: zero volatility; returning NaN.")
        return NAN
    return float(excess.mean() / std * math.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, rf_annual: float = 0.0, periods_per_year: int = TRADING_DAYS_PER_YEAR
) -> float:
    """Annualised Sortino ratio: like Sharpe, but only DOWNSIDE volatility counts.

    Formula:
        e_t = r_t - rf_daily
        downside deviation DD = sqrt( mean( min(e_t, 0)^2 ) )     (over all n days)
        Sortino = mean(e) / DD * sqrt(P)
    NaN (with a warning) if fewer than 2 returns or there are no negative excess returns.
    """
    returns = _clean_returns(returns)
    if not _enough(returns, 2, "sortino_ratio"):
        return NAN
    excess = returns - daily_risk_free(rf_annual, periods_per_year)
    downside = math.sqrt(float(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2)))
    if not downside > 1e-15:
        logger.warning("sortino_ratio: no downside deviation; returning NaN.")
        return NAN
    return float(excess.mean() / downside * math.sqrt(periods_per_year))


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drop from the running peak of the wealth curve (0 at a new high, negative below it).

    Formula:
        W_t = prod_{s<=t} (1 + r_s),   W_{-1} = 1 (starting wealth)
        DD_t = W_t / max(W_{-1}, ..., W_t) - 1
    """
    returns = _clean_returns(returns)
    wealth = np.cumprod(1.0 + returns.to_numpy())
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    return pd.Series(wealth / peak - 1.0, index=returns.index, name="drawdown")


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough loss (a negative number, e.g. -0.25 = -25%).

    Formula:
        MDD = min_t DD_t
    """
    returns = _clean_returns(returns)
    if not _enough(returns, 1, "max_drawdown"):
        return NAN
    return float(drawdown_series(returns).min())


def calmar_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """CAGR divided by the size of the maximum drawdown.

    Formula:
        Calmar = CAGR / |MDD|
    NaN (with a warning) if there was no drawdown.
    """
    mdd = max_drawdown(returns)
    if math.isnan(mdd) or mdd == 0:
        logger.warning("calmar_ratio: no drawdown; returning NaN.")
        return NAN
    return float(cagr(returns, periods_per_year) / abs(mdd))


# ---------------------------------------------------------------------------
# Relative to a benchmark
# ---------------------------------------------------------------------------

def _align(returns: pd.Series, benchmark: pd.Series) -> tuple[pd.Series, pd.Series]:
    returns = _clean_returns(returns)
    benchmark = _clean_returns(benchmark, "benchmark")
    common = returns.index.intersection(benchmark.index)
    if len(common) < len(returns):
        logger.info("Benchmark comparison uses %d of %d dates (common dates only).", len(common), len(returns))
    return returns.loc[common], benchmark.loc[common]


def beta_alpha(
    returns: pd.Series,
    benchmark: pd.Series,
    rf_annual: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Beta and alpha versus a benchmark, by OLS on daily EXCESS returns.

    Formula:
        (r_t - rf_daily) = alpha_daily + beta * (b_t - rf_daily) + u_t
        beta  = cov(x, y) / var(x)            x = benchmark excess, y = strategy excess
        alpha_daily = mean(y) - beta * mean(x)
        alpha_annualized = alpha_daily * P    (simple scaling, labelled as such)

    Returns:
        {"beta", "alpha_daily", "alpha_annualized"}; all NaN (with a warning)
        if fewer than 3 common dates or the benchmark has zero variance.
    """
    nan_result = {"beta": NAN, "alpha_daily": NAN, "alpha_annualized": NAN}
    r, b = _align(returns, benchmark)
    if not _enough(r, 3, "beta_alpha"):
        return nan_result
    rf_d = daily_risk_free(rf_annual, periods_per_year)
    y, x = r.to_numpy() - rf_d, b.to_numpy() - rf_d
    var_x = np.var(x, ddof=1)
    if not var_x > 1e-20:
        logger.warning("beta_alpha: benchmark has zero variance; returning NaN.")
        return nan_result
    beta = float(np.cov(x, y, ddof=1)[0, 1] / var_x)
    alpha_daily = float(y.mean() - beta * x.mean())
    return {"beta": beta, "alpha_daily": alpha_daily, "alpha_annualized": alpha_daily * periods_per_year}


def correlation(returns: pd.Series, benchmark: pd.Series) -> float:
    """Pearson correlation of daily returns with the benchmark (in [-1, 1])."""
    r, b = _align(returns, benchmark)
    if not _enough(r, 3, "correlation"):
        return NAN
    if r.std() == 0 or b.std() == 0:
        logger.warning("correlation: zero variance; returning NaN.")
        return NAN
    return float(r.corr(b))


# ---------------------------------------------------------------------------
# Trading activity
# ---------------------------------------------------------------------------

def win_rate(trades: pd.DataFrame) -> float:
    """Share of COMPLETED trades with positive P&L (open trades are excluded).

    Formula:
        win rate = #(closed trades with pnl > 0) / #(closed trades)
    """
    if trades is None or trades.empty:
        logger.warning("win_rate: no trades; returning NaN.")
        return NAN
    closed = trades[trades["status"] == "closed"]
    if closed.empty:
        logger.warning("win_rate: no completed trades; returning NaN.")
        return NAN
    return float((closed["pnl"] > 0).mean())


def annualized_turnover(result: BacktestResult, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """How many times per year the portfolio's value is traded.

    Formula:
        turnover = (sum of traded notional / average portfolio value) * (P / n)
    Example: 4.0 means $4 traded per $1 of capital per year.
    """
    daily = result.daily
    if daily.empty:
        logger.warning("annualized_turnover: empty result; returning NaN.")
        return NAN
    avg_value = daily["value"].mean()
    if not avg_value > 0:
        logger.warning("annualized_turnover: non-positive average value; returning NaN.")
        return NAN
    return float(daily["turnover"].sum() / avg_value * periods_per_year / len(daily))


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------

def compute_metrics(
    result: BacktestResult,
    benchmark_returns: pd.Series | None = None,
    rf_annual: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """All metrics for one backtest, as an ordered dict (metric name -> value).

    Benchmark-relative metrics are NaN if ``benchmark_returns`` is None.
    """
    r = result.returns
    rel = (
        beta_alpha(r, benchmark_returns, rf_annual, periods_per_year)
        if benchmark_returns is not None
        else {"beta": NAN, "alpha_daily": NAN, "alpha_annualized": NAN}
    )
    trades = result.trades
    n_closed = int((trades["status"] == "closed").sum()) if not trades.empty else 0
    n_open = int((trades["status"] == "open").sum()) if not trades.empty else 0
    return {
        "Start": result.daily.index[0].strftime("%Y-%m-%d") if len(r) else "",
        "End": result.daily.index[-1].strftime("%Y-%m-%d") if len(r) else "",
        "Trading days": len(r),
        "Total return": total_return(r),
        "CAGR": cagr(r, periods_per_year),
        "Annualized volatility": annualized_volatility(r, periods_per_year),
        "Sharpe ratio": sharpe_ratio(r, rf_annual, periods_per_year),
        "Sortino ratio": sortino_ratio(r, rf_annual, periods_per_year),
        "Max drawdown": max_drawdown(r),
        "Calmar ratio": calmar_ratio(r, periods_per_year),
        "Beta vs benchmark": rel["beta"],
        "Alpha (daily)": rel["alpha_daily"],
        "Alpha (annualized, daily x 252)": rel["alpha_annualized"],
        "Correlation vs benchmark": correlation(r, benchmark_returns) if benchmark_returns is not None else NAN,
        "Total transaction costs ($)": float(result.daily["transaction_costs"].sum()),
        "Total borrow costs ($)": float(result.daily["borrow_costs"].sum()),
        "Annualized turnover (x capital)": annualized_turnover(result, periods_per_year),
        "Completed trades": n_closed,
        "Open trades at end": n_open,
        "Win rate (completed trades)": win_rate(trades),
    }


def in_out_sample_table(
    in_sample: BacktestResult,
    out_of_sample: BacktestResult,
    benchmark_in: pd.Series | None = None,
    benchmark_out: pd.Series | None = None,
    rf_annual: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Metrics table with separate in-sample and out-of-sample columns.

    Only the out-of-sample column is a genuine test: parameters and pair
    selection were fitted on the in-sample period.
    """
    return pd.DataFrame({
        IN_SAMPLE_COLUMN: compute_metrics(in_sample, benchmark_in, rf_annual, periods_per_year),
        OUT_OF_SAMPLE_COLUMN: compute_metrics(out_of_sample, benchmark_out, rf_annual, periods_per_year),
    })
