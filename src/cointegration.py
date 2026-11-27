"""Pair statistics: correlation, Engle-Granger cointegration test, OLS hedge
ratio, spread, ADF diagnostic, half-life, and the pre-decided pair-selection
rule.

Training data only
------------------
Everything that is *estimated* here (alpha, beta, test statistics, the
selection itself) must use training-period data only. ``analyze_pair`` and
``select_pairs`` take the full price table plus the training dates and slice
the training window themselves. Passing more (test-period) data in therefore
cannot change any estimate; a test checks this. ``compute_spread`` is the
only function meant to be applied to test data, and it uses the alpha and
beta that were fixed on training data.

Direction matters (Engle-Granger is asymmetric)
-----------------------------------------------
For a pair (A, B) we always regress A on B:  A_t = alpha + beta * B_t + e_t.
Regressing B on A instead gives a different beta and a (usually slightly)
different test result. We use the configured order and never "try both"
(trying both and picking the better one would be a small form of
data-snooping).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint

from config.settings import EXPLORATORY_LABEL

logger = logging.getLogger(__name__)

# Fewer observations than this and the tests/regressions are not meaningful.
MIN_OBSERVATIONS = 30

STATUS_PASSED = "passed"
STATUS_EXPLORATORY = EXPLORATORY_LABEL   # "failed cointegration threshold: exploratory"
STATUS_NOT_SELECTED = "not selected"


# ---------------------------------------------------------------------------
# Result containers (plain dataclasses: just named fields, no behaviour)
# ---------------------------------------------------------------------------

@dataclass
class EngleGrangerResult:
    """Output of the Engle-Granger cointegration test.

    statistic: the test statistic (more negative = stronger evidence).
    pvalue: probability of a statistic at least this negative IF the pair
        were NOT cointegrated. Small p-value -> evidence of cointegration.
    critical_values: {"1%", "5%", "10%"} -> MacKinnon Engle-Granger critical
        values. statistic < critical_values["5%"] <=> reject at 5%.
    """

    statistic: float
    pvalue: float
    critical_values: dict[str, float]


@dataclass
class HedgeRatioResult:
    """OLS fit of A_t = alpha + beta * B_t + e_t on training data.

    Caveat: the standard errors are the usual OLS ones, which assume the
    residuals are independent from day to day. Spread residuals are
    autocorrelated, so these standard errors are too small (overconfident).
    Report them, but don't use them for formal inference.
    """

    alpha: float
    beta: float
    r_squared: float
    alpha_se: float          # standard error of alpha
    beta_se: float           # standard error of beta
    residuals: pd.Series     # e_t = A_t - alpha - beta * B_t (the training spread)


@dataclass
class AdfResult:
    """Output of the Augmented Dickey-Fuller unit-root test (diagnostic only)."""

    statistic: float
    pvalue: float
    critical_values: dict[str, float]
    used_lag: int
    n_obs: int


@dataclass
class PairAnalysis:
    """Everything estimated for one candidate pair on the training period."""

    ticker_a: str
    ticker_b: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    n_obs: int
    correlation: float
    engle_granger: EngleGrangerResult
    hedge: HedgeRatioResult
    spread_adf: AdfResult
    half_life: float

    @property
    def name(self) -> str:
        return f"{self.ticker_a}/{self.ticker_b}"


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _check_pair_series(a: pd.Series, b: pd.Series, min_obs: int = MIN_OBSERVATIONS) -> None:
    """Both series: pandas Series, same dates, no NaN, enough observations."""
    for name, s in (("a", a), ("b", b)):
        if not isinstance(s, pd.Series):
            raise TypeError(f"{name} must be a pandas Series, got {type(s).__name__}.")
        if s.isna().any():
            raise ValueError(f"{name} contains NaN values.")
    if not a.index.equals(b.index):
        raise ValueError("a and b must have identical dates (align them first).")
    if len(a) < min_obs:
        raise ValueError(f"Need at least {min_obs} observations, got {len(a)}.")


def _check_series(s: pd.Series, name: str, min_obs: int = MIN_OBSERVATIONS) -> None:
    if not isinstance(s, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(s).__name__}.")
    if s.isna().any():
        raise ValueError(f"{name} contains NaN values.")
    if len(s) < min_obs:
        raise ValueError(f"{name}: need at least {min_obs} observations, got {len(s)}.")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def returns_correlation(a: pd.Series, b: pd.Series) -> float:
    """Pearson correlation of daily simple returns (for comparison only).

    Formula:
        r_t = P_t / P_{t-1} - 1  for each series, then
        corr = cov(r_A, r_B) / (std(r_A) * std(r_B))      in [-1, 1]

    High correlation means the two stocks tend to move the same direction on
    the same DAY. It does NOT mean their price LEVELS stay together over time
    (that is cointegration), so it is not used for selection.
    """
    _check_pair_series(a, b)
    ra = (a / a.shift(1) - 1.0).iloc[1:]
    rb = (b / b.shift(1) - 1.0).iloc[1:]
    if ra.std() == 0 or rb.std() == 0:
        logger.warning("returns_correlation: a series has zero return variance; returning NaN.")
        return float("nan")
    return float(ra.corr(rb))


def engle_granger(a: pd.Series, b: pd.Series) -> EngleGrangerResult:
    """Engle-Granger two-step cointegration test of A on B.

    Steps (done inside statsmodels.tsa.stattools.coint):
        1. OLS: A_t = alpha + beta * B_t + e_t
        2. Unit-root (ADF-type) test on the residuals e_t.
    Null hypothesis H0: NO cointegration (the residual wanders like a random walk).
    Alternative H1: cointegrated (the residual keeps returning to its mean).

    The p-value and critical values are MacKinnon's Engle-Granger values,
    which are stricter (more negative) than plain ADF critical values, because
    step 1 already chose beta to make the residual look as stationary as
    possible.
    """
    _check_pair_series(a, b)
    statistic, pvalue, crit = coint(a, b, trend="c", autolag="aic")
    return EngleGrangerResult(
        statistic=float(statistic),
        pvalue=float(pvalue),
        critical_values={"1%": float(crit[0]), "5%": float(crit[1]), "10%": float(crit[2])},
    )


def hedge_ratio_ols(a: pd.Series, b: pd.Series) -> HedgeRatioResult:
    """OLS hedge ratio on price levels.

    Formula:
        A_t = alpha + beta * B_t + e_t
        (beta, alpha) chosen to minimise sum_t e_t^2   (ordinary least squares)

    Interpretation: "1 share of A behaves like beta shares of B plus a
    constant". A long-spread position is +1 share of A and -beta shares of B
    (scaled up in the backtester).

    statsmodels details:
        sm.add_constant(b) adds a column of 1s so the model has an intercept (alpha).
        sm.OLS(y, X).fit() returns an object with .params, .bse (standard errors),
        .rsquared and .resid.
    """
    _check_pair_series(a, b)
    X = sm.add_constant(b.rename("B"), has_constant="add")
    model = sm.OLS(a, X).fit()
    alpha, beta = float(model.params["const"]), float(model.params["B"])
    residuals = (a - alpha - beta * b).rename("spread")
    return HedgeRatioResult(
        alpha=alpha,
        beta=beta,
        r_squared=float(model.rsquared),
        alpha_se=float(model.bse["const"]),
        beta_se=float(model.bse["B"]),
        residuals=residuals,
    )


def compute_spread(a: pd.Series, b: pd.Series, alpha: float, beta: float) -> pd.Series:
    """Spread using FIXED (training) alpha and beta.

    Formula:
        S_t = A_t - alpha - beta * B_t

    Apply this to training AND test prices with the same alpha and beta.
    Re-estimating alpha/beta on test data would use future information.
    """
    _check_pair_series(a, b, min_obs=1)
    if not (math.isfinite(alpha) and math.isfinite(beta)):
        raise ValueError(f"alpha and beta must be finite, got alpha={alpha}, beta={beta}.")
    return (a - alpha - beta * b).rename("spread")


def adf_test(series: pd.Series) -> AdfResult:
    """Augmented Dickey-Fuller test (diagnostic only, NOT used to select pairs).

    Regression (lag count chosen by AIC):
        dS_t = c + gamma * S_{t-1} + sum_i phi_i * dS_{t-i} + u_t
    H0: gamma = 0 (unit root, the series wanders). H1: gamma < 0 (mean-reverting).

    Its critical values assume the series was given, not estimated. That is
    why the cointegration DECISION uses Engle-Granger instead.
    """
    _check_series(series, "series")
    statistic, pvalue, used_lag, n_obs, crit, _ = adfuller(
        series, regression="c", autolag="AIC", result_object=False
    )
    return AdfResult(
        statistic=float(statistic),
        pvalue=float(pvalue),
        critical_values={k: float(v) for k, v in crit.items()},
        used_lag=int(used_lag),
        n_obs=int(n_obs),
    )


def half_life(spread: pd.Series) -> float:
    """Half-life of mean reversion, in trading days.

    Formula:
        dS_t = c + lambda * S_{t-1} + u_t      (OLS, where dS_t = S_t - S_{t-1})
        half_life = -ln(2) / lambda

    lambda < 0 means the spread is pulled back toward its mean; the half-life
    is roughly how many days it takes for a gap to shrink by half. (This is
    the standard continuous-time approximation; the exact discrete value is
    -ln(2) / ln(1 + lambda), close to it when lambda is small.)

    Returns NaN (with a warning) if lambda >= 0: no mean reversion.
    """
    _check_series(spread, "spread")
    lagged = spread.shift(1).iloc[1:]
    delta = spread.diff().iloc[1:]
    X = sm.add_constant(lagged.rename("lag"), has_constant="add")
    lam = float(sm.OLS(delta, X).fit().params["lag"])
    if lam >= 0:
        logger.warning("half_life: lambda = %.4g >= 0 (no mean reversion); returning NaN.", lam)
        return float("nan")
    return -math.log(2) / lam


# ---------------------------------------------------------------------------
# Pair analysis and selection
# ---------------------------------------------------------------------------

def _training_slice(
    prices: pd.DataFrame, tickers: Sequence[str], train_start, train_end
) -> pd.DataFrame:
    """Return prices[tickers] restricted to [train_start, train_end] (inclusive)."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a DataFrame with one column per ticker.")
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise ValueError(f"Ticker(s) {missing} not found in prices columns {list(prices.columns)}.")
    start, end = pd.Timestamp(train_start), pd.Timestamp(train_end)
    if not start < end:
        raise ValueError(f"train_start ({start:%Y-%m-%d}) must be before train_end ({end:%Y-%m-%d}).")
    train = prices.loc[start:end, list(tickers)]
    if train.isna().any().any():
        raise ValueError("Training prices contain NaN; clean and align the data first.")
    return train


def analyze_pair(
    prices: pd.DataFrame, ticker_a: str, ticker_b: str, train_start, train_end
) -> PairAnalysis:
    """Run every training-period statistic for one pair (A regressed on B).

    Args:
        prices: wide table of (adjusted close) prices, one column per ticker.
            It may include test-period rows; they are ignored.
        ticker_a, ticker_b: the pair, in the configured order.
        train_start, train_end: training window (inclusive).
    """
    if ticker_a == ticker_b:
        raise ValueError(f"A pair needs two different tickers, got {ticker_a!r} twice.")
    train = _training_slice(prices, [ticker_a, ticker_b], train_start, train_end)
    a, b = train[ticker_a], train[ticker_b]

    eg = engle_granger(a, b)
    hedge = hedge_ratio_ols(a, b)
    analysis = PairAnalysis(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        train_start=train.index[0],   # first/last trading day actually used
        train_end=train.index[-1],
        n_obs=len(train),
        correlation=returns_correlation(a, b),
        engle_granger=eg,
        hedge=hedge,
        spread_adf=adf_test(hedge.residuals),
        half_life=half_life(hedge.residuals),
    )
    logger.info(
        "%s: EG stat %.3f, p-value %.4f, beta %.4f, half-life %.1f days (n=%d)",
        analysis.name, eg.statistic, eg.pvalue, hedge.beta, analysis.half_life, analysis.n_obs,
    )
    return analysis


def select_pairs(
    prices: pd.DataFrame,
    candidate_pairs: Sequence[tuple[str, str]],
    train_start,
    train_end,
    significance: float = 0.05,
    min_pairs: int = 2,
) -> tuple[pd.DataFrame, dict[str, PairAnalysis]]:
    """Apply the pre-decided pair-selection rule on training data.

    Rule:
        1. Run Engle-Granger on every candidate; rank by p-value (lowest first).
        2. Select every pair with p-value < significance  -> status "passed".
        3. If fewer than ``min_pairs`` passed, also select the next-best pairs
           until ``min_pairs`` are selected -> status
           "failed cointegration threshold: exploratory".
        4. All other pairs -> status "not selected".

    Returns:
        (table, analyses)
        table: one row per candidate, sorted by p-value, with columns
            pair, ticker_a, ticker_b, rank, correlation, eg_statistic,
            eg_pvalue, eg_crit_5pct, alpha, beta, beta_se, r_squared,
            half_life, adf_pvalue, n_obs, status, selected
        analyses: pair name ("A/B") -> PairAnalysis, for every candidate.
    """
    if not candidate_pairs:
        raise ValueError("candidate_pairs must not be empty.")
    if not 0 < significance < 1:
        raise ValueError(f"significance must be in (0, 1), got {significance}.")
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, int) or min_pairs < 1:
        raise ValueError(f"min_pairs must be an integer >= 1, got {min_pairs!r}.")
    names = [f"{a}/{b}" for a, b in candidate_pairs]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate candidate pairs: {names}.")

    analyses: dict[str, PairAnalysis] = {}
    rows = []
    for ticker_a, ticker_b in candidate_pairs:
        an = analyze_pair(prices, ticker_a, ticker_b, train_start, train_end)
        analyses[an.name] = an
        rows.append({
            "pair": an.name,
            "ticker_a": ticker_a,
            "ticker_b": ticker_b,
            "correlation": an.correlation,
            "eg_statistic": an.engle_granger.statistic,
            "eg_pvalue": an.engle_granger.pvalue,
            "eg_crit_5pct": an.engle_granger.critical_values["5%"],
            "alpha": an.hedge.alpha,
            "beta": an.hedge.beta,
            "beta_se": an.hedge.beta_se,
            "r_squared": an.hedge.r_squared,
            "half_life": an.half_life,
            "adf_pvalue": an.spread_adf.pvalue,
            "n_obs": an.n_obs,
        })

    # Stable sort ("mergesort") keeps the configured order for equal p-values.
    table = pd.DataFrame(rows).sort_values("eg_pvalue", kind="mergesort", na_position="last")
    table = table.reset_index(drop=True)
    table.insert(3, "rank", np.arange(1, len(table) + 1))

    passed = table["eg_pvalue"] < significance
    status = np.where(passed, STATUS_PASSED, STATUS_NOT_SELECTED).astype(object)
    n_short = min_pairs - int(passed.sum())
    if n_short > 0:
        # Table is sorted by p-value, so the first non-passing rows are the next best.
        fill_positions = np.flatnonzero(~passed.to_numpy())[:n_short]
        status[fill_positions] = STATUS_EXPLORATORY
        logger.warning(
            "Only %d pair(s) passed the %.0f%% cointegration threshold; adding %d exploratory pair(s): %s",
            int(passed.sum()), significance * 100, len(fill_positions),
            list(table.loc[fill_positions, "pair"]),
        )
    table["status"] = status
    table["selected"] = table["status"] != STATUS_NOT_SELECTED

    logger.info("Selected pairs: %s", list(table.loc[table["selected"], "pair"]))
    return table, analyses
