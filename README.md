# Equity Statistical Arbitrage & Quantitative Backtesting Engine

A from-scratch Python backtesting engine for **equity pairs trading** (statistical
arbitrage based on cointegration), with a secondary **time-series momentum** strategy
benchmarked against SPY. It covers the whole workflow: downloading and validating data,
selecting pairs with the Engle–Granger test on a training period, a stateful signal
engine, a share-based long/short backtester with transaction and borrow costs, risk
metrics reported separately in-sample and out-of-sample, a CLI and a Streamlit dashboard.

The focus is on **correctness and honest evaluation**, not on finding a profitable
strategy. On real data, the pairs strategy **lost money out-of-sample** (see
[Results](#results)), and this README explains why.

---

## Contents
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Data](#data)
- [Methodology and formulas](#methodology-and-formulas)
- [Strategy logic](#strategy-logic)
- [Execution convention](#execution-convention)
- [Bias prevention](#bias-prevention)
- [Results](#results)
- [Tests](#tests)
- [Dashboard screenshots](#dashboard-screenshots)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Project structure](#project-structure)

---

## Architecture

```mermaid
flowchart LR
    subgraph Data
        Y[Yahoo Finance<br/>yfinance, auto_adjust] --> L[data_loader.py<br/>download + CSV cache]
        S[synthetic.py<br/>seeded sample data] --> L
        L --> V[data_validation.py<br/>clean, drop invalid rows,<br/>align on common dates]
    end

    V --> C[cointegration.py<br/>Engle-Granger, OLS hedge ratio,<br/>spread, ADF, half-life,<br/>pair selection on TRAINING data]
    V --> I[indicators.py<br/>returns, rolling mean/std,<br/>z-score, momentum]

    C --> ST[strategies.py<br/>pairs state machine,<br/>momentum, buy-and-hold]
    I --> ST
    ST -->|target positions<br/>at close t| B[backtester.py<br/>execute at open t+1,<br/>costs, borrow, trade log]
    B --> M[metrics.py<br/>Sharpe, Sortino, drawdown,<br/>beta/alpha, win rate]

    M --> CLI[run_backtest.py<br/>report + CSVs]
    M --> APP[app.py<br/>Streamlit dashboard]
    CFG[config/settings.py<br/>all defaults] -.-> CLI
    CFG -.-> APP
```

All calculations live in `src/`. `run_backtest.py` coordinates the steps, and `app.py`
is UI only. Both call the same pipeline and table functions, so with default settings
they show identical numbers (checked cell by cell).

## Tech stack

Python 3.11+ (developed on 3.13), numpy, pandas, scipy, statsmodels, yfinance,
streamlit, plotly, pytest. Data is cached as CSV.

## Installation

```bash
git clone <repo-url>
cd equity-stat-arb-backtesting-engine
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
pytest                              # run the test suite (offline)
python run_backtest.py              # real-data backtest; prints the report, writes results/
python run_backtest.py --no-cache   # force fresh downloads
streamlit run app.py                # dashboard (live data or offline synthetic sample)
python scripts/make_sample_data.py  # regenerate the synthetic sample in data/sample/
```

## Data

- **Source:** Yahoo Finance via `yfinance` with `auto_adjust=True`. Open, high, low and
  close are adjusted for splits **and dividends**, so dividends are treated as
  reinvested in the price series. Yahoo can revise adjusted history, so the same
  request on different days can return slightly different numbers. Downloads are cached
  in `data/cache/` (not committed).
- **Validation:** checks that tickers are non-empty and start < end, sorts by date,
  removes duplicate timestamps with a warning, and **drops** rows with NaN or
  non-positive prices, logging each dropped ticker and date. Prices are **never** filled
  in. Tickers are aligned on the **intersection** of their trading days, and the number
  of dropped rows is reported.
- **Offline sample:** `data/sample/` holds a **synthetic** dataset (`SYN_*` tickers,
  fixed random seeds) so the tests and the dashboard run without internet. It is not
  real market data.
- **Universe:** pairs KO/PEP, JPM/BAC, XOM/CVX, V/MA, HD/LOW; momentum AAPL, MSFT,
  NVDA, GOOGL, JPM; benchmark SPY. Training period 2015-01-01 to 2022-12-31; test
  period 2023-01-01 to the latest available close.

## Methodology and formulas

| Quantity | Formula |
|---|---|
| Simple return | $r_t = P_t / P_{t-1} - 1$ |
| Log return | $\ell_t = \ln(P_t / P_{t-1})$ |
| OLS hedge ratio (training data, price levels) | $A_t = \alpha + \beta B_t + \varepsilon_t$ |
| Spread (training $\alpha, \beta$ used everywhere) | $S_t = A_t - \alpha - \beta B_t$ |
| Rolling z-score (window $w = 60$, includes day $t$) | $z_t = \dfrac{S_t - \text{mean}_w(S)_t}{\text{std}_w(S)_t}$ |
| Half-life of mean reversion | $\Delta S_t = c + \lambda S_{t-1} + u_t$, half-life $= -\ln 2 / \lambda$ (NaN if $\lambda \ge 0$) |
| Daily risk-free rate | $r_f^{d} = (1 + r_f)^{1/252} - 1$ |
| Sharpe ratio | $\dfrac{\text{mean}(r - r_f^d)}{\text{std}(r - r_f^d)}\sqrt{252}$ |
| Sortino ratio | $\dfrac{\text{mean}(r - r_f^d)}{\sqrt{\text{mean}(\min(r - r_f^d, 0)^2)}}\sqrt{252}$ |
| Drawdown | $DD_t = W_t / \max_{s \le t} W_s - 1$; max drawdown $= \min_t DD_t$ |
| Beta and alpha vs SPY | OLS: $(r_t - r_f^d) = \alpha + \beta (b_t - r_f^d) + u_t$; annualized alpha $= 252\,\alpha$ |

- **Engle–Granger test** (`statsmodels.tsa.stattools.coint`): OLS of A on B, then a
  unit-root test on the residuals using MacKinnon's Engle–Granger critical values. The
  null hypothesis is *no cointegration*. A pair passes if p < 0.05. Plain ADF critical
  values are *not* used for this decision, because the residuals come from a fitted
  regression. The test is asymmetric, so A is always regressed on B in the configured
  order.
- **ADF test on the spread** is reported as a diagnostic only.
- **Correlation vs cointegration:** daily return correlation is shown for comparison
  only. Correlation measures whether two stocks move the same way on the same day;
  cointegration asks whether the *gap* between their price levels keeps returning to a
  stable mean. In the results, JPM/BAC has the highest correlation (0.918) but fails
  the test.
- **Price levels vs log prices:** the hedge ratio is estimated on price levels, so the
  position is "1 share of A against β shares of B". Regressing log prices is a common
  alternative that gives a ratio of percentage moves instead.

## Strategy logic

**Pair selection (fixed in advance).** Run Engle–Granger on all five candidates using
training data only and rank them by p-value. Trade every pair with p < 0.05. If fewer
than two pass, add the next-best pairs up to two, labelled
`failed cointegration threshold: exploratory`. Pairs with β ≤ 0 are not traded and are
reported as skipped. Capital is split equally among the traded pairs.

**Pairs signal: an explicit state machine** (+1 long spread = long A / short B,
−1 short spread, 0 flat):

| State | Condition | Action |
|---|---|---|
| Flat | $-4 \le z < -2$ | enter long spread |
| Flat | $2 < z \le 4$ | enter short spread |
| Long | $z \ge 0$ | exit (`exit_mean_reversion`) |
| Long | $z < -4$ | stop-loss (`exit_stop`), then blocked |
| Short | $z \le 0$ | exit (`exit_mean_reversion`) |
| Short | $z > 4$ | stop-loss (`exit_stop`), then blocked |
| Blocked | until $\lvert z \rvert < 2$ | no re-entry |

Further rules:
- No entry while |z| > 4.
- No same-day flip from long to short.
- Stops are directional: a move in the position's favour exits as mean reversion.
- If z is NaN (warm-up), no entry is made and an open position is held.

**Sizing.** At entry, choose n so that $n \cdot open_A + \beta n \cdot open_B$ equals the
gross exposure (1.0 × the sub-account's equity at the previous close). Share counts are
then **fixed until exit**, so dollar weights drift. Fractional shares are allowed.

**Momentum.** Each of five equal sleeves holds its stock when its 60-day trailing return
is positive and holds cash otherwise. Long-only; cash from an "off" sleeve is not
redistributed. **Benchmark:** SPY buy-and-hold with identical execution and cost
assumptions. The pairs strategy is long-short, so its benchmark is **cash at the
risk-free rate**, together with its beta and correlation to SPY, not SPY buy-and-hold.

**Costs.**
- Transaction cost: 10 bp × |shares traded| × execution price, on **every leg** of every
  trade.
- Borrow fee: 0.50%/252 per day on the value of short shares at the close.
- Cash and short-sale proceeds earn 0%. Margin is not modelled.

## Execution convention

- Signals use information up to the **close of day t**.
- Trades execute at the **adjusted open of day t+1**.
- Positions are marked to market at each day's close.
- A strategy therefore earns nothing before its trade executes. The overnight move from
  close t to open t+1 is not captured, and a signal on the last day never executes.

## Bias prevention

- **No look-ahead in indicators or signals.** Every rolling window is trailing and
  includes day t only. A test changes all prices after day t and checks that every
  signal on or before t is unchanged.
- **No same-bar execution.** A test shows zero P&L before the first execution date and
  that the close-to-open gap is not earned.
- **Train/test separation.** α, β, the Engle–Granger results and the pair selection
  depend only on 2015–2022 data. Tests show they are identical whether or not test-period
  data is passed in, and that wrecking test-period prices changes nothing.
- **Fixed parameters.** All parameters are set in `config/settings.py` before the real
  run. Nothing was tuned after seeing results.
- **Separate periods.** Each period's backtest starts flat with full capital. A position
  open at the end of training is not carried into the test period.

## Results

The output below is copied unedited from `python run_backtest.py`, run on
**2026-11-27** with all default parameters (cached Yahoo data through 2026-11-25).
Earlier runs that day produced identical numbers.

```text
====================================================================================================
EQUITY STAT-ARB BACKTEST REPORT (real Yahoo Finance data, adjusted prices)
Run date: 2026-11-27 06:15
====================================================================================================
Data: 2015-01-02 to 2026-11-25, 2993 common trading days, 15 tickers
In-sample (training):    2015-01-02 to 2022-12-30 (2014 days)
Out-of-sample (test):    2023-01-03 to 2026-11-25 (979 days)
Capital $100,000 | costs 10 bp per leg | borrow 0.50%/yr | risk-free 0.00%/yr | cash interest 0%
Pairs: z window 60, entry +/-2, exit 0, stop +/-4, EG significance 0.05 | momentum lookback 60

DATA QUALITY
  Rows dropped for invalid (NaN / non-positive) prices: 0
  Rows dropped by date alignment (dates not shared by all tickers): 0

PAIR SELECTION (Engle-Granger, A regressed on B, training data only)
 rank    pair correlation eg_statistic eg_pvalue eg_crit_5pct   beta r_squared half_life adf_pvalue       status
    1    V/MA       0.903       -4.404    0.0018       -3.339 0.5439     0.993     24.9d     0.0003       passed
    2  KO/PEP       0.752       -3.910    0.0096       -3.339 0.3038     0.953     45.5d     0.0020       passed
    3  HD/LOW       0.811       -2.802    0.1650       -3.339 1.4208     0.957     87.1d     0.0581 not selected
    4 JPM/BAC       0.918       -2.602    0.2360       -3.339 3.4832     0.959    112.0d     0.0931 not selected
    5 XOM/CVX       0.839       -1.276    0.8368       -3.339 0.4500     0.649    345.9d     0.6402 not selected
  Passed p < 0.05: ['V/MA', 'KO/PEP']
  Skipped for hedge ratio beta <= 0: none
  Note: 5 pairs tested at 5% -> real chance of at least one false positive.

PAIRS PORTFOLIO (equal capital per traded pair)
  Benchmark: cash at the risk-free rate (0.00%/yr). Over the test period cash would return 0.00%. Beta/correlation are vs SPY.
                                In-sample (train, used for fitting) Out-of-sample (test, genuine)
Start                                                    2015-01-02                    2023-01-03
End                                                      2022-12-30                    2026-11-25
Trading days                                                   2014                           979
Total return                                                  3.60%                       -11.89%
CAGR                                                          0.44%                        -3.21%
Annualized volatility                                         3.51%                         4.07%
Sharpe ratio                                                   0.14                         -0.78
Sortino ratio                                                  0.21                         -1.06
Max drawdown                                                 -6.72%                       -15.71%
Calmar ratio                                                   0.07                         -0.20
Beta vs benchmark                                             -0.01                         -0.00
Alpha (daily)                                               0.0024%                      -0.0126%
Alpha (annualized, daily x 252)                               0.60%                        -3.17%
Correlation vs benchmark                                      -0.05                         -0.00
Total transaction costs ($)                               $7,324.54                     $3,174.13
Total borrow costs ($)                                    $1,093.18                       $713.74
Annualized turnover (x capital)                                8.81                          8.39
Completed trades                                                 69                            31
Open trades at end                                                1                             1
Win rate (completed trades)                                  60.87%                        70.97%
  Only the OUT-OF-SAMPLE column is a genuine test; pairs and hedge ratios were fitted in-sample.
  Per pair, in-sample:
  V/MA: 36 completed, 1 open, P&L $4,867.24, exits {'exit_mean_reversion': 33, 'exit_stop': 3, 'open_at_end': 1}
  KO/PEP: 33 completed, 0 open, P&L $-1,269.47, exits {'exit_mean_reversion': 30, 'exit_stop': 3}
  Per pair, out-of-sample:
  V/MA: 18 completed, 0 open, P&L $2,397.10, exits {'exit_mean_reversion': 17, 'exit_stop': 1}
  KO/PEP: 13 completed, 1 open, P&L $-14,287.73, exits {'exit_mean_reversion': 13, 'open_at_end': 1}

MOMENTUM (1/N sleeves over AAPL, MSFT, NVDA, GOOGL, JPM) vs SPY BUY-AND-HOLD
                                In-sample | Momentum In-sample | SPY Out-of-sample | Momentum Out-of-sample | SPY
Start                                     2015-01-02      2015-01-02               2023-01-03          2023-01-03
End                                       2022-12-30      2022-12-30               2026-11-25          2026-11-25
Trading days                                    2014            2014                      979                 979
Total return                                 369.66%         116.61%                  182.28%              95.90%
CAGR                                          21.35%          10.15%                   30.62%              18.90%
Annualized volatility                         22.39%          18.62%                   23.28%              15.36%
Sharpe ratio                                    0.98            0.61                     1.26                1.20
Sortino ratio                                   1.41            0.85                     1.93                1.79
Max drawdown                                 -39.52%         -33.72%                  -26.89%             -18.76%
Calmar ratio                                    0.54            0.30                     1.14                1.01
Beta vs benchmark                               0.69            1.00                     0.82                1.00
Alpha (daily)                                0.0559%         0.0003%                  0.0563%            -0.0002%
Alpha (annualized, daily x 252)               14.09%           0.07%                   14.19%              -0.06%
Correlation vs benchmark                        0.57            1.00                     0.54                1.00
Total transaction costs ($)               $25,375.87          $99.90               $13,391.72              $99.90
Total borrow costs ($)                         $0.00           $0.00                    $0.00               $0.00
Annualized turnover (x capital)                10.61            0.08                    14.78                0.17
Completed trades                                 243               0                      129                   0
Open trades at end                                 2               1                        1                   1
Win rate (completed trades)                   40.74%             n/a                   45.74%                 n/a
  Only the OUT-OF-SAMPLE columns are a genuine test. Note: the momentum universe was chosen with
  hindsight (selection bias), so even out-of-sample momentum results are optimistic.

NOTES
  - Signals at the close of day t execute at the open of day t+1; positions are marked at the close.
  - Each period starts flat with the full capital. Indicators need warm-up (60 days), so the first
    ~3 months of the in-sample period have no pairs trades and momentum sits in cash.
  - Past performance does not predict future results; see README limitations.
====================================================================================================
```

### What the results show

- **Cointegration:** V/MA (p = 0.0018) and KO/PEP (p = 0.0096) passed on training data,
  so no exploratory pairs were needed and none were skipped.
- **The pairs strategy lost money out-of-sample:** −11.89% total return, Sharpe −0.78,
  maximum drawdown −15.71%, against 0% for cash. In-sample, on the data used to choose
  the pairs, it made only +3.60% over eight years.
- **Market neutrality held:** beta to SPY was about 0.00 in both periods. The losses
  were not caused by market moves.
- **V/MA was profitable in both periods** (+\$4,867 in-sample, +\$2,397 out-of-sample).
  **KO/PEP lost \$14,288 out-of-sample**, because of a cointegration breakdown (see
  [Limitations](#limitations)).
- **Cost drag:** in-sample, gross P&L before costs was about **+\$12,015**, and
  transaction and borrow costs took about **\$8,418** (≈70%), leaving +\$3,598.
  Out-of-sample, gross P&L was about −\$8,003 and costs added another −\$3,888. With
  turnover around 8–9× capital per year, 10 bp per leg is significant.
- **Momentum vs SPY:** momentum returned +182.28% against SPY's +95.90% out-of-sample,
  with a deeper drawdown (−26.89% vs −18.76%). This comparison is **strongly affected
  by selection bias** and is not evidence of a skill-based edge (see below).

These are historical simulation results. They do not imply that any strategy here
will be profitable in the future.

## Tests

`pytest` result on 2026-11-27: **229 passed, 0 failed**. All tests run offline on
deterministic synthetic data or stubbed downloads.

| File | Tests | Covers |
|---|---|---|
| `test_backtester.py` | 23 | hand-computed worked example to the cent, both look-ahead tests, costs on both legs, borrow on the short leg only, sizing and share ratio, multi-pair capital split, β ≤ 0 skip |
| `test_cointegration.py` | 34 | OLS recovers known β, Engle–Granger on cointegrated vs independent series, spread, half-life, train/test separation, selection rule incl. exploratory labelling |
| `test_data_validation.py` | 30 | empty tickers, start ≥ end, sorting, duplicates, missing columns, NaN / non-positive prices, intersection alignment without filling |
| `test_data_loader.py` | 18 | cache hit/miss, invalid rows dropped and counted, yfinance column handling (stubbed), clear download errors |
| `test_indicators.py` | 37 | hand-calculated returns and rolling statistics, warm-up NaNs, zero-std z-score, no look-ahead |
| `test_metrics.py` | 22 | hand-calculated Sharpe, Sortino, drawdown, beta/alpha, CAGR, win rate, turnover; NaN on degenerate input |
| `test_strategies.py` | 27 | state machine on hand-written z sequences (entry, hold, exit, stop, re-entry block, no duplicates), momentum, look-ahead |
| `test_settings.py` | 20 | defaults and configuration validation (e.g. entry ≤ exit, window < 2) |
| `test_synthetic.py` | 14 | deterministic seeds, known cointegrating relationship |
| `test_app.py` | 3 | dashboard runs offline without errors; invalid settings show an error rather than crashing |
| `test_pipeline.py` | 1 | end-to-end pipeline on the synthetic sample |

## Dashboard screenshots

Live data, default settings, out-of-sample period. The screenshots were taken before a
small layout fix to the z-score chart (its legend overlapped the title and the right-hand
threshold labels were cut off). The numbers are unaffected.

**Pairs tab: selection table, V/MA rebased prices, spread z-score with signals**
![Pairs selection and z-score](assets/dashboard_screenshots/pairs_selection_and_zscore.png)

**Pairs tab: portfolio value and drawdown (out-of-sample)**
![Pairs equity and drawdown](assets/dashboard_screenshots/pairs_equity_and_drawdown_oos.png)

**Momentum vs SPY tab (out-of-sample)**
![Momentum vs SPY](assets/dashboard_screenshots/momentum_vs_spy_oos.png)

## Limitations

**Observed in this backtest**

- **Cointegration breakdown (regime change): KO/PEP.** The relationship estimated on
  2015–2022 ($KO = 8.51 + 0.304 \cdot PEP + S$) stopped holding. From 2023-01-03 to
  2026-11-25, KO rose from \$56.42 to \$97.59 while PEP fell from \$157.70 to \$143.93. The
  spread moved from about 0 to +45, against a training range of roughly ±3.6 (two
  standard deviations), and did not revert. A cointegration test on past data does not
  guarantee that the relationship will continue.
- **The rolling z-score hid the trend from the stop-loss.** Because the z-score uses a
  60-day rolling mean and standard deviation, a persistent trend in the spread raises
  the rolling standard deviation and pulls the rolling mean along with it. During the
  open KO/PEP short (entered 2026-04-29, −\$8,208 at the end of the data), z peaked at
  3.65 and never crossed the 4.0 stop. Several trades also recorded
  `exit_mean_reversion` at a loss (e.g. −\$5,991 in 2025): z returned to 0 because the
  rolling mean caught up with the spread, not because the spread returned to its
  trained level.
- **Cost drag.** Transaction and borrow costs consumed about 70% of the in-sample gross
  profit. Results are sensitive to the cost assumption, and real costs may be higher
  (see slippage below).
- **Momentum selection bias.** AAPL, MSFT, NVDA, GOOGL and JPM were chosen knowing they
  became some of the best-performing large companies. Even the "out-of-sample" momentum
  result compares five hindsight-selected winners with the whole market, so it is
  optimistic.
- **A misleading win rate.** The pairs strategy won 70.97% of completed trades
  out-of-sample but lost money overall: many small wins and a few large losses.

**General**

- **Selection bias and hindsight in the pair candidates:** the five pairs are
  well-known "textbook" pairs chosen today.
- **Survivorship bias:** all tickers are companies that exist and are large today.
- **Multiple testing:** five pairs tested at 5% gives a meaningful chance (≈23% if the
  tests were independent) of at least one false positive.
- **Overfitting risk:** the thresholds (±2 / 0 / ±4, 60-day window) are conventional
  rather than tuned, but any choice made after studying similar strategies carries some
  risk.
- **Look-ahead:** prevented by construction and tested, but Yahoo's *adjusted* history
  is computed today using later dividends and splits.
- **Slippage and liquidity:** only a fixed 10 bp cost. No bid-ask modelling, market
  impact or partial fills. Trades fill exactly at the open.
- **Short availability and borrow:** a flat 0.50%/yr fee is assumed. In reality shares
  can be hard to borrow, fees vary and loans can be recalled.
- **Margin:** no margin requirements or margin calls. Short proceeds earn nothing.
- **Data quality:** Yahoo data can contain errors and revisions. Fractional shares are
  assumed.
- **Hedge-ratio neutral ≠ dollar neutral ≠ beta neutral.** "1 share of A vs β shares of
  B" is not equal dollars in each leg (dollar weights also drift while shares are
  fixed), and neither is guaranteed to have zero market beta, although the realised
  beta here was close to zero.

## Future improvements

Deliberately out of scope for this MVP:
- Rolling or Kalman-filter hedge ratios to track changing relationships.
- Walk-forward validation (periodic re-estimation and re-selection).
- Stops based on the spread's **trained** level, or time-based exits, to address the
  issue that the rolling z-score adapts to trends.
- Portfolio optimisation across pairs instead of equal weights.
- Machine-learning signals.
- A survivorship-free universe and transaction-cost and slippage models.
- Docker and CI.

## Project structure

```text
app.py                  Streamlit dashboard (UI only)
run_backtest.py         CLI: data -> selection -> backtests -> report + results/
config/settings.py      all defaults (dataclasses) + synthetic sample config
src/data_loader.py      yfinance download + CSV cache; synthetic sample loader
src/data_validation.py  cleaning, invalid-row dropping, date alignment
src/indicators.py       returns, rolling statistics, z-score, momentum
src/cointegration.py    correlation, Engle-Granger, OLS hedge ratio, spread, ADF, half-life, selection
src/strategies.py       pairs state machine, momentum, buy-and-hold
src/backtester.py       share-based long/short engine with costs and trade log
src/metrics.py          performance and risk metrics, in/out-of-sample tables
src/synthetic.py        deterministic synthetic price generators
scripts/make_sample_data.py   writes data/sample/
tests/                  pytest suite (229 tests)
data/sample/            synthetic CSVs (committed); data/cache/ and results/ are gitignored
assets/dashboard_screenshots/
```
