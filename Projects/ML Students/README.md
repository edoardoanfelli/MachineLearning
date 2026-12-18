# Advanced Delta Hedging and Implied Volatility Surface Dynamics

Machine-learning project on option hedging and implied-volatility forecasting.
The brief is [`Instructions.pdf`](Instructions.pdf) and is organised in five tasks:

1. Data preprocessing, feature engineering and chronological (rolling-window) splitting
2. Regime identification and classification
3. Implied-volatility innovation modelling via regression
4. Delta-hedging enhancement via vega-scaled innovations
5. Multi-task combined neural network

The methodology follows Bloch and Jafarov (2026a, 2026b). Tasks 1 and 2 are implemented; the other
tasks build on the same package.

## Layout

```
src/ivhedge/         Python package shared by every task
  config.py          paths and constants (filters, window lengths, feature list)
  sessions.py        NYSE trading sessions, to find the days missing from the file
  data.py            raw file -> modelling panel (pairing, filters, validation, cache)
  features.py        feature engineering and standardisation on the training window
  splits.py          rolling 36-month training / next-month test protocol
  regimes.py         daily table, regime labels, regime classifiers and router constants (Task 2)
  hmm.py             two-state Gaussian HMM with forward filtering only (Task 2)
  plotting.py        chart style
notebooks/           one script per task, in `# %%` cell format
results/             tables and figures written by the scripts
data/                raw and derived data (not tracked)
```

## Data

SPY option panel, January 2010 – December 2019, released with Arratia et al. (2025):
<https://github.com/daou1997/Volatility_Forecasting_DSM>
(`Data/option_dataset.parquet.gzip`, about 23 MB).

The file is not redistributed in this repository. Download it into `data/raw/` from this folder:

```bash
mkdir -p data/raw
curl -L -o data/raw/option_dataset.parquet.gzip \
  https://raw.githubusercontent.com/daou1997/Volatility_Forecasting_DSM/main/Data/option_dataset.parquet.gzip
```

The panel has 922,180 rows (438,016 calls, 484,164 puts) over 2,491 days and 120 months.
Each row is one option on one trading day `t`:

| Column | Meaning |
| --- | --- |
| `QUOTE_DATE` | trading day `t` |
| `option_id` | `C`/`P`, expiry and strike, e.g. `C_20100115_109.0` |
| `EXPIRE_UNIX`, `STRIKE` | contract terms |
| `IV`, `DELTA` | implied volatility and delta at `t` (puts have negative delta) |
| `DTE` | calendar days to expiry at `t` |
| `MID` | option mid price at `t` |
| `UNDERLYING_LAST` | SPY price at `t` |
| `BidAskSpread`, `VOLUME` | bid-ask spread relative to the mid price and volume (contracts) at `t` |
| `VIX`, `1Y_US` | VIX level and 1-year US Treasury yield (percent) at `t` |
| `SPY_LOG_RET` | `ln(S_t / S_{t-1})`, the return already observed at `t` |
| `IV_DELTA` | `IV_{t+1} - IV_t`, the change to the next trading day (the target) |
| `IV_LOG_RET` | `ln(IV_{t+1} / IV_t)` |

So every feature in a row is known at `t`, while `IV_DELTA` looks one trading day ahead.

The file was filtered before being released: it only holds quotes with
`0.15 <= abs(DELTA) <= 0.85`, a volume between 21 and 999 contracts and a spread of at most 10%.
The moneyness filter of the brief (`0.05 <= abs(DELTA) <= 0.95`) therefore removes nothing, and the
most traded contracts (1,000 or more a day) are absent.

## Task 1 in short

The modelling panel pairs each row with the same option on the next trading day, so that the
innovation of the implied volatility, the move of the underlying and the move of the option price
are measured over the same interval. The next-day price and the vega are not in the file: the first
comes from the pairing, the second is computed from the quoted delta.

| Step | Rows left |
| --- | ---: |
| Raw file | 922,180 |
| Market open (three days with stale quotes removed) | 921,776 |
| `DTE > 14` | 863,397 |
| Same option quoted on the next day in the file | 511,027 |
| No trading session missing in between | 508,084 |
| Move of the underlying agrees with the index return | 506,434 |
| Features available (warm-up of the rolling window) | 505,627 |

The last checks reject 26 of the 2,487 daily steps. In 16 of them the file misses at least one NYSE
session (27 sessions in all), so the pair would span more than one trading day; in the other 10 the
quoted move of the underlying differs from the official index return by more than 0.2%.

After the pairing the panel is close to the sample of the reference papers without being identical:
511,027 rows against 510,044, with the same average absolute delta (0.4961 for calls and 0.4062 for
puts). The papers cite the same source, so the data are very likely the same, but the exact
selection behind their count is not documented.

Features, all dated `t`: lagged index log return, absolute delta, squared delta, days to expiry, VIX
and the rolling volatility-of-volatility. The papers do not spell out the latter; here it is the
standard deviation, over 21 trading days, of the average innovation of the implied volatility
across the panel, each innovation entering on the day it is realised.

Protocol: 36 calendar months of training, the following month out of sample, rolled one month at a
time. 120 months give 84 test months, January 2013 to December 2019, with 416,572 out-of-sample
observations. Features are centred on the median and scaled by the standard deviation of each
training window only, as in Bloch and Jafarov (2026b).

## Task 2 in short

The regime is a property of the day, so Task 2 works on a daily table (2,442 days, about 750 per
training window) and not on the option panel, which would repeat the same market features some 200
times a day. Features, all known at the close of day `d`: log VIX and its 1- and 5-day changes, the
vol-of-vol of Task 1 and its 5-day change, the vol-of-vol of VIX changes, index return and its
absolute value, realised volatility over 5 and 21 days, downside volatility and skewness over 21
days, VIX minus realised volatility, the mean, absolute mean and cross-sectional dispersion of the
IV innovations realised on `d`, and the at-the-money implied volatility.

**Label.** Day `d` is turbulent when `VOV_d` exceeds the 80% quantile of `VOV` in the training
window (so about 20% of the training days, and nothing from the test month). Robustness check:
VIX at or above 19, the upper threshold of Cao et al. (2020). The threshold `0.005` of the snippet
in the brief sits at the 85% quantile of our `VOV` (15% of the days above it).

**Target.** `VOV_d` is a feature, so the target is the regime `h` trading days later, `R_{d+h}`.
With `h = 1` it is the regime of the step on which the next innovation is realised, which is what
the router needs; `h = 5` is the harder and more informative variant. A training day is used only
if its label is observed by the first test day.

**Models.** Two-state Markov persistence (`P(R_{d+h} | R_d)` from the training window); logistic
regression on `VOV` alone, which is the router itself (`s = b1`, `tau = -b0 / b1`); ridge logistic
regression on all the features (`C` chosen on validation log-loss, then refit); elastic-net
logistic regression (`C` in 0.01-10 and `l1_ratio` in 0.1, 0.5, 0.9 chosen the same way); LDA with
Ledoit-Wolf shrinkage; shallow gradient-boosted trees, chosen and recalibrated (Platt) on the
validation part. No class weights: they would bias the probabilities, and the router uses the
probability as a continuous weight. Within each 36-month window the last 20% of the days validate,
with an embargo of 21 days before them because the rolling statistics on the two sides overlap.

**Results** (pooled over the 84 test months, `results/task2/metrics.csv`):

| Label | Model | PR-AUC | ROC-AUC | Brier | Log-loss |
| --- | --- | ---: | ---: | ---: | ---: |
| VOV, h=1 | persistence | 0.925 | 0.971 | 0.018 | 0.092 |
| VOV, h=1 | logistic on VOV (router) | 0.986 | 0.995 | 0.018 | 0.073 |
| VOV, h=1 | ridge logistic | 0.983 | 0.993 | 0.025 | 0.087 |
| VOV, h=1 | elastic-net logistic | 0.986 | 0.995 | 0.021 | 0.076 |
| VOV, h=1 | boosted trees | 0.983 | 0.994 | 0.016 | 0.070 |
| VOV, h=5 | persistence | 0.693 | 0.881 | 0.074 | 0.271 |
| VOV, h=5 | logistic on VOV (router) | 0.877 | 0.949 | 0.064 | 0.240 |
| VOV, h=5 | ridge logistic | 0.909 | 0.940 | 0.056 | 0.221 |
| VOV, h=5 | elastic-net logistic | 0.903 | 0.940 | 0.057 | 0.228 |
| VOV, h=5 | boosted trees | 0.856 | 0.918 | 0.071 | 0.277 |
| VIX, h=1 | persistence | 0.653 | 0.854 | 0.048 | 0.194 |
| VIX, h=1 | ridge logistic | 0.872 | 0.975 | 0.041 | 0.133 |
| VIX, h=1 | elastic-net logistic | 0.876 | 0.976 | 0.040 | 0.131 |

* One day ahead the regime changes on only 1.8% of the test days, so every model looks excellent
  and the logistic regression on `VOV` alone is as good as anything else: for the router of
  Tasks 3 and 5 a deterministic sigmoid on `VOV` is enough.
* Five days ahead the extra features help: the ridge logistic regression has the best Brier score
  and log-loss, and among the days that are still calm it ranks the coming turbulent days best
  (PR-AUC 0.42 against a base rate of 0.05). Besides `VOV`, the largest coefficients are the
  vol-of-vol of VIX, the variance-premium proxy, the 5-day change of `VOV` and the VIX level.
* The elastic net is on par with the ridge: slightly better one day ahead and with the VIX label,
  slightly worse five days ahead, so the L1 part buys sparsity but no accuracy.
* LDA is clearly behind one day ahead; the boosted trees do not beat the linear model.
* Router constants (`results/task2/router_params.csv`, median over the 84 windows): one day ahead
  `tau = 0.0045` and `s = 4,650` per unit of `VOV`, i.e. about 10 per standard deviation of `VOV`,
  the sharpness of the snippet if `v` is standardised; five days ahead `tau = 0.0048` and a softer
  `s = 2,020`.

### Regime definitions

The same protocol runs on a grid of definitions, one and five days ahead
(`results/task2/definitions_*.csv`, `definitions_by_year.png`, `hmm_regime.png`): VOV above its
70%, 80% or 90% training quantile; the vol-of-vol of daily VIX changes above its 80% quantile;
VIX at or above 13, 19 or 25; VOV above its 80% quantile or VIX at or above 19; and the filtered
state of a two-state Gaussian HMM on standardised log VIX and VOV, estimated by EM on each training
window (`ivhedge.hmm`, written in numpy so that only filtered probabilities ever label a day; the
turbulent state is the one with the higher mean VIX). The HMM forecast
`P(S_{d+h} | data to d) = filtered_d A^h` is scored as an extra model. The elastic net is left out
of the grid for run time. Windows whose training labels hold a single class (VIX 13 and 25 in some
years) get the training frequency as a constant forecast.

| Definition | Turbulent share | Changes per year | Mean spell (days) | Kappa vs VOV q80 | Best skill h=1 | Best skill h=5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VOV > q70 | 29% | 6.4 | 23 | 0.84 | +13% (trees) | +29% (ridge) |
| VOV > q80 | 23% | 4.6 | 25 | 1.00 | +11% (trees) | +24% (ridge) |
| VOV > q90 | 15% | 4.9 | 15 | 0.74 | -5% | +11% (router) |
| VOV_VIX > q80 | 20% | 5.2 | 20 | 0.75 | -19% | +19% (LDA) |
| VIX >= 13 | 65% | 27.1 | 12 | 0.23 | +10% (ridge) | +9% (ridge) |
| VIX >= 19 | 13% | 13.0 | 5 | 0.46 | +16% (ridge) | +15% (ridge) |
| VIX >= 25 | 3% | 3.8 | 3 | 0.16 | -14% | +3% (router) |
| VOV > q80 or VIX >= 19 | 26% | 7.8 | 17 | 0.92 | -4% | +12% (ridge) |
| HMM (log VIX, VOV) | 33% | 5.5 | 30 | 0.58 | +21% (HMM filter) | +7% (HMM filter) |

Skill is the Brier skill score of the best model against persistence (negative: no model beats it).

* VIX 13 is not a regime but the median of the VIX: two days in three are "turbulent" and the label
  switches 27 times a year. VIX 25 is too rare to learn (74 of the 84 test months have no turbulent
  day). VIX 19 gives short spells (5 days on average): it follows the level, not the persistence.
* The VOV definitions are persistent (spells of 15 to 25 days) and five days ahead the ridge
  logistic regression beats persistence by 24% to 29% with the 80% and 70% quantiles.
* The HMM finds longer and more frequent turbulent periods (a third of the days, 63% of 2016),
  driven more by the VIX level than by VOV (kappa 0.58 with the VOV label). One day ahead its own
  filter is the best forecast of all; five days ahead the gain shrinks. Its states are re-estimated
  in each window, so their meaning drifts: the mean VIX of the calm state is about 13 in the median window but up to 18 in some.
* This only screens the definitions. The choice belongs to Tasks 3 and 4, through the accuracy of
  the IV forecast and of the hedge.

The out-of-sample probabilities of every model and label are cached in
`data/processed/regime_probs.parquet` for the next tasks.

## Known limits of the sample

**The sample is selected on the outcome.** The features never look ahead, but whether a row exists
does: the option must be in the file on the next session too, and the file drops it on the days on
which its absolute delta leaves 0.15–0.85 or its volume leaves 21–999. Near the delta bounds the
share of rows that survive the pairing depends on the move of the index between the two days:

| Type, `abs(DELTA)` at `t` | index below −1% | −1% to 0 | 0 to 1% | above 1% |
| --- | ---: | ---: | ---: | ---: |
| Call, 0.15–0.20 | 10% | 36% | 58% | 63% |
| Call, 0.30–0.50 | 64% | 65% | 65% | 66% |
| Call, 0.80–0.85 | 61% | 52% | 34% | 12% |
| Put, 0.15–0.20 | 62% | 59% | 40% | 19% |
| Put, 0.30–0.50 | 63% | 64% | 63% | 63% |
| Put, 0.80–0.85 | 15% | 31% | 51% | 61% |

Between 0.30 and 0.70 the share is nearly flat (59–66%), so any result on the whole panel should be
read next to the same result on that core. The full table is `results/task1/pairing_rates.csv`. The
reference papers work with an almost identical sample, so the caveat presumably applies to their
figures as well.

**Expiry filter.** `DTE` carries a one-hour daylight-saving offset, so 339 contracts with exactly 14
calendar days left appear as 14.04 and pass `DTE > 14`, as they do with the snippet of the brief.

**Interest rate.** The bond market is closed on a few trading days; the last published 1-year yield
is carried forward on them.

## Environment

Python 3.12 with the packages in [`requirements.txt`](../../requirements.txt) at the repository root.
The virtual environment is kept outside the repository, so that it never ends up in a cloud-synced folder.
From the repository root:

```bash
python3.12 -m venv ~/.venvs/ml-forecast-iv
~/.venvs/ml-forecast-iv/bin/pip install -r requirements.txt
~/.venvs/ml-forecast-iv/bin/pip install -e "Projects/ML Students"
```

In VS Code, open the repository root and install the recommended extensions (Python and Jupyter);
the interpreter is selected by `.vscode/settings.json`.

## Running

Each script in `notebooks/` runs cell by cell in VS Code (`Run Cell` above each `# %%`) or from the
command line, from this folder:

```bash
~/.venvs/ml-forecast-iv/bin/python notebooks/01_data_and_splits.py
~/.venvs/ml-forecast-iv/bin/python notebooks/02_regimes.py   # about 8 minutes
```

The Task 1 script also refreshes the panel cached in `data/processed/`, which the other tasks read:
run it again after changing `config.py`, `data.py` or `features.py`.

## References

Local copies are in `../Forecast IV Dynamics/References/`; the folder is not tracked by git.

- Bloch, D. and Jafarov, I. (2026a). Neural-gated multi-state transition frameworks for semi-parametric convex hedging. Working paper, SSRN 6863858.
- Bloch, D. and Jafarov, I. (2026b). A bounded double-gated framework for implied-volatility dynamics: structural anchoring and regime-specialised neural learning. Working paper, SSRN 7651539.
- Arratia, A., El Daou, M., Kagerhuber, J. and Smolyarova, Y. (2025). Examining challenges in implied volatility forecasting: a critical review of data leakage and feature engineering combined with high-complexity models. *Computational Economics*.
- Cao, J., Chen, J. and Hull, J. (2020). A neural network approach to understanding implied volatility movements. *Quantitative Finance*, 20(9), 1405–1413.
- Hull, J. and White, A. (2017). Optimal delta hedging for options. *Journal of Banking and Finance*, 82, 180–190.
