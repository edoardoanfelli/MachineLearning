# %% [markdown]
# # Task 2 - Regime identification and classification
#
# The regime is a property of the trading day, so this script works on a daily table (one row per
# day) built from the Task 1 panel. A day is turbulent when its rolling volatility-of-volatility
# exceeds a threshold estimated on the training window; the classifiers predict the regime of a
# later day from what is known at the close of the current one. The out-of-sample probabilities
# feed the sigmoid router of Tasks 3 and 5. Tables and figures go to `results/task2/`.

# %%
import sys

import matplotlib

if "ipykernel" not in sys.modules:  # plain script: no windows, figures go to disk
    matplotlib.use("Agg")

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ivhedge import config as cfg
from ivhedge import regimes as rg
from ivhedge.data import load_panel
from ivhedge.plotting import BLUE, GRID, INK_MUTED, ORANGE, save_figure, use_style

warnings.filterwarnings("ignore", category=UserWarning)
use_style()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

OUT = cfg.RESULTS_DIR / "task2"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = list(rg.MODELS)

# %% [markdown]
# ## 1. Daily table
#
# Market features known at the close of each day: VIX level and changes, the vol-of-vol of Task 1
# (and its VIX-based variant), index return, realised and downside volatility, return skewness,
# variance risk premium proxy, the mean and the cross-sectional dispersion of the IV innovations
# realised on the day, and the at-the-money implied volatility.

# %%
panel, daily = load_panel()
days = rg.daily_features(panel, daily)
print(f"{len(days):,} days from {days.index[0]:%Y-%m-%d} to {days.index[-1]:%Y-%m-%d}")
print(days[rg.DAILY_FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].round(4).to_string())

# %% [markdown]
# ## 2. Where does the threshold of the snippet sit?
#
# The snippet of the brief uses `threshold=0.005`. With the vol-of-vol of Task 1 (standard
# deviation over 21 days of the mean daily IV innovation, in decimals) it is a high quantile:

# %%
vov = days["VOV"]
share = (vov > cfg.SNIPPET_TAU).mean()
quantiles = vov.quantile([0.5, 0.75, 0.8, 0.85, 0.9, 0.95])
print(f"Share of days with VOV > {cfg.SNIPPET_TAU}: {share:.1%}")
print(quantiles.round(5).to_string())
by_year = vov.groupby(vov.index.year).agg(["median", lambda s: (s > cfg.SNIPPET_TAU).mean()])
by_year.columns = ["median_vov", "share_above_snippet_tau"]
print(by_year.round(4).to_string())

# %% [markdown]
# ## 3. Rolling classification
#
# Three label definitions: the main one (VOV above the 80% quantile of the training window, regime
# of the next day), the same regime five days ahead, and the fixed VIX level of Cao et al. (2020).
# Each one runs the five models on the 84 rolling windows of Task 1. Inside a window, the last 20%
# of the days validate the hyper-parameters (and recalibrate the boosted trees), with an embargo of
# 21 days before them because rolling statistics on the two sides would overlap.

# %%
SPECS = {
    "main": rg.LabelSpec(horizon=1),
    "h5": rg.LabelSpec(horizon=5),
    "vix": rg.LabelSpec(kind="vix", horizon=1),
}
results = {key: rg.run_rolling(days, spec) for key, spec in SPECS.items()}

# %%
tables = []
for key, (pred, _) in results.items():
    t = rg.metrics_table(pred)
    onset = rg.metrics_table(pred[pred["state"] == 0]).assign(group="calm today")
    tables += [t.assign(label=SPECS[key].name), onset.assign(label=SPECS[key].name)]
    print(f"\n{SPECS[key].name}: regime changes on {rg.transition_rate(pred):.1%} of the test days")
metrics = pd.concat(tables)[["label", "group", "model", *rg.classification_metrics([0, 1], [0.2, 0.8])]]
metrics.to_csv(OUT / "metrics.csv", index=False)
print(metrics.round(3).to_string(index=False))

# %% [markdown]
# `calm today` keeps only the days that are calm at `d`: the question there is whether a model sees
# turbulence coming before the vol-of-vol crosses the threshold, which persistence cannot do.

# %%
pred_h5 = results["h5"][0]
yearly = rg.metrics_table(pred_h5.assign(year=pred_h5.index.year), by="year")
yearly.to_csv(OUT / "metrics_by_year_h5.csv", index=False)
print(yearly.pivot(index="group", columns="model", values="brier").round(3).to_string())

# %% [markdown]
# ## 4. Router constants
#
# The unregularised logistic regression on the vol-of-vol alone is the router
# `rho(v) = sigmoid(s (v - tau))` with `s = b1` and `tau = -b0 / b1`. Its `tau` stays close to the
# training quantile, while `s` (in units of 1/VOV) depends on how far ahead the regime is predicted.

# %%
router = pd.concat(
    {key: par[["tau", "router_tau", "router_s", "train_rate"]] for key, (_, par) in results.items() if key != "vix"},
    axis=1,
)
router.to_csv(OUT / "router_params.csv")
print(router.describe().round(5).T.to_string())
v_std = days["VOV"].std()
for key in ("main", "h5"):
    s = results[key][1]["router_s"].median()
    print(f"{key}: median s = {s:,.0f} per unit of VOV, i.e. {s * v_std:.1f} per standard deviation of VOV")

# %%
coef = results["h5"][1].filter(like="coef_")
coef.columns = coef.columns.str.removeprefix("coef_")
coef_summary = pd.DataFrame({"median": coef.median(), "share_positive": (coef > 0).mean()}).sort_values("median")
coef_summary.to_csv(OUT / "logit_coefficients_h5.csv")
print("Ridge logistic regression, 5 days ahead, standardised coefficients across the 84 windows:")
print(coef_summary.round(3).to_string())

# %% [markdown]
# ## 5. Regime definitions
#
# The same protocol on a grid of definitions, one and five days ahead:
#
# * VOV above its 70%, 80% or 90% training quantile;
# * the vol-of-vol of daily VIX changes above its 80% training quantile;
# * VIX at or above 13, 19 or 25 (13 and 19 are the thresholds of Cao et al., 2020);
# * VOV above its 80% quantile or VIX at or above 19;
# * the filtered state of a two-state Gaussian HMM on standardised log VIX and VOV, estimated on
#   each training window (`ivhedge.hmm`); its own forecast `P(S_{d+h} | data to d) = filtered @ A^h`
#   is scored as an extra model, `hmm_filter`.
#
# The elastic net is left out of the grid: it costs most of the run time and matches the ridge.
# Raw accuracy is not comparable across definitions, because their frequency and persistence
# differ; the Brier skill score against persistence is. None of this chooses the definition: that
# is the job of Tasks 3 and 4, through the accuracy of the IV forecast and of the hedge.

# %%
from joblib import Parallel, delayed  # noqa: E402

GRID_MODELS = {k: rg.MODELS[k] for k in ("persistence", "router_logit_v", "logit_l2", "lda", "gbm")}
DEFINITIONS = [
    *(rg.LabelSpec(kind="vov", quantile=q) for q in (0.7, 0.8, 0.9)),
    rg.LabelSpec(kind="vov_vix", quantile=0.8),
    *(rg.LabelSpec(kind="vix", vix_level=v) for v in (13.0, 19.0, 25.0)),
    rg.LabelSpec(kind="vov_or_vix", quantile=0.8, vix_level=19.0),
    rg.LabelSpec(kind="hmm"),
]
DEFINITIONS = [
    rg.LabelSpec(kind=g.kind, quantile=g.quantile, vix_level=g.vix_level, horizon=h)
    for h in (1, 5)
    for g in DEFINITIONS
]
grid_runs = Parallel(n_jobs=-1)(delayed(rg.run_rolling)(days, spec, GRID_MODELS) for spec in DEFINITIONS)
grid = dict(zip([g.name for g in DEFINITIONS], grid_runs))

# %%
reference = grid[rg.LabelSpec(kind="vov", quantile=0.8, horizon=1).name][0]["state"]
rows, years = [], []
for spec in DEFINITIONS:
    if spec.horizon != 1:
        continue
    pred = grid[spec.name][0]
    rows.append({"definition": spec.rule} | rg.definition_profile(pred, reference))
    years.append(pred.groupby(pred.index.year)["state"].mean().rename(spec.rule))
profiles = pd.DataFrame(rows).set_index("definition")
by_year_share = pd.concat(years, axis=1).T
profiles.to_csv(OUT / "definitions_profile.csv")
by_year_share.to_csv(OUT / "definitions_turbulent_share_by_year.csv")
print(profiles.round(3).to_string())
print("\nShare of turbulent test days by year:")
print(by_year_share.round(2).to_string())

# %%
grid_tables = []
for spec in DEFINITIONS:
    pred = grid[spec.name][0]
    names = [*GRID_MODELS, *(["hmm_filter"] if "p_hmm_filter" in pred else [])]
    for group, frame in (("all", pred), ("calm today", pred[pred["state"] == 0])):
        t = rg.metrics_table(frame, models=names).assign(group=group)
        t["brier_skill"] = rg.brier_skill(t)
        grid_tables.append(t.assign(definition=spec.rule, horizon=spec.horizon))
grid_metrics = pd.concat(grid_tables, ignore_index=True)
cols = ["definition", "horizon", "group", "model", "positive_rate", "pr_auc", "roc_auc", "brier", "brier_skill", "log_loss"]
grid_metrics = grid_metrics[cols + ["balanced_acc", "f1", "n"]]
grid_metrics.to_csv(OUT / "definitions_metrics.csv", index=False)
best = grid_metrics[(grid_metrics["group"] == "all") & (grid_metrics["model"] != "persistence")]
best = best.loc[best.groupby(["definition", "horizon"])["brier_skill"].idxmax()]
summary = best.set_index(["horizon", "definition"])[["positive_rate", "model", "pr_auc", "brier", "brier_skill"]]
print("Best model of each definition (Brier skill score against persistence):")
print(summary.sort_index().round(3).to_string())

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
image = ax.imshow(by_year_share.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(by_year_share.shape[1]), by_year_share.columns)
ax.set_yticks(range(by_year_share.shape[0]), by_year_share.index)
for i in range(by_year_share.shape[0]):
    for j in range(by_year_share.shape[1]):
        v = by_year_share.iat[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else "black")
ax.grid(False)
ax.set_title("Share of turbulent test days by year and definition")
fig.colorbar(image, ax=ax, fraction=0.03)
fig.tight_layout()
save_figure(fig, OUT / "definitions_by_year.png")

# %%
hmm_pred = grid[rg.LabelSpec(kind="hmm", horizon=1).name][0]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
top.plot(hmm_pred.index, hmm_pred["VIX"], color=BLUE, lw=1.1)
top.fill_between(hmm_pred.index, hmm_pred["VIX"].min(), hmm_pred["VIX"].max(), where=hmm_pred["state"] == 1,
                 color=GRID, step="post", label="HMM turbulent (filtered)")  # fmt: skip
top.set_title("VIX and filtered HMM regime (test days)")
top.legend(loc="upper left")
bottom.plot(hmm_pred.index, hmm_pred["p_hmm_filter"], color=ORANGE, lw=1.0)
bottom.set_title("HMM probability of the turbulent state next day")
bottom.set_ylim(0, 1)
fig.tight_layout()
save_figure(fig, OUT / "hmm_regime.png")

# %% [markdown]
# ## 6. Figures

# %%
pred, par = results["main"]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
top.plot(days.index, days["VOV"], color=BLUE, lw=1.2, label="VOV")
tau_daily = par["tau"].reindex(pred["test_month"]).to_numpy()
top.plot(pred.index, tau_daily, color=ORANGE, lw=1.5, label="tau (80% training quantile)")
top.axhline(cfg.SNIPPET_TAU, color=INK_MUTED, lw=1, ls="--", label="snippet threshold 0.005")
top.set_title("Vol-of-vol and regime threshold")
top.legend(loc="upper left", ncols=3)
p5 = results["h5"][0]
bottom.fill_between(p5.index, 0, p5["label"], step="post", color=GRID, label="turbulent 5 days later")
bottom.plot(p5.index, p5["p_logit_l2"], color=BLUE, lw=1.0, label="ridge logistic")
bottom.plot(p5.index, p5["p_persistence"], color=ORANGE, lw=1.0, label="persistence")
bottom.set_title("Out-of-sample probability of a turbulent regime 5 days ahead")
bottom.set_ylim(0, 1)
bottom.legend(loc="upper left", ncols=3)
fig.tight_layout()
save_figure(fig, OUT / "regime_timeline.png")

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
bins = np.linspace(0, 1, 11)
for ax, key in zip(axes, ("main", "h5")):
    pred = results[key][0]
    ax.plot([0, 1], [0, 1], color=INK_MUTED, lw=1, ls="--")
    for model, color in (("logit_l2", BLUE), ("gbm", ORANGE)):
        b = pd.cut(pred[f"p_{model}"], bins, include_lowest=True)
        cal = pred.groupby(b, observed=True).agg(p=(f"p_{model}", "mean"), y=("label", "mean"))
        ax.plot(cal["p"], cal["y"], marker="o", ms=4, color=color, label=model)
    ax.set_title(f"Calibration, {SPECS[key].name}")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.legend(loc="upper left")
fig.tight_layout()
save_figure(fig, OUT / "calibration.png")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
v_grid = np.linspace(0.001, 0.01, 200)
for key, color in (("main", BLUE), ("h5", ORANGE)):
    tau, s = results[key][1][["router_tau", "router_s"]].median()
    ax.plot(v_grid, rg.routing_weight(v_grid, tau, s), color=color, label=f"{SPECS[key].name}: tau={tau:.4f}")
ax.axvline(cfg.SNIPPET_TAU, color=INK_MUTED, lw=1, ls="--")
ax.set_title("Fitted router rho(v; tau, s), median over the windows")
ax.set_xlabel("VOV")
ax.legend(loc="upper left")
fig.tight_layout()
save_figure(fig, OUT / "router_curve.png")

# %% [markdown]
# ## 7. Probabilities for the next tasks
#
# Out-of-sample probabilities of every model, label and test day, cached for Tasks 3 and 5.

# %%
runs = {k: v[0] for k, v in grid.items()} | {SPECS[key].name: pred for key, (pred, _) in results.items()}
cache = pd.concat(runs, names=["spec", "DATE"]).reset_index()
cfg.REGIME_PATH.parent.mkdir(parents=True, exist_ok=True)
cache.to_parquet(cfg.REGIME_PATH, index=False)
print(f"{len(cache):,} rows written to {cfg.REGIME_PATH.relative_to(cfg.PROJECT_DIR)}")
