"""Task 2 - regime identification and classification.

The regime is a property of the trading day, not of the option, so everything here works on the
daily table (one row per day, about 750 days per 36-month window) rather than on the option panel.

Label. Day ``d`` is turbulent when its rolling volatility-of-volatility exceeds a threshold:

    R_d = 1{VOV_d > tau}

``tau`` is a quantile of ``VOV`` over the training window only, so the share of turbulent days
stays comparable across windows and no information from the test month enters the label. The
alternative ``vix`` definition uses a fixed VIX level (19, the upper threshold of Cao et al., 2020).

Target. With ``VOV_d`` among the features, classifying ``R_d`` itself would be a tautology. The
target is the regime ``h`` trading days later, ``R_{d+h}``, from information known at the close
of ``d``. With ``h = 1`` it is the regime of the step on which the next innovation is realised,
which is what the router of Tasks 3 and 5 needs.

Router. A logistic regression on ``v`` alone, ``P(R = 1 | v) = sigma(b0 + b1 * v)``, is exactly the
routing operator ``rho(v; tau, s) = sigma(s * (v - tau))`` with ``s = b1`` and ``tau = -b0 / b1``:
it estimates the two constants that the reference papers leave unspecified. The multivariate
logistic regression adds the learned term ``linear(x)`` of the snippet in the brief.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from . import config as cfg
from .features import WindowScaler
from .hmm import GaussianHMM

ANNUAL = np.sqrt(252.0)

DAILY_FEATURES = [
    "LOG_VIX", "D_VIX", "D5_VIX", "VOV", "D5_VOV", "VOV_VIX",
    "RET", "ABS_RET", "RV5", "RV21", "DOWN_VOL21", "SKEW21", "VRP",
    "DSIGMA_BAR", "ABS_DSIGMA_BAR", "DSIGMA_DISP", "ATM_IV",
]  # fmt: skip


# --- daily table -----------------------------------------------------------------


def daily_features(panel: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """One row per day of the panel with the market features known at the close of that day.

    Index returns, VIX and the vol-of-vol come from the daily table; the at-the-money implied
    volatility and the cross-sectional dispersion of the innovations realised on the day come from
    the option panel. Rolling statistics look backward only.
    """
    d = daily.loc[daily["VIX"].notna()].copy()
    ret = d["RET"]
    out = pd.DataFrame(index=d.index)
    out["VIX"] = d["VIX"]
    out["LOG_VIX"] = np.log(d["VIX"])
    out["D_VIX"] = d["VIX"].diff()
    out["D5_VIX"] = d["VIX"].diff(5)
    out["VOV"] = d["VOV"]
    out["D5_VOV"] = d["VOV"].diff(5)
    out["VOV_VIX"] = d["VOV_VIX"]
    out["RET"] = ret
    out["ABS_RET"] = ret.abs()
    out["RV5"] = ret.rolling(5).std() * ANNUAL
    out["RV21"] = ret.rolling(21).std() * ANNUAL
    out["DOWN_VOL21"] = np.sqrt((ret.clip(upper=0.0) ** 2).rolling(21).mean()) * ANNUAL
    out["SKEW21"] = ret.rolling(21).skew()
    out["VRP"] = d["VIX"] / 100.0 - out["RV21"]
    out["DSIGMA_BAR"] = d["DSIGMA_BAR"]
    out["ABS_DSIGMA_BAR"] = d["DSIGMA_BAR"].abs()

    # Innovations realised on day d (between d-1 and d) are grouped by the day they are realised.
    out["DSIGMA_DISP"] = panel.groupby("NEXT_DATE")["DSIGMA"].std().reindex(out.index)
    atm = panel[panel["ABS_DELTA"].between(0.4, 0.6)]
    out["ATM_IV"] = atm.groupby("DATE")["IV"].mean().reindex(out.index)

    # The router acts on the days of the panel; keep those, with every feature available.
    out = out.loc[out.index.isin(panel["DATE"].unique())]
    out[["DSIGMA_BAR", "ABS_DSIGMA_BAR", "DSIGMA_DISP"]] = out[
        ["DSIGMA_BAR", "ABS_DSIGMA_BAR", "DSIGMA_DISP"]
    ].ffill()
    out["ATM_IV"] = out["ATM_IV"].ffill()
    return out.dropna(subset=DAILY_FEATURES)


# --- labels ----------------------------------------------------------------------


HMM_FEATURES = ["LOG_VIX", "VOV"]


@dataclass(frozen=True)
class LabelSpec:
    """How turbulent days are defined and how far ahead the regime is predicted.

    ``kind``:

    * ``vov``: VOV above its ``quantile`` in the training window;
    * ``vov_vix``: the vol-of-vol of daily VIX changes above its ``quantile`` in the training window;
    * ``vix``: VIX at or above the fixed ``vix_level``;
    * ``vov_or_vix``: either of the two previous rules (``vov`` with ``quantile``, ``vix`` with ``vix_level``);
    * ``hmm``: filtered state of a two-state Gaussian HMM on standardised log VIX and VOV, estimated
      on the training window; the turbulent state is the one with the higher mean log VIX.
    """

    kind: str = "vov"
    quantile: float = cfg.REGIME_QUANTILE
    vix_level: float = cfg.REGIME_VIX
    horizon: int = 1           # trading days ahead

    @property
    def rule(self) -> str:
        return {
            "vov": f"VOV>q{self.quantile:.2f}",
            "vov_vix": f"VOV_VIX>q{self.quantile:.2f}",
            "vix": f"VIX>={self.vix_level:g}",
            "vov_or_vix": f"VOV>q{self.quantile:.2f} or VIX>={self.vix_level:g}",
            "hmm": "HMM(logVIX, VOV)",
        }[self.kind]

    @property
    def name(self) -> str:
        return f"{self.rule}, h={self.horizon}"

    def fit_state(self, train: pd.DataFrame, days: pd.DataFrame) -> tuple[pd.Series, dict, pd.Series | None]:
        """Regime of every day (1 = turbulent) with parameters estimated on ``train`` only.

        Returns the state, the fitted parameters and, for the HMM, its own forecast
        ``P(S_{d+h} = turbulent | data up to d)``; ``None`` otherwise.
        """
        if self.kind == "vov":
            tau = float(train["VOV"].quantile(self.quantile))
            return (days["VOV"] > tau).astype(int), {"tau": tau}, None
        if self.kind == "vov_vix":
            tau = float(train["VOV_VIX"].quantile(self.quantile))
            return (days["VOV_VIX"] > tau).astype(int), {"tau": tau}, None
        if self.kind == "vix":
            return (days["VIX"] >= self.vix_level).astype(int), {"tau": self.vix_level}, None
        if self.kind == "vov_or_vix":
            tau = float(train["VOV"].quantile(self.quantile))
            state = (days["VOV"] > tau) | (days["VIX"] >= self.vix_level)
            return state.astype(int), {"tau": tau}, None
        if self.kind == "hmm":
            return self._hmm_state(train, days)
        raise ValueError(f"unknown regime definition {self.kind!r}")

    def _hmm_state(self, train: pd.DataFrame, days: pd.DataFrame) -> tuple[pd.Series, dict, pd.Series]:
        scaler = WindowScaler.fit(train[HMM_FEATURES].to_numpy(dtype=np.float64))
        x_train = scaler.transform(train[HMM_FEATURES].to_numpy(dtype=np.float64)).astype(np.float64)
        # Start EM from the split of the training days at the median of log VIX.
        init = (x_train[:, 0] > np.median(x_train[:, 0])).astype(int)
        model = GaussianHMM.fit(x_train, init)
        turbulent = int(np.argmax(model.mu[:, 0]))

        # Filter forward from the first training day; each day only sees itself and the past.
        later = days.loc[days.index >= train.index[0]]
        x = scaler.transform(later[HMM_FEATURES].to_numpy(dtype=np.float64)).astype(np.float64)
        filtered = model.filter(x)
        p_now = pd.Series(filtered[:, turbulent], index=later.index).reindex(days.index)
        p_ahead = pd.Series(model.predict_ahead(filtered, self.horizon)[:, turbulent], index=later.index)
        state = (p_now > 0.5).astype(float).where(p_now.notna())
        info = {
            "hmm_stay_calm": model.A[1 - turbulent, 1 - turbulent],
            "hmm_stay_turbulent": model.A[turbulent, turbulent],
            "hmm_mean_vix_calm": float(np.exp(model.mu[1 - turbulent, 0] * scaler.scale_[0] + scaler.center_[0])),
            "hmm_mean_vix_turbulent": float(np.exp(model.mu[turbulent, 0] * scaler.scale_[0] + scaler.center_[0])),
            "hmm_iter": model.n_iter,
        }
        return state, info, p_ahead.reindex(days.index)


# --- models ----------------------------------------------------------------------


def _fit_logit(x: np.ndarray, y: np.ndarray, c: float) -> LogisticRegression:
    # scikit-learn 1.10 renames C to alpha = 1 / C; C keeps working and older versions need it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(C=c, max_iter=5000).fit(x, y)


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    return log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])


@dataclass
class WindowData:
    """Arrays of one rolling window: fit and validation parts of the training window, and the test month."""

    x_fit: np.ndarray
    y_fit: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    v_train: np.ndarray
    v_test: np.ndarray
    s_train: np.ndarray
    s_test: np.ndarray
    info: dict = field(default_factory=dict)


Model = Callable[[WindowData], tuple[np.ndarray, dict]]


def constant(w: WindowData) -> tuple[np.ndarray, dict]:
    """Training frequency of the turbulent regime, used when the training labels hold one class."""
    rate = float(np.clip(w.y_train.mean(), 1e-3, 1 - 1e-3))
    return np.full(len(w.x_test), rate), {"constant": True}


def persistence(w: WindowData) -> tuple[np.ndarray, dict]:
    """Two-state Markov chain: P(R_{d+h} = 1 | R_d) estimated on the training window."""
    p = np.array([w.y_train[w.s_train == k].mean() if (w.s_train == k).any() else w.y_train.mean() for k in (0, 1)])
    return p[w.s_test], {"p_stay_calm": 1 - p[0], "p_stay_turbulent": p[1]}


def router_logit(w: WindowData) -> tuple[np.ndarray, dict]:
    """Unregularised logistic regression on the raw vol-of-vol: gives tau and s of the router."""
    m = _fit_logit(w.v_train[:, None], w.y_train, c=1e6)
    b0, b1 = float(m.intercept_[0]), float(m.coef_[0, 0])
    return m.predict_proba(w.v_test[:, None])[:, 1], {"router_tau": -b0 / b1, "router_s": b1}


LOGIT_GRID = (0.01, 0.1, 1.0, 10.0)


def _can_select(w: WindowData) -> bool:
    """Hyper-parameters are chosen on validation only if the fit part holds both classes.

    A validation part with one class still scores the candidates (log-loss penalises the
    probability given to the absent class), so it is kept.
    """
    return len(np.unique(w.y_fit)) == 2


def logit_l2(w: WindowData) -> tuple[np.ndarray, dict]:
    """Ridge logistic regression on all daily features; C chosen by validation log-loss, then refit."""
    c = 1.0
    if _can_select(w):
        scores = {c: _logloss(w.y_val, _fit_logit(w.x_fit, w.y_fit, c).predict_proba(w.x_val)[:, 1]) for c in LOGIT_GRID}
        c = min(scores, key=scores.get)
    m = _fit_logit(w.x_train, w.y_train, c)
    return m.predict_proba(w.x_test)[:, 1], {"C": c, "coef": m.coef_[0].copy()}


ENET_GRID = tuple((c, r) for c in LOGIT_GRID for r in (0.1, 0.5, 0.9))


def _fit_enet(x: np.ndarray, y: np.ndarray, c: float, l1_ratio: float) -> LogisticRegression:
    # Recent scikit-learn selects the penalty with ``l1_ratio`` alone; versions before 1.8 also
    # need ``penalty="elasticnet"``.
    extra = {"penalty": "elasticnet"} if "penalty" in inspect.signature(LogisticRegression).parameters else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(C=c, l1_ratio=l1_ratio, solver="saga", max_iter=5000, tol=1e-4, **extra).fit(x, y)


def logit_enet(w: WindowData) -> tuple[np.ndarray, dict]:
    """Elastic-net logistic regression; C and l1_ratio chosen by validation log-loss, then refit."""
    c, r = 1.0, 0.5
    if _can_select(w):
        scores = {
            cr: _logloss(w.y_val, _fit_enet(w.x_fit, w.y_fit, *cr).predict_proba(w.x_val)[:, 1]) for cr in ENET_GRID
        }
        c, r = min(scores, key=scores.get)
    m = _fit_enet(w.x_train, w.y_train, c, r)
    return m.predict_proba(w.x_test)[:, 1], {"C": c, "l1_ratio": r, "n_zero": int((m.coef_[0] == 0).sum())}


def lda(w: WindowData) -> tuple[np.ndarray, dict]:
    """Linear discriminant analysis with Ledoit-Wolf shrinkage of the common covariance."""
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(w.x_train, w.y_train)
    return m.predict_proba(w.x_test)[:, 1], {}


GBM_GRID = ({"max_depth": 2, "max_iter": 150}, {"max_depth": 3, "max_iter": 150}, {"max_depth": 2, "max_iter": 400})


def gbm(w: WindowData) -> tuple[np.ndarray, dict]:
    """Shallow gradient-boosted trees, chosen on the validation part and recalibrated on it (Platt)."""

    def make(params: dict) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            learning_rate=0.05, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
            random_state=cfg.SEED, **params,
        ).fit(w.x_fit, w.y_fit)  # fmt: skip

    if len(np.unique(w.y_fit)) < 2:
        return constant(w)
    fitted = [make(p) for p in GBM_GRID]
    scores = [_logloss(w.y_val, m.predict_proba(w.x_val)[:, 1]) for m in fitted]
    best = int(np.argmin(scores))
    if len(np.unique(w.y_val)) < 2:  # no recalibration possible
        return fitted[best].predict_proba(w.x_test)[:, 1], {"gbm": best, "calibrated": False}
    with warnings.catch_warnings():  # the frozen estimator makes the cross-validation warning moot
        warnings.simplefilter("ignore", UserWarning)
        cal = CalibratedClassifierCV(FrozenEstimator(fitted[best]), method="sigmoid").fit(w.x_val, w.y_val)
    return cal.predict_proba(w.x_test)[:, 1], {"gbm": best, "calibrated": True}


MODELS: dict[str, Model] = {
    "persistence": persistence,
    "router_logit_v": router_logit,
    "logit_l2": logit_l2,
    "logit_enet": logit_enet,
    "lda": lda,
    "gbm": gbm,
}


# --- protocol --------------------------------------------------------------------


def month_windows(days: pd.DatetimeIndex, train_months: int = cfg.TRAIN_MONTHS, n_test: int = cfg.N_TEST_MONTHS):
    """Rolling windows on the daily index: ``(train_mask, test_mask, test_month)``, as in Task 1.

    The training window is the ``train_months`` calendar months before the test month; in the
    first windows it starts with the warm-up of the rolling features, so it holds a few days less.
    """
    months = days.to_period("M")
    last = months.max()
    for k in range(n_test - 1, -1, -1):
        test_month = last - k
        train = (months >= test_month - train_months) & (months < test_month)
        yield np.asarray(train), np.asarray(months == test_month), test_month


def run_rolling(
    days: pd.DataFrame,
    spec: LabelSpec,
    models: dict[str, Model] = MODELS,
    features: Sequence[str] = DAILY_FEATURES,
    val_share: float = 0.2,
    embargo: int = cfg.VOV_WINDOW,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample regime probabilities for every test day, and per-window parameters.

    Inside each 36-month window, the last ``val_share`` of the days is the validation part and the
    ``embargo`` days before it are left out of the fit part, because the rolling vol-of-vol of the
    two sides would otherwise share innovations. Training rows whose label is observed after the
    first test day are dropped. ``tau``, the scaler and every model see the training window only.
    """
    cols = list(features)
    preds, params = [], []
    dates = days.index
    for train_mask, test_mask, month in month_windows(dates):
        train, test = days.loc[train_mask], days.loc[test_mask]
        state_all, label_info, own_forecast = spec.fit_state(train, days)
        label_all = state_all.shift(-spec.horizon)
        label_date = pd.Series(dates, index=dates).shift(-spec.horizon)

        keep = (label_date.loc[train.index] <= test.index[0]) & state_all.loc[train.index].notna()
        train = train.loc[keep.to_numpy()]
        y_train = label_all.loc[train.index].to_numpy(dtype=int)
        n_val = int(round(val_share * len(train)))
        fit_idx = np.arange(len(train) - n_val - embargo)
        val_idx = np.arange(len(train) - n_val, len(train))

        scaler = WindowScaler.fit(train[cols].to_numpy(dtype=np.float64))
        x_train = scaler.transform(train[cols].to_numpy(dtype=np.float64))
        w = WindowData(
            x_fit=x_train[fit_idx], y_fit=y_train[fit_idx],
            x_val=x_train[val_idx], y_val=y_train[val_idx],
            x_train=x_train, y_train=y_train,
            x_test=scaler.transform(test[cols].to_numpy(dtype=np.float64)),
            v_train=train["VOV"].to_numpy(), v_test=test["VOV"].to_numpy(),
            s_train=state_all.loc[train.index].to_numpy(dtype=int), s_test=state_all.loc[test.index].to_numpy(dtype=int),
        )  # fmt: skip

        out = pd.DataFrame(
            {
                "test_month": str(month),
                "VOV": test["VOV"],
                "VIX": test["VIX"],
                "state": w.s_test,
                "label": label_all.loc[test.index],
                "label_date": label_date.loc[test.index],
            },
            index=test.index,
        )
        row = {"test_month": str(month), "train_days": len(train), "train_rate": y_train.mean()} | label_info
        if own_forecast is not None:
            out["p_hmm_filter"] = own_forecast.loc[test.index]
        single_class = len(np.unique(y_train)) < 2
        for name, model in models.items():
            # With one class in the training labels, no classifier can be fitted.
            p, info = constant(w) if single_class and name != "persistence" else model(w)
            out[f"p_{name}"] = p
            for k, v in info.items():
                if k == "coef":
                    row |= {f"coef_{c}": b for c, b in zip(cols, v)}
                else:
                    row[f"{name}_{k}" if not k.startswith("router") else k] = v
        preds.append(out)
        params.append(row)

    pred = pd.concat(preds)
    # The last day(s) of the sample have no observable label.
    pred = pred.dropna(subset=["label"]).astype({"label": int})
    return pred, pd.DataFrame(params).set_index("test_month")


# --- metrics ---------------------------------------------------------------------


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Ranking, probability and decision metrics suited to imbalanced classes."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    both = len(np.unique(y)) == 2
    hard = (p >= threshold).astype(int)
    return {
        "n": len(y),
        "positive_rate": y.mean(),
        "pr_auc": average_precision_score(y, p) if both else np.nan,
        "roc_auc": roc_auc_score(y, p) if both else np.nan,
        "brier": brier_score_loss(y, p),
        "log_loss": _logloss(y, p),
        "balanced_acc": balanced_accuracy_score(y, hard) if both else np.nan,
        "f1": f1_score(y, hard, zero_division=0),
    }


def metrics_table(pred: pd.DataFrame, models: Sequence[str] = tuple(MODELS), by: str | None = None) -> pd.DataFrame:
    """Metrics of each model on the pooled out-of-sample days, optionally grouped (e.g. by year)."""
    groups = [("all", pred)] if by is None else list(pred.groupby(by))
    rows = [
        {"group": g, "model": m} | classification_metrics(df["label"], df[f"p_{m}"])
        for g, df in groups
        for m in models
    ]
    return pd.DataFrame(rows)


def transition_rate(pred: pd.DataFrame) -> float:
    """Share of test days on which the regime changes between d and d+h."""
    return float((pred["state"] != pred["label"]).mean())


def routing_weight(v: np.ndarray, tau: float, s: float) -> np.ndarray:
    """rho(v; tau, s) = 1 / (1 + exp(-s (v - tau)))."""
    return 1.0 / (1.0 + np.exp(-s * (np.asarray(v) - tau)))


# --- comparison of regime definitions ---------------------------------------------


def spell_lengths(state: pd.Series) -> pd.Series:
    """Lengths, in trading days, of the uninterrupted turbulent spells of a 0/1 series."""
    s = state.astype(int)
    starts = (s.diff().fillna(s.iloc[0]) != 0).cumsum()
    runs = s.groupby(starts).agg(["first", "size"])
    return runs.loc[runs["first"] == 1, "size"]


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    """Agreement between two 0/1 labelings beyond what their base rates imply."""
    a, b = a.astype(int).to_numpy(), b.astype(int).to_numpy()
    observed = (a == b).mean()
    expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - expected) / (1 - expected)) if expected < 1 else np.nan


def definition_profile(pred: pd.DataFrame, reference: pd.Series) -> dict:
    """How a regime definition behaves on the test days: frequency, persistence, agreement."""
    state = pred["state"]
    spells = spell_lengths(state)
    return {
        "turbulent_share": state.mean(),
        "regime_changes_per_year": float((state.diff().abs() > 0).sum() / (len(state) / 252)),
        "mean_turbulent_spell": spells.mean() if len(spells) else np.nan,
        "kappa_vs_reference": cohen_kappa(state, reference.reindex(state.index)),
        "months_without_turbulence": int((pred.groupby("test_month")["state"].max() == 0).sum()),
    }


def brier_skill(table: pd.DataFrame, baseline: str = "persistence") -> pd.Series:
    """1 - Brier(model) / Brier(baseline) within each group of a metrics table."""
    base = table.loc[table["model"] == baseline].set_index("group")["brier"]
    return 1.0 - table["brier"] / table["group"].map(base)
