"""
Model vs no-model baseline (report section 6).  Author: Eric Lee.

Everything is scored on the 6 held-out weekdays (Nov 23, 24, 30, Dec 1-3) with
the mean absolute error (MAE) in minutes:  MAE = mean |predicted - observed|.

Predictors
* model (shared beta)  -- the fitted BPR model (congestion_model.predict)
* no-model baseline    -- for each pair and 10-minute slot, the average of the
                          7 training weekdays (a lookup table, nothing fitted)
* Mapbox typical       -- Mapbox's own "typical" travel time

Uncertainty: readings from one afternoon move together, so we resample whole
test days with replacement (a bootstrap) and keep the middle 90%.  Randomness
only enters through an ``rng`` argument; the notebook records the seeds.
Written with AI help (Claude); checked by reproducing the notebook's earlier
numbers exactly and by ``identical_days_check``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import congestion_model as cm

MODEL = "model (shared beta)"
SLOT_MEAN = "baseline: same-slot mean of train days"
MAPBOX = "baseline: Mapbox typical"
TRIP_AVG = "trip average (ignores time of day)"
CONST_T0 = "constant t0 (empty-road time)"
FLOOR = "noise floor: test-day slot median (uses test data; not a baseline)"


# ---------------------------------------------------------------- scores
def predictions(train, test, fits, profile) -> dict:
    """Predictions (seconds, one per test row) of the model and the two baselines."""
    return {MODEL: cm.predict(test, fits, profile),
            SLOT_MEAN: cm.baseline_slot_mean(train, test),
            MAPBOX: cm.baseline_mapbox_typical(test)}


def mae(df, pred_s) -> float:
    """MAE in minutes of predictions ``pred_s`` (seconds) against ``df.duration_s``."""
    return cm.score(df.duration_s.values, pred_s)["MAE_min"]


def score_table(test, preds) -> pd.DataFrame:
    """MAE, RMSE and bias (predicted - observed) in minutes for each predictor."""
    rows = [(name, *cm.score(test.duration_s.values, p).values()) for name, p in preds.items()]
    return pd.DataFrame(rows, columns=["predictor", "MAE_min", "RMSE_min", "bias_min"])


def _errors_min(test, pred_s) -> np.ndarray:
    """Signed error (predicted - observed) in minutes, one per test row."""
    return (np.asarray(pred_s) - test.duration_s.values) / 60.0


def by_day(test, pred_model, pred_base) -> pd.DataFrame:
    """MAE and bias of model and baseline on each test day (diff > 0: baseline better)."""
    em, eb = _errors_min(test, pred_model), _errors_min(test, pred_base)
    rows = []
    for d in sorted(test.date.unique()):
        m = test.date.values == d
        rows.append((d, pd.Timestamp(d).strftime("%a"), int(m.sum()),
                     np.mean(np.abs(em[m])), np.mean(np.abs(eb[m])),
                     np.mean(np.abs(em[m])) - np.mean(np.abs(eb[m])),
                     np.mean(em[m]), np.mean(eb[m])))
    return pd.DataFrame(rows, columns=["date", "weekday", "n", "model_MAE", "base_MAE", "diff",
                                       "model_bias", "base_bias"])


def by_pair(test, pred_model, pred_base) -> pd.DataFrame:
    """MAE (minutes) of model and baseline for each pair."""
    em, eb = np.abs(_errors_min(test, pred_model)), np.abs(_errors_min(test, pred_base))
    rows = [(p, float(em[test.pair.values == p].mean()), float(eb[test.pair.values == p].mean()))
            for p in sorted(test.pair.unique())]
    return pd.DataFrame(rows, columns=["pair", "model_MAE_min", "baseline_MAE_min"])


# ---------------------------------------------------------------- uncertainty (bootstrap over days)
def paired_day_bootstrap(test, pred_a, pred_b, rng, n_boot=2000, level=0.90):
    """Mean |error| difference (a minus b) in minutes, with a 90% day-bootstrap interval.

    Makes the same calls on ``rng`` as the notebook did before this file
    existed, so the shared generator (and the later beta interval) is unchanged.
    Returns (per-row differences, lo, hi, bootstrap means).
    """
    diff = np.abs(pred_a - test.duration_s.values) / 60 - np.abs(pred_b - test.duration_s.values) / 60
    days = sorted(test.date.unique())
    bs = [np.concatenate([diff[test.date.values == x] for x in rng.choice(days, len(days))]).mean()
          for _ in range(n_boot)]
    lo, hi = np.quantile(bs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return diff, float(lo), float(hi), np.asarray(bs)


def _resample_rows(test, rng, n_boot):
    """Yield, n_boot times, the test rows of a resample of whole test days."""
    days = sorted(test.date.unique())
    idx = [np.flatnonzero(test.date.values == d) for d in days]
    for _ in range(n_boot):
        yield np.concatenate([idx[j] for j in rng.integers(0, len(days), len(days))])


def mae_intervals(test, preds, rng, n_boot=2000, level=0.90) -> pd.DataFrame:
    """90% day-bootstrap interval for each predictor's MAE (same resampled days for all)."""
    abs_err = {k: np.abs(_errors_min(test, p)) for k, p in preds.items()}
    boot = {k: [] for k in preds}
    for rows in _resample_rows(test, rng, n_boot):
        for k in preds:
            boot[k].append(abs_err[k][rows].mean())
    q = [(1 - level) / 2, 1 - (1 - level) / 2]
    out = [(k, abs_err[k].mean(), *np.quantile(boot[k], q), np.std(boot[k], ddof=1)) for k in preds]
    return pd.DataFrame(out, columns=["predictor", "MAE_min", "lo90", "hi90", "boot_sd"])


# ---------------------------------------------------------------- simpler guesses, for scale
def reference_maes(train, test, t0) -> pd.DataFrame:
    """MAE of two simpler guesses, plus the noise floor.

    * trip average: each pair's training average at every slot (no time of day)
    * constant t0: the empty-road time at every slot (the model with A = 0)
    * noise floor: each pair-slot's median over the test days themselves.  It
      uses the answers, so it is a lower bound, not a baseline.
    """
    floor = test.groupby([test.pair, test.slot]).duration_s.transform("median").values
    rows = [(TRIP_AVG, mae(test, test.pair.map(train.groupby("pair").duration_s.mean()).values), False),
            (CONST_T0, mae(test, test.pair.map(t0).values), False),
            (FLOOR, mae(test, floor), True)]
    return pd.DataFrame(rows, columns=["reference", "MAE_min", "uses_test_data"])


def slot_day_spread(train) -> float:
    """Typical day-to-day SD of one pair-slot in the training data, minutes."""
    return float((train.groupby(["pair", "slot"]).duration_s.std() / 60).mean())


# ---------------------------------------------------------------- assumption checks
def weekday_repeat_test(train, test, fits, profile) -> dict:
    """Check "every weekday afternoon is the same": are Mondays different?

    Noticed after looking at the data, so this describes what we saw.
    Returns each day's mean model miss (predicted - observed), the ranks of
    the 3 Mondays among the 13 days (1 = most over-predicted), and on test
    days the mean miss on Mondays vs Tue-Thu for model and baseline.
    """
    both = pd.concat([train.assign(set="train"), test.assign(set="test")])
    resid = _errors_min(both, cm.predict(both, fits, profile))
    day = (pd.DataFrame({"date": both.date.values, "set": both.set.values, "r": resid})
           .groupby(["date", "set"]).r.mean().reset_index().rename(columns={"r": "model_resid"}))
    day.insert(1, "weekday", [pd.Timestamp(d).strftime("%a") for d in day.date])
    is_mon = (day.weekday == "Mon").values
    order = (-day.model_resid.values).argsort().argsort() + 1
    mon = (pd.to_datetime(test.date).dt.weekday == 0).values
    em = _errors_min(test, cm.predict(test, fits, profile))
    eb = _errors_min(test, cm.baseline_slot_mean(train, test))
    return {"day_resid": day, "monday_ranks": sorted(order[is_mon].tolist()),
            "model_mon": float(em[mon].mean()), "model_tue_thu": float(em[~mon].mean()),
            "base_mon": float(eb[mon].mean()), "base_tue_thu": float(eb[~mon].mean())}


def identical_days_check(train) -> float:
    """Verification: if every training day is identical, the baseline must be exact (MAE 0)."""
    first = train[train.date == sorted(train.date.unique())[0]]
    synth = pd.concat([first.assign(date=d) for d in sorted(train.date.unique())])
    return mae(first, cm.baseline_slot_mean(synth, first))


# ---------------------------------------------------------------- figure
def fig_validation_by_day(per_day, mae_ci, mapbox_by_day, refs, gap, path=None):
    """(a) MAE on each test day and pooled with 90% intervals; (b) model minus baseline per day."""
    import matplotlib.pyplot as plt

    blue, orange, aqua, ink, grey = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
    labels = [f"{w} {pd.Timestamp(d):%b %-d}" for d, w in zip(per_day.date, per_day.weekday)]
    x = np.arange(len(per_day))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4), dpi=200, gridspec_kw={"width_ratios": [1.45, 1]})
    series = [(MODEL, "model", per_day.model_MAE.values, blue, "o"),
              (SLOT_MEAN, "no-model baseline (training-day slot mean)", per_day.base_MAE.values, orange, "s"),
              (MAPBOX, "Mapbox typical", mapbox_by_day.reindex(per_day.date).values, aqua, "^")]
    xp = len(per_day) + 0.6
    for j, (key, lab, vals, col, mk) in enumerate(series):
        off = (j - 1) * 0.12
        a.plot(x + off, vals, mk, color=col, ms=8, label=lab, mec="white", mew=1)
        r = mae_ci.set_index("predictor").loc[key]
        a.errorbar(xp + off, r.MAE_min, yerr=[[r.MAE_min - r.lo90], [r.hi90 - r.MAE_min]],
                   fmt=mk, color=col, ms=8, mec="white", mew=1, capsize=3, lw=1.5)
    rr = refs.set_index("reference").MAE_min
    a.axhline(rr[TRIP_AVG], ls="--", lw=1, color=grey)
    a.text(-0.45, rr[TRIP_AVG] + 0.03, f"trip average, no time of day ({rr[TRIP_AVG]:.2f})", color=ink, fontsize=8)
    a.axhline(rr[FLOOR], ls=":", lw=1.2, color=grey)
    a.text(-0.45, rr[FLOOR] - 0.09, f"noise floor from test days ({rr[FLOOR]:.2f})", color=ink, fontsize=8)
    a.axvline(len(per_day) - 0.2, color="#d0d0d0", lw=0.8)
    a.set_xticks(list(x) + [xp]); a.set_xticklabels(labels + ["all 6 days\n(90% interval)"], fontsize=8.5)
    a.set_ylabel("held-out mean absolute error (minutes)")
    a.set_xlabel("test day (2026)")
    a.set_ylim(0, max(2.0, float(np.nanmax(series[2][2])) + 0.15))
    a.set_title("(a) Error on each held-out weekday", loc="left", fontsize=10.5)
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)

    m, lo, hi = gap
    b.axhspan(lo, hi, color=blue, alpha=0.12, lw=0, label="90% day-bootstrap interval")
    b.axhline(m, color=blue, lw=1.5, label=f"all 6 days: {m:+.3f} min [{lo:+.3f}, {hi:+.3f}]")
    b.axhline(0, color=ink, lw=0.8)
    b.plot(x, per_day["diff"].values, "o", color=blue, ms=8, mec="white", mew=1, label="single test day")
    b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    b.set_xticks(x); b.set_xticklabels(labels, fontsize=8.5)
    b.set_ylabel("model MAE minus baseline MAE (minutes)")
    b.set_xlabel("test day (2026)")
    b.set_title("(b) Model minus baseline (> 0: baseline better)", loc="left", fontsize=10.5)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#ececec", lw=0.6)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path)
    return fig
