"""
Construction zone check: did the Mass Ave work slow down Harvard -> Porter?
Author: Eric Lee.  Written with AI help (Claude); checked by planted_effect_check.

City of Cambridge (https://www.cambridgema.gov/massavepartialconstruction):
trolley-pole removal on Mass Ave, Roseland St to Garden St, from the week of
Oct 13 2026, weekdays 7 am-4 pm.  Weekly list: Nov 9 pole bases, sidewalk,
trench repairs; Nov 16 no entry; Nov 23 sign installation; Nov 30 "No work onsite".

Treated trip: Harvard -> Porter (its route runs through the work zone).
Controls: the other 9 trips.  Days: the 13 locked weekdays, Nov 12 - Dec 3
(Nov 10 left out: only one reading per trip, at 5 pm).  Minutes throughout;
positive = Harvard -> Porter relatively slower.

Main check B:  gap(day) = HP's noon-4 pm average - the controls' average;
               B = mean gap Nov 12-24 - mean gap Nov 30-Dec 3 (work would make B > 0).
Planned check A: rise = 4-6 pm average - noon-4 pm average;
               A = rise(HP) - mean rise(controls) (work would make A < 0).
Uncertainty: SE of an average = SD / sqrt(n); for a difference
SE = sqrt(SE1^2 + SE2^2); results are reported as estimate +/- 2 SE.
No random numbers are used.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

TREATED = "harvard_to_porter"
CUT = 240                      # minutes after noon: 4:00 pm, end of city work hours
D = lambda m, d: dt.date(2026, m, d)          # noqa: E731
NOWORK = [D(11, 30), D(12, 1), D(12, 2), D(12, 3)]       # city: "No work onsite"
# Controls whose routes also run on Mass Ave near the ends of the work zone
# (Porter->Alewife starts on Mass Ave at Porter; Porter->Harvard ends on Mass Ave
# at Harvard).  Check B is repeated without them.
NEAR_ZONE = ["porter_to_alewife", "porter_to_harvard"]


def schedule_status(day: dt.date) -> str:
    """What the city's weekly list says for a 2026 weekday."""
    if D(11, 9) <= day <= D(11, 13):
        return "listed: pole bases, sidewalk, trench repairs"
    if D(11, 16) <= day <= D(11, 20):
        return "no entry on city page"
    if D(11, 23) <= day <= D(11, 27):
        return "listed: sign installation"
    if D(11, 30) <= day <= D(12, 4):
        return "no work onsite"
    return "outside analysis window"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def analysis_days(weekday: pd.DataFrame, train_dates, test_dates, freeze: dt.date) -> pd.DataFrame:
    """Keep only the rows on the 13 locked train + test weekdays (checks the Dec 3 freeze)."""
    assert weekday.date.max() <= freeze, "rows after the data freeze"
    days = set(train_dates) | set(test_dates)
    wd = weekday[weekday.date.isin(days)].copy()
    assert wd.date.nunique() == len(days)
    return wd


def _pair_day_means(wd: pd.DataFrame, mask=None) -> pd.DataFrame:
    """Mean travel time in minutes; rows = day, columns = trip."""
    w = wd if mask is None else wd[mask]
    return w.groupby(["date", "pair"]).duration_s.mean().unstack() / 60


def se_of_mean(x) -> float:
    """Standard error of an average: SD / sqrt(n)."""
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x)))


# --------------------------------------------------------------------------- #
# Check B (main): work weeks vs the no-work week
# --------------------------------------------------------------------------- #
def daily_gap(wd: pd.DataFrame, treated: str = TREATED, cut: int = CUT) -> pd.Series:
    """gap(day) = treated trip's noon-4 pm mean minus the controls' average noon-4 pm mean (minutes)."""
    dm = _pair_day_means(wd, wd.slot < cut)
    return dm[treated] - dm.drop(columns=treated).mean(axis=1)


def work_vs_nowork(wd: pd.DataFrame, treated: str = TREATED, nowork=NOWORK) -> dict:
    """Check B: mean gap on work days minus mean gap in the no-work week, with SE and +/- 2 SE range."""
    g = daily_gap(wd, treated)
    work = g[g.index < min(nowork)]
    off = g[g.index.isin(nowork)]
    est = float(work.mean() - off.mean())
    se = float(np.sqrt(se_of_mean(work) ** 2 + se_of_mean(off) ** 2))
    return {"estimate": est, "se": se, "lo": est - 2 * se, "hi": est + 2 * se,
            "n_work": len(work), "n_nowork": len(off),
            "mean_work": float(work.mean()), "mean_nowork": float(off.mean()), "gap": g}


# --------------------------------------------------------------------------- #
# Check A (planned at Milestone 2): the afternoon rise
# --------------------------------------------------------------------------- #
def afternoon_rise(wd: pd.DataFrame, cut: int = CUT) -> pd.Series:
    """rise(trip) = mean 4-6 pm time minus mean noon-4 pm time, pooled over days (minutes)."""
    late = wd.slot >= cut
    g = wd.groupby(["pair", late]).duration_s.mean().unstack() / 60
    return g[True] - g[False]


def afternoon_rise_check(wd: pd.DataFrame, treated: str = TREATED) -> dict:
    """Check A: treated trip's afternoon rise minus the controls' average rise (minutes)."""
    rise = afternoon_rise(wd)
    ctrl = rise.drop(treated)
    return {"estimate": float(rise[treated] - ctrl.mean()), "treated_rise": float(rise[treated]),
            "control_rise": float(ctrl.mean()), "control_min": float(ctrl.min()),
            "control_max": float(ctrl.max())}


def pretend_check_A(wd: pd.DataFrame, treated: str = TREATED) -> pd.DataFrame:
    """Check A's assumption: A computed as if each control were the construction trip.

    None of the controls went through the work zone, so these values show how
    big A comes out with no construction at all.
    """
    rise = afternoon_rise(wd)
    rows = []
    for p in rise.index:
        others = rise.drop([p] if p == treated else [p, treated])
        rows.append((p, float(rise[p] - others.mean())))
    return pd.DataFrame(rows, columns=["pair", "pretend_A_min"])


# --------------------------------------------------------------------------- #
# Verification and link to the model
# --------------------------------------------------------------------------- #
def planted_effect_check(wd: pd.DataFrame, treated: str = TREATED, plant_s: float = 12.0) -> dict:
    """Verification: add a known 12-second slowdown to HP's noon-4 pm readings.

    B must rise and A must fall by exactly 12 s (0.2 min); otherwise it stops.
    """
    planted = plant_s / 60
    m = (wd.pair == treated) & (wd.slot < CUT)
    w_b = wd.copy()
    w_b.loc[m & (wd.date < min(NOWORK)), "duration_s"] += plant_s
    w_a = wd.copy()
    w_a.loc[m, "duration_s"] += plant_s
    out = {"planted_min": planted,
           "B_shift": work_vs_nowork(w_b)["estimate"] - work_vs_nowork(wd)["estimate"],
           "A_shift": afternoon_rise_check(w_a)["estimate"] - afternoon_rise_check(wd)["estimate"]}
    assert abs(out["B_shift"] - planted) < 1e-9, out
    assert abs(out["A_shift"] + planted) < 1e-9, out
    return out


def capacity_equivalent(fits, profile, bound_min: float, treated: str = TREATED,
                        cut: int = CUT) -> dict:
    """Largest capacity loss k consistent with a slowdown of at most u minutes.

    In BPR, losing a share k of capacity multiplies the delay by (1 - k)^(-beta), so
    Dbar * ((1 - k)^(-beta) - 1) = u  gives  k = 1 - (1 + u / Dbar)^(-1/beta),
    where Dbar is the model's average noon-4 pm delay on HP.
    """
    f = next(x for x in fits if x.pair == treated)
    slots = np.arange(0, cut, 10)
    dbar = float(f.t0 * f.a * np.mean(np.power(profile(slots), f.beta)) / 60)
    k = 1 - (1 + bound_min / dbar) ** (-1 / f.beta)
    return {"mean_delay_min": dbar, "beta": f.beta, "bound_min": bound_min, "capacity_loss": float(k)}


def legacy_notebook_did(weekday: pd.DataFrame, treated: str = TREATED) -> float:
    """Check A as the notebook computed it before Dec 7 (14 days incl. Nov 10); keeps the old summary key."""
    wd = weekday[~weekday.date.isin({D(11, 25), D(11, 26), D(11, 27)})]
    return afternoon_rise_check(wd, treated)["estimate"]


# --------------------------------------------------------------------------- #
# Everything together
# --------------------------------------------------------------------------- #
def run(weekday: pd.DataFrame, train_dates, test_dates, freeze: dt.date, fits, profile) -> dict:
    """Run checks B and A (and B with only the far controls), the verification and the capacity link."""
    wd = analysis_days(weekday, train_dates, test_dates, freeze)
    days = sorted(wd.date.unique())

    B = work_vs_nowork(wd)
    B_far = work_vs_nowork(wd[~wd.pair.isin(NEAR_ZONE)])     # only controls away from the zone
    A = afternoon_rise_check(wd)
    pretend = pretend_check_A(wd)
    sd = float(pretend[pretend.pair != TREATED].pretend_A_min.std(ddof=1))
    A.update(spread_sd=sd, lo=A["estimate"] - 2 * sd, hi=A["estimate"] + 2 * sd)

    by_day = pd.DataFrame({"date": days,
                           "city_schedule": [schedule_status(d) for d in days],
                           "set": ["train" if d in set(train_dates) else "test" for d in days],
                           "gap_noon_4pm_min": B["gap"].values})
    summary = pd.DataFrame(
        [("B (main)", "noon-4 pm gap, work weeks Nov 12-24 minus no-work week Nov 30-Dec 3",
          B["estimate"], B["se"], B["lo"], B["hi"]),
         ("B (7 far controls)", "same, without the two controls that touch Mass Ave near the zone",
          B_far["estimate"], B_far["se"], B_far["lo"], B_far["hi"]),
         ("A (planned)", "afternoon rise, Harvard->Porter minus the 9 controls",
          A["estimate"], sd, A["lo"], A["hi"])],
        columns=["check", "what", "estimate_min", "uncertainty_min", "low_min", "high_min"])
    return {"B": B, "B_far": B_far, "A": A, "pretend": pretend, "planted": planted_effect_check(wd),
            "capacity": capacity_equivalent(fits, profile, B["hi"]),
            "by_day": by_day, "summary": summary, "days": days,
            "excluded": {"2026-11-10": "first day: one reading per trip, at 5 pm only",
                         "2026-11-25..27": "Thanksgiving week (not in the locked split)",
                         "after 2026-12-03": "data freeze"}}


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _pretty(pair: str) -> str:
    """'harvard_to_porter' -> 'Harvard→Porter'."""
    a, b = pair.split("_to_")
    return f"{a.title()}→{b.title()}"


def fig_construction(res: dict, path=None):
    """(a) Check B by day with the two period averages; (b) check A computed for every trip."""
    import matplotlib.pyplot as plt

    blue, orange, aqua, ink, grey = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
    style = {"listed: pole bases, sidewalk, trench repairs": (orange, "s", "city lists work"),
             "listed: sign installation": (orange, "s", None),
             "no entry on city page": (grey, "o", "no city entry (week of Nov 16)"),
             "no work onsite": (aqua, "D", "city: \"No work onsite\"")}
    bd, B, A = res["by_day"], res["B"], res["A"]
    x = np.arange(len(bd))
    g = bd.gap_noon_4pm_min.values
    work = np.flatnonzero(bd.city_schedule.values != "no work onsite")
    off = np.flatnonzero(bd.city_schedule.values == "no work onsite")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.3, 1]})

    a.axvspan(off.min() - 0.5, off.max() + 0.5, color=aqua, alpha=0.08, lw=0)
    a.hlines(B["mean_work"], work.min() - 0.4, work.max() + 0.4, color=orange, lw=2,
             label=f"average, work weeks ({len(work)} days)")
    a.hlines(B["mean_nowork"], off.min() - 0.4, off.max() + 0.4, color=aqua, lw=2,
             label=f"average, no-work week ({len(off)} days)")
    for st, (col, mk, lab) in style.items():
        m = bd.city_schedule.values == st
        if m.any():
            a.plot(x[m], g[m], mk, color=col, ms=8, mec="white", mew=1, label=lab)
    a.set_xticks(x)
    a.set_xticklabels([f"{pd.Timestamp(d):%b %-d}" for d in bd.date], rotation=45, ha="right", fontsize=8)
    a.set_xlabel("weekday (2026)")
    a.set_ylabel("noon-4 pm gap: Harvard→Porter minus\naverage of the 9 control trips (minutes)")
    a.set_title(f"(a) Main check B: work weeks vs no-work week\n"
                f"B = {B['estimate']:+.2f} min, range {B['lo']:+.2f} to {B['hi']:+.2f} (±2 SE)",
                loc="left", fontsize=10)
    a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)

    t = res["pretend"].sort_values("pretend_A_min").reset_index(drop=True)
    is_t = (t.pair == TREATED).values
    xi = np.arange(len(t))
    b.axhline(0, color=ink, lw=0.8)
    b.plot(xi[~is_t], t.pretend_A_min.values[~is_t], "o", color=grey, ms=8, mec="white",
           label="control trip pretending to be the construction trip")
    b.plot(xi[is_t], t.pretend_A_min.values[is_t], "o", color=blue, ms=10, mec="white",
           label="Harvard→Porter (real construction trip)")
    b.set_xticks(xi)
    b.set_xticklabels([_pretty(p) for p in t.pair], rotation=45, ha="right", fontsize=8)
    b.set_xlabel("trip")
    b.set_ylabel("afternoon rise minus the other\ntrips' average rise (minutes)")
    b.set_title(f"(b) Check A's assumption fails: trips differ by\nSD {A['spread_sd']:.2f} min with no construction",
                loc="left", fontsize=10)
    b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=1, frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ececec", lw=0.6)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path)
    return fig
