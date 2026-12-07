"""Train models, compare with non-AI baselines on held-out 2026 data, and save results + figures.

Usage:  python src/train_evaluate.py
Output: results/metrics.json, results/test_predictions.csv, models/gbm.pkl, docs/figures/*.png
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (CAPACITY, DAY_START_HOUR, FIG_DIR, FIRST_MONTH, FOCUS_STATIONS, RESULTS_DIR,
                    RISK_HIGH, RISK_MEDIUM, ROOT)
from features import DROP_FEATURES, FEATURES, LAG_COLS, PLAN_FEATURES, WEATHER_COLS, load_model_table

TRAIN_END, VAL_END, TEST_END = "2025-07-01", "2026-01-01", "2026-11-01"
SEED = 0


def split(df):
    df = df[(df["station_open"] == 1) & df[LAG_COLS].notna().all(axis=1)]
    train = df[df["hour"] < TRAIN_END]
    val = df[(df["hour"] >= TRAIN_END) & (df["hour"] < VAL_END)]
    test = df[(df["hour"] >= VAL_END) & (df["hour"] < TEST_END)]
    return train, val, test


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "bias": float(np.mean(p - y))}


def make_ridge(features=FEATURES):
    cats = ["station_code", "hour_of_day", "day_of_week", "month"]
    nums = [c for c in features if c not in cats]
    # Ridge cannot handle missing values (e.g. no history from a year earlier): fill with the median.
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                             ("num", num_pipe, nums)])
    return make_pipeline(pre, Ridge(alpha=1.0))


def make_gbm(features=FEATURES, **kw):
    cat_mask = [c == "station_code" for c in features]
    return HistGradientBoostingRegressor(loss="poisson", categorical_features=cat_mask,
                                         random_state=SEED, **kw)


def tune_gbm(train, val):
    """Small grid search on the validation period (never on test)."""
    best, best_mae, log = None, np.inf, []
    for lr in (0.05, 0.1):
        for leaves in (31, 63):
            for iters in (300, 600):
                m = make_gbm(learning_rate=lr, max_leaf_nodes=leaves, max_iter=iters)
                m.fit(train[FEATURES], train["pickups"])
                mae = mean_absolute_error(val["pickups"], m.predict(val[FEATURES]))
                log.append({"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": iters,
                            "val_MAE": round(float(mae), 4)})
                if mae < best_mae:
                    best, best_mae = dict(learning_rate=lr, max_leaf_nodes=leaves, max_iter=iters), mae
    return best, log


def baseline_hist_mean(train, test, target="pickups"):
    """Non-AI rule: average of `target` for this station, weekday and hour in the training period."""
    table = train.groupby(["station_id", "day_of_week", "hour_of_day"])[target].mean()
    keys = pd.MultiIndex.from_frame(test[["station_id", "day_of_week", "hour_of_day"]])
    return table.reindex(keys).fillna(train[target].mean()).to_numpy()


def risk_level(cum_net, capacity):
    """0 = low, 1 = medium, 2 = high, for 'no bike' (cum_net > 0) or 'no free dock' (cum_net < 0)."""
    share = np.abs(cum_net) / capacity
    return np.where(share >= RISK_HIGH, 2, np.where(share >= RISK_MEDIUM, 1, 0))


def evaluate_net_flow(test, methods):
    """Check the basis of the empty/full risk at the focus stations.

    methods: {name: (predicted pickups, predicted drop-offs)}, arrays aligned with `test` rows.
    Reports the error of the cumulative net flow (pickups - drop-offs since DAY_START_HOUR, in bikes)
    and how often the predicted risk level matches the level computed from the real trips.
    """
    t = test[["station_id", "hour", "hour_of_day", "pickups", "dropoffs"]].copy()
    for name, (pick, drop) in methods.items():
        t[name] = pick - drop
    t = t[t["station_id"].isin(CAPACITY) & (t["hour_of_day"] >= DAY_START_HOUR)]
    t["date"] = t["hour"].dt.date
    groups = [t["station_id"], t["date"]]
    actual = (t["pickups"] - t["dropoffs"]).groupby(groups).cumsum().to_numpy()
    cap = t["station_id"].map(CAPACITY).to_numpy()
    signed = lambda c: risk_level(c, cap) * np.sign(c)  # +2 no bike ... -2 no dock
    true_lvl = signed(actual)
    out = {"n_station_hours": len(t), "share_hours_high_risk_actual": float(np.mean(np.abs(true_lvl) == 2))}
    for name in methods:
        pred = t[name].groupby(groups).cumsum().to_numpy()
        lvl = signed(pred)
        high_true, high_pred = np.abs(true_lvl) == 2, np.abs(lvl) == 2
        out[name] = {
            "cum_net_MAE": float(np.mean(np.abs(pred - actual))),
            "risk_level_accuracy": float(np.mean(lvl == true_lvl)),
            "high_risk_recall": float(np.mean(lvl[high_true] == true_lvl[high_true])) if high_true.any() else None,
            "high_risk_precision": float(np.mean(lvl[high_pred] == true_lvl[high_pred])) if high_pred.any() else None,
            # The costly mistake for a rider: a truly high-risk hour shown as "fine". How often does the
            # planner at least warn (medium or high, same direction) in those hours?
            "high_risk_warned": float(np.mean((np.sign(lvl[high_true]) == np.sign(true_lvl[high_true]))
                                              & (np.abs(lvl[high_true]) >= 1))) if high_true.any() else None,
        }
    return out


def evaluate(test, preds):
    out = {"overall": {}, "focus_stations": {}, "by_condition": {}}
    y = test["pickups"].to_numpy()
    for name, p in preds.items():
        out["overall"][name] = metrics(y, p)
    for sid, sname in FOCUS_STATIONS.items():
        m = (test["station_id"] == sid).to_numpy()
        out["focus_stations"][f"{sid} {sname}"] = {n: metrics(y[m], p[m]) for n, p in preds.items()}
    conds = {
        "rainy hours (>1 mm)": test["precipitation"] > 1,
        "dry hours": test["precipitation"] == 0,
        "holidays": test["is_holiday"] == 1,
        "MIT term": test["mit_term"] == 1,
        "MIT break": test["mit_term"] == 0,
        "rush hours (7-9, 16-18)": test["hour_of_day"].isin([7, 8, 9, 16, 17, 18]),
        "night (0-5)": test["hour_of_day"].between(0, 5),
    }
    for cname, mask in conds.items():
        m = mask.to_numpy()
        if m.sum() == 0:
            continue
        out["by_condition"][cname] = {"n_hours": int(m.sum()),
                                      **{n: metrics(y[m], p[m])["MAE"] for n, p in preds.items()}}
    return out


def plot_figures(test, preds, importances, results):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"Same hour last week": "#9aa0a6", "Weekday-hour average": "#5f6368",
              "Ridge regression": "#f4a73b", "Ridge regression (7-day planning)": "#f7c77e", "Gradient boosting (no weather)": "#8ab4f8",
              "Gradient boosting": "#1a73e8", "Recent profile, 7-14 weeks ago": "#b0b6bd",
              "Gradient boosting (7-day planning)": "#0b3d91"}

    # 1. Overall MAE per model
    fig, ax = plt.subplots(figsize=(7, 3.5))
    names = list(preds)
    maes = [results["overall"][n]["MAE"] for n in names]
    ax.barh(names, maes, color=[colors[n] for n in names])
    for i, v in enumerate(maes):
        ax.text(v, i, f" {v:.3f}", va="center")
    ax.set_xlabel("Mean absolute error (pickups per station-hour), test Jan-Oct 2026")
    ax.invert_yaxis(); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "mae_by_model.png", dpi=150); plt.close(fig)

    # 2. One test week for each focus station
    week = (test["hour"] >= "2026-10-05") & (test["hour"] < "2026-10-12")
    fig, axes = plt.subplots(len(FOCUS_STATIONS), 1, figsize=(10, 7.5), sharex=True)
    for ax, (sid, sname) in zip(axes, FOCUS_STATIONS.items()):
        m = (week & (test["station_id"] == sid)).to_numpy()
        t = test.loc[m, "hour"]
        ax.plot(t, test.loc[m, "pickups"], color="black", lw=1.2, label="Actual")
        ax.plot(t, preds["Gradient boosting (7-day planning)"][m], color=colors["Gradient boosting"], lw=1.5,
                label="Gradient boosting (planning)")
        ax.plot(t, preds["Weekday-hour average"][m], color=colors["Weekday-hour average"], lw=1,
                ls="--", label="Weekday-hour average")
        ax.set_title(sname, loc="left", fontsize=10); ax.set_ylabel("pickups/h")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "focus_week.png", dpi=150); plt.close(fig)

    # 3. MAE by hour of day (all stations)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for n in ("Weekday-hour average", "Gradient boosting (7-day planning)"):
        err = pd.Series(np.abs(preds[n] - test["pickups"].to_numpy())).groupby(
            test["hour_of_day"].to_numpy()).mean()
        ax.plot(err.index, err.values, marker="o", ms=3, color=colors[n], label=n)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("MAE"); ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "mae_by_hour.png", dpi=150); plt.close(fig)

    # 4. Permutation importance
    imp = pd.Series(importances).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color=colors["Gradient boosting"])
    ax.set_xlabel("Increase in MAE when feature is shuffled")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "feature_importance.png", dpi=150); plt.close(fig)


def main():
    df = load_model_table()
    train, val, test = split(df)
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,} station-hours")

    best, grid_log = tune_gbm(train, val)
    print("best GBM params (validation):", best)

    # Refit on train+val, then touch the test set exactly once.
    trval = pd.concat([train, val])
    gbm = make_gbm(**best).fit(trval[FEATURES], trval["pickups"])
    ridge = make_ridge().fit(trval[FEATURES], trval["pickups"])
    # Ablation: the main model uses *observed* weather, but a real day-ahead forecast would only
    # have a weather *forecast*. Training without weather gives a lower bound on its value.
    no_wx = [c for c in FEATURES if c not in WEATHER_COLS]
    gbm_no_wx = make_gbm(no_wx, **best).fit(trval[no_wx], trval["pickups"])
    # 7-day planning model: only history that is >= 7 weeks old (trip data is published late).
    gbm_plan = make_gbm(PLAN_FEATURES, **best).fit(trval[PLAN_FEATURES], trval["pickups"])
    ridge_plan = make_ridge(PLAN_FEATURES).fit(trval[PLAN_FEATURES], trval["pickups"])

    preds = {
        "Same hour last week": test["lag_168h"].to_numpy(),
        "Weekday-hour average": baseline_hist_mean(trval, test),
        "Ridge regression": np.clip(ridge.predict(test[FEATURES]), 0, None),
        "Ridge regression (7-day planning)": np.clip(ridge_plan.predict(test[PLAN_FEATURES]), 0, None),
        "Gradient boosting (no weather)": gbm_no_wx.predict(test[no_wx]),
        "Gradient boosting": gbm.predict(test[FEATURES]),
        # Planning setting (what is known up to 7 weeks ahead):
        "Recent profile, 7-14 weeks ago": test["profile_w7_14"].fillna(test["lag_52w"]).fillna(0).to_numpy(),
        "Gradient boosting (7-day planning)": gbm_plan.predict(test[PLAN_FEATURES]),
    }
    results = evaluate(test, preds)
    results["gbm_params"] = best
    results["gbm_grid"] = grid_log
    results["split"] = {"train": f"{FIRST_MONTH} to {TRAIN_END}", "validation": f"{TRAIN_END} to {VAL_END}",
                        "test": f"{VAL_END} to {TEST_END}",
                        "n_train": len(train), "n_val": len(val), "n_test": len(test)}

    sample = test.sample(20000, random_state=SEED)
    # Importance for the planning model, the one used on the webpage.
    pi = permutation_importance(gbm_plan, sample[PLAN_FEATURES], sample["pickups"], n_repeats=3,
                                random_state=SEED, scoring="neg_mean_absolute_error")
    importances = dict(zip(PLAN_FEATURES, pi.importances_mean))
    results["permutation_importance"] = {k: float(v) for k, v in importances.items()}

    # ---- Drop-offs and net flow, the basis of the empty/full risk on the webpage ----
    gbm_drop = make_gbm(DROP_FEATURES, **best).fit(trval[DROP_FEATURES], trval["dropoffs"])
    drop_gbm = gbm_drop.predict(test[DROP_FEATURES])
    drop_rule = baseline_hist_mean(trval, test, target="dropoffs")
    yd = test["dropoffs"].to_numpy()
    results["dropoffs"] = {"Weekday-hour average": metrics(yd, drop_rule),
                           "Gradient boosting (7-day planning)": metrics(yd, drop_gbm)}
    results["net_flow"] = evaluate_net_flow(test, {
        "Weekday-hour average": (preds["Weekday-hour average"], drop_rule),
        "Gradient boosting (7-day planning)": (preds["Gradient boosting (7-day planning)"], drop_gbm)})

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    out = test[["station_id", "station_name", "hour", "pickups", "dropoffs"]].copy()
    for n, p in preds.items():
        out[n] = np.round(p, 3)
    out["Dropoffs: weekday-hour average"] = np.round(drop_rule, 3)
    out["Dropoffs: gradient boosting (7-day planning)"] = np.round(drop_gbm, 3)
    out.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "gbm.pkl", "wb") as f:
        pickle.dump({"model": gbm, "features": FEATURES,
                     "station_codes": dict(zip(df["station_id"], df["station_code"]))}, f)

    # Deployment copy of the planning model, refit on ALL labelled data (incl. the test period)
    # after evaluation, so the live forecasts use the most recent patterns.
    full = pd.concat([trval, test])
    gbm_plan_live = make_gbm(PLAN_FEATURES, **best).fit(full[PLAN_FEATURES], full["pickups"])
    with open(ROOT / "models" / "gbm_plan.pkl", "wb") as f:
        pickle.dump({"model": gbm_plan_live, "features": PLAN_FEATURES, "trained_through": str(full["hour"].max()),
                     "station_codes": dict(zip(df["station_id"], df["station_code"]))}, f)

    gbm_drop_live = make_gbm(DROP_FEATURES, **best).fit(full[DROP_FEATURES], full["dropoffs"])
    with open(ROOT / "models" / "gbm_plan_drop.pkl", "wb") as f:
        pickle.dump({"model": gbm_drop_live, "features": DROP_FEATURES, "trained_through": str(full["hour"].max()),
                     "station_codes": dict(zip(df["station_id"], df["station_code"]))}, f)

    plot_figures(test, preds, importances, results)
    print(json.dumps({"dropoffs": results["dropoffs"], "net_flow": results["net_flow"]}, indent=2))
    print(json.dumps(results["overall"], indent=2))
    print(json.dumps(results["focus_stations"], indent=2))
    print(json.dumps(results["by_condition"], indent=2))


if __name__ == "__main__":
    main()
