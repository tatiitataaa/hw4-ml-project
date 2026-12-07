"""The live forecast must compute history features exactly like training does."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import load_model_table, plan_features_for_hours  # noqa: E402


def test_plan_features_match_training():
    df = load_model_table()
    st = df[df["station_id"] == "M32042"].set_index("hour")
    observed = st["pickups"].where(st["station_open"] == 1)
    hours = pd.date_range("2026-10-05", periods=72, freq="h")
    live = plan_features_for_hours(observed, hours)
    for col in ["profile_w7_14", "lag_52w"]:
        np.testing.assert_allclose(live[col].to_numpy(), st.loc[hours, col].to_numpy(), rtol=1e-9)


def test_plan_features_far_future_use_available_history():
    df = load_model_table()
    st = df[df["station_id"] == "M32006"].set_index("hour")
    observed = st["pickups"].where(st["station_open"] == 1)
    last = st.index.max()
    hours = pd.date_range(last + pd.Timedelta(days=60), periods=24, freq="h")
    live = plan_features_for_hours(observed, hours)
    assert live["profile_w7_14"].notna().all()   # weeks 9-14 back are still inside the data
    assert live["lag_52w"].notna().all()


def test_dropoff_features_match_training():
    df = load_model_table()
    st = df[df["station_id"] == "M32006"].set_index("hour")
    observed = st["dropoffs"].where(st["station_open"] == 1)
    hours = pd.date_range("2026-09-14", periods=48, freq="h")
    live = plan_features_for_hours(observed, hours)
    np.testing.assert_allclose(live["profile_w7_14"].to_numpy(), st.loc[hours, "d_profile_w7_14"].to_numpy())
    np.testing.assert_allclose(live["lag_52w"].to_numpy(), st.loc[hours, "d_lag_52w"].to_numpy())


def test_cumulative_net_resets_each_morning():
    from forecast import cumulative_net
    hours = pd.date_range("2026-12-07", periods=48, freq="h")
    cum = cumulative_net(np.full(48, 3.0), np.full(48, 1.0), hours)
    assert cum[4] == 0 and cum[5] == 2 and cum[23] == 2 * 19   # day 1: +2 per hour from 5:00
    assert cum[24 + 4] == 0 and cum[24 + 5] == 2                 # resets the next morning
