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
