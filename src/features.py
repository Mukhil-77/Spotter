from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
WEIGHT_CAP = 47_500.0
MIN_DISTANCE = 70.0


def load_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    pooled = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    return pooled.groupby("date")["market_index"].median()


def clean(df: pd.DataFrame, daily_mi: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs().clip(upper=WEIGHT_CAP)
    out["mi_missing"] = out["market_index"].isna().astype(int)
    fill = out["date"].map(daily_mi)
    out["market_index"] = out["market_index"].fillna(fill)
    out["distance"] = out["distance"].clip(lower=MIN_DISTANCE)
    return out


def mi_context(daily_mi: pd.Series) -> pd.DataFrame:
    s = daily_mi.sort_index().asfreq("D").interpolate()
    ctx = pd.DataFrame({"mi_d": s})
    ctx["mi_ma7_trail"] = s.rolling(7, min_periods=1).mean()
    ctx["mi_ma7_ctr"] = s.rolling(7, center=True, min_periods=1).mean()
    ctx["mi_ma28_trail"] = s.rolling(28, min_periods=1).mean()
    ctx["mi_chg7"] = (s - s.shift(7)).bfill()
    ctx["mi_chg28"] = (s.rolling(7, center=True, min_periods=1).mean().diff(28)).bfill()
    return ctx


def add_features(df: pd.DataFrame, weight_fill: float, ctx: pd.DataFrame | None = None) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["log_dist"] = np.log(df["distance"])
    x["distance"] = df["distance"]
    x["equip"] = pd.Categorical(df["equipment"], categories=EQUIPMENT).codes
    x["weight"] = df["weight"]
    x["weight_f"] = df["weight"].fillna(weight_fill)
    x["weight_missing"] = df["weight_missing"]
    x["mi"] = df["market_index"]
    x["mi_missing"] = df["mi_missing"]
    x["qs"] = df["quote_signal"]
    for side in ("pickup", "delivery"):
        x[f"{side}_lat"] = df[f"{side}_lat"]
        x[f"{side}_lon"] = df[f"{side}_lon"]
    x["dlat"] = df["delivery_lat"] - df["pickup_lat"]
    x["dlon"] = df["delivery_lon"] - df["pickup_lon"]
    d = df["date"]
    q_start = d.dt.to_period("Q").dt.start_time
    q_end = d.dt.to_period("Q").dt.end_time.dt.normalize()
    x["day_in_q"] = (d - q_start).dt.days
    x["days_to_q_end"] = (q_end - d).dt.days
    x["q_frac"] = x["day_in_q"] / (x["day_in_q"] + x["days_to_q_end"])
    x["dow"] = d.dt.dayofweek
    x["doy"] = d.dt.dayofyear
    x["t"] = (d - pd.Timestamp("2025-01-01")).dt.days
    if ctx is not None:
        for col in ["mi_ma7_trail", "mi_ma7_ctr", "mi_ma28_trail", "mi_chg7", "mi_chg28"]:
            x[col] = d.map(ctx[col]).values
    return x
