from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

LIN_COLS = ["log_dist", "log_dist2", "flat", "reefer", "mi", "log_w", "qs_c", "day_in_q", "t"]

GBM_COLS = ["log_dist", "equip", "weight", "weight_missing", "mi", "mi_missing", "qs",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon",
            "day_in_q", "days_to_q_end", "q_frac", "dow", "t"]


def lin_design(x: pd.DataFrame) -> np.ndarray:
    z = pd.DataFrame(index=x.index)
    z["log_dist"] = x["log_dist"]
    z["log_dist2"] = x["log_dist"] ** 2
    z["flat"] = (x["equip"] == 1).astype(float)
    z["reefer"] = (x["equip"] == 2).astype(float)
    z["mi"] = x["mi"]
    z["log_w"] = np.log(x["weight_f"].clip(lower=8000))
    z["qs_c"] = x["qs"].clip(1.3, 3.0)
    z["day_in_q"] = x["day_in_q"]
    z["t"] = x["t"]
    z["const"] = 1.0
    return z.values.astype(float)


class RobustLinear:

    def __init__(self, k=4.0, iters=5):
        self.k, self.iters = k, iters

    def fit(self, x, y):
        A = lin_design(x); m = np.ones(len(y), bool)
        for _ in range(self.iters):
            self.coef_ = np.linalg.lstsq(A[m], y[m], rcond=None)[0]
            r = y - A @ self.coef_
            self.sigma_ = 1.4826 * np.median(np.abs(r[m] - np.median(r[m])))
            m = np.abs(r) < self.k * self.sigma_
        self.inlier_ = m
        return self

    def predict(self, x):
        return lin_design(x) @ self.coef_


GBM_PARAMS = dict(objective="huber", alpha=0.15, learning_rate=0.03, n_estimators=500,
                  num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=2.0, verbose=-1, n_jobs=4, random_state=7)


class Hybrid:

    def __init__(self, gbm_params=None, use_gbm=True, gbm_cols=None):
        self.gbm_params = {**GBM_PARAMS, **(gbm_params or {})}
        self.use_gbm = use_gbm
        self.gbm_cols = gbm_cols or GBM_COLS

    def fit(self, x, y):
        self.lin_ = RobustLinear().fit(x, y)
        keep = self.lin_.inlier_
        if self.use_gbm:
            resid = y - self.lin_.predict(x)
            self.gbm_ = lgb.LGBMRegressor(**self.gbm_params)
            self.gbm_.fit(x.loc[keep, self.gbm_cols], resid[keep])
        return self

    def predict(self, x):
        p = self.lin_.predict(x)
        if self.use_gbm:
            p = p + self.gbm_.predict(x[self.gbm_cols])
        return p
