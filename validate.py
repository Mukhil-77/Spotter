import json, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from src.pipeline import *
from src.modeling import Hybrid, GBM_COLS, GBM_PARAMS
from src.cv import metrics, FOLDS

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
tr, va, dm, dq = load_all()
c, X = prepare(tr, dm, tr.weight.abs().median())
rate = c.posted_rate.values; dist = c.distance.values; y = np.log(rate / dist)

class PureGBM:
    def fit(self, x, y):
        self.m = lgb.LGBMRegressor(**GBM_PARAMS).fit(x[GBM_COLS], y); return self
    def predict(self, x): return self.m.predict(x[GBM_COLS])

class EquipMedian:
    def fit(self, x, y): self.s = pd.Series(y).groupby(x["equip"].values).median(); return self
    def predict(self, x): return x["equip"].map(self.s).values

MODELS = {"Baseline: median rate/mile by equipment": EquipMedian,
          "Robust linear only": lambda: Hybrid(use_gbm=False),
          "LightGBM only (no linear trend)": PureGBM,
          "Hybrid: robust linear + LightGBM (chosen)": Hybrid}

def score(name, p, ite):
    pred = np.exp(p) * dist[ite]; yt = rate[ite]
    r = np.log(yt / dist[ite]) - p; s = 1.4826 * np.median(np.abs(r - np.median(r))); ok = np.abs(r) < 4 * s
    a = metrics(yt, pred); k = metrics(yt[ok], pred[ok])
    return {**{f"all_{m}": v for m, v in a.items()}, **{f"clean_{m}": v for m, v in k.items()}, "n": len(ite), "n_clean": int(ok.sum())}

rows = []
oof = {n: np.full(len(c), np.nan) for n in MODELS}
for name, mk in MODELS.items():
    for te_end, ts, te in FOLDS:
        itr = np.where(c.date < te_end)[0]; ite = np.where((c.date >= ts) & (c.date < te))[0]
        p = mk().fit(X.iloc[itr], y[itr]).predict(X.iloc[ite]); oof[name][ite] = p
        rows.append({"model": name, "fold": f"{ts[:7]}..{pd.Timestamp(te)-pd.Timedelta(days=1):%Y-%m}", **score(name, p, ite)})
cv = pd.DataFrame(rows); cv.to_csv(OUT / "cv_by_fold.csv", index=False)
summ = cv.groupby("model", sort=False).mean(numeric_only=True).drop(columns=["n", "n_clean"])
summ.to_csv(OUT / "cv_summary.csv")

rng = np.random.RandomState(0); cities = sorted(set(c.pickup) | set(c.delivery))
cr = []
for rep in range(5):
    held = set(rng.choice(cities, 8, replace=False))
    has = c.pickup.isin(held) | c.delivery.isin(held)
    itr = np.where((c.date < "2025-09-01") & ~has)[0]; ite = np.where((c.date >= "2025-09-01") & has)[0]
    ite_seen = np.where((c.date >= "2025-09-01") & ~has)[0]
    m = Hybrid().fit(X.iloc[itr], y[itr])
    cr.append({"rep": rep, "n_unseen_rows": len(ite), **{f"unseen_{k}": v for k, v in score("", m.predict(X.iloc[ite]), ite).items() if k.startswith("clean_")},
               **{f"seen_{k}": v for k, v in score("", m.predict(X.iloc[ite_seen]), ite_seen).items() if k.startswith("clean_")}})
city = pd.DataFrame(cr); city.to_csv(OUT / "cv_unseen_city.csv", index=False)

best = oof["Hybrid: robust linear + LightGBM (chosen)"]; ok = ~np.isnan(best)
sens = []
for k in [0.98, 1.0, 1.01, 1.02, 1.03]:
    m = metrics(rate[ok], np.exp(best[ok]) * dist[ok] * k); sens.append({"scale": k, **m})
pd.DataFrame(sens).to_csv(OUT / "cv_scale_sensitivity.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(summ.round(3).to_string()); print(); print(city.round(3).to_string()); print(); print(pd.DataFrame(sens).round(3).to_string())
np.save(OUT / "oof_best.npy", best)
