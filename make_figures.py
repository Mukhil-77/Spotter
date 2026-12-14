import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.pipeline import *
from src.modeling import Hybrid, RobustLinear, lin_design, GBM_COLS
from src.cv import FOLDS

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
TEAL, GREY, RED, ORANGE = "#064A56", "#8FA3A8", "#C0392B", "#E08E0B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E3EAEC"})
tr, va, dm, dq = load_all(); c, X = prepare(tr, dm, tr.weight.abs().median())
rate, dist = c.posted_rate.values, c.distance.values; y = np.log(rate / dist)

fig, ax = plt.subplots(figsize=(9, 2.6))
d0 = pd.Timestamp("2025-01-01")
def bar(row, s, e, col, lab):
    s, e = pd.Timestamp(s), pd.Timestamp(e); ax.barh(row, (e - s).days, left=(s - d0).days, color=col, height=0.6, edgecolor="white")
    ax.text((s - d0).days + (e - s).days / 2, row, lab, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
for i, (te_end, ts, te) in enumerate(FOLDS):
    row = 3 - i; bar(row, "2025-01-01", te_end, TEAL, "train"); bar(row, ts, te, ORANGE, f"test {ts[5:7]}-{(pd.Timestamp(te)-pd.Timedelta(days=1)).month:02d}")
bar(0, "2025-01-01", "2025-11-01", TEAL, "final fit: all labelled data (Jan-Oct)"); bar(0, "2025-11-01", "2026-01-01", RED, "validation.csv")
ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(["Fold 1", "Fold 2", "Fold 3", "Final"]); ax.grid(False)
ax.set_xticks([(pd.Timestamp(f"2025-{m:02d}-01") - d0).days for m in range(1, 13)]); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set_xlim(0, 365); ax.set_title("Forward-chaining validation mirrors the real task (forecast the next two months)", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig_split.png", dpi=200); plt.close(fig)

A = lin_design(X); keep = [i for i in range(A.shape[1]) if i not in (7, 8)]
m = np.ones(len(y), bool)
for _ in range(5):
    b = np.linalg.lstsq(A[m][:, keep], y[m], rcond=None)[0]; r = y - A[:, keep] @ b
    s = 1.4826 * np.median(np.abs(r[m] - np.median(r[m]))); m = np.abs(r) < 4 * s
daily = pd.Series(r[m]).groupby(c.date.values[m]).mean()
fig, ax = plt.subplots(figsize=(9, 3.2)); ax.plot(daily.index, daily.values * 100, color=TEAL, lw=1.6)
for q in ["2025-04-01", "2025-07-01", "2025-10-01"]: ax.axvline(pd.Timestamp(q), color=RED, ls="--", lw=1)
ax.set_ylabel("Residual rate/mile (%)"); ax.set_title("Unexplained rate premium ramps up through each quarter and resets on day 1", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig_quarter_ramp.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.0)); lr = np.log(np.exp(y) / np.exp(A @ np.linalg.lstsq(A[m], y[m], rcond=None)[0]))
ax.hist(lr, bins=np.linspace(-2, 2, 161), color=TEAL); ax.set_yscale("log")
ax.axvspan(-2, -0.13, color=RED, alpha=.12); ax.axvspan(0.13, 2, color=RED, alpha=.12)
ax.set_xlabel("log(posted_rate / robust-fit rate)"); ax.set_ylabel("loads (log scale)")
ax.set_title("~1.4% of labels are x3.5 spikes or x0.29 collapses unrelated to any feature", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig_label_noise.png", dpi=200); plt.close(fig)

oof = np.load(OUT / "oof_best.npy"); ok = ~np.isnan(oof); res = y - oof; s = 1.4826 * np.nanmedian(np.abs(res[ok] - np.nanmedian(res[ok]))); good = ok & (np.abs(res) < 4 * s)
df = pd.DataFrame({"date": c.date[good], "act": np.exp(y[good]), "pred": np.exp(oof[good])}).groupby("date").mean()
fig, ax = plt.subplots(figsize=(9, 3.2)); ax.plot(df.index, df.act, color=GREY, lw=2, label="actual"); ax.plot(df.index, df.pred, color=TEAL, lw=1.4, label="out-of-sample prediction")
ax.set_ylabel("mean rate per mile ($)"); ax.legend(frameon=False, ncol=2); ax.set_title("Out-of-sample forecasts across the three forward folds (May-Oct)", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig_oof.png", dpi=200); plt.close(fig)

mod = Hybrid().fit(X, y); imp = pd.Series(mod.gbm_.booster_.feature_importance("gain"), index=GBM_COLS).sort_values()
imp = imp / imp.sum() * 100; imp.to_csv(OUT / "gbm_importance.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.6)); imp.tail(10).plot.barh(ax=ax, color=TEAL); ax.set_xlabel("share of GBM gain (%) on residual after linear stage"); ax.grid(axis="y", visible=False)
ax.set_title("What the tree stage adds", loc="left", fontweight="bold"); fig.tight_layout(); fig.savefig(OUT / "fig_importance.png", dpi=200); plt.close(fig)
print(imp.sort_values(ascending=False).round(1).head(10).to_string())
print("coef:", dict(zip(["log_dist","log_dist2","flat","reefer","mi","log_w","qs_c","day_in_q","t","const"], mod.lin_.coef_.round(4))))
