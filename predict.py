import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from src.pipeline import *
from src.features import mi_context
from src.modeling import Hybrid

tr, va, dm, dq = load_all()
wfill = float(tr.weight.abs().median())
ctr, Xtr = prepare(tr, dm, wfill)
y = np.log(ctr.posted_rate.values / ctr.distance.values)

seeds = [7, 11, 23, 41, 59]
models = [Hybrid(gbm_params=dict(random_state=s)).fit(Xtr, y) for s in seeds]
print("robust-linear inliers:", int(models[0].lin_.inlier_.sum()), "of", len(y),
      "| sigma(log) =", round(models[0].lin_.sigma_, 4))
def predict_log(x): return np.mean([m.predict(x) for m in models], axis=0)

cva, Xva = prepare(va, dm, wfill)
pred = np.exp(predict_log(Xva)) * cva.distance.values
tmpl = pd.read_csv("data/validation_predictions_template.csv")
out = pd.DataFrame({"load_id": va.load_id.values, "predicted_rate": np.round(pred, 2)})
assert set(out.load_id) == set(tmpl.load_id) and len(out) == 12000
out = tmpl[["load_id"]].merge(out, on="load_id", how="left")
assert out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
out.to_csv("validation_predictions.csv", index=False)
print(out.predicted_rate.describe().round(2).to_string())

dec = pd.read_csv("data/december_chart_inputs.csv", parse_dates=["date"])
coords = pd.concat([tr[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["c", "lat", "lon"], axis=1),
                    tr[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["c", "lat", "lon"], axis=1)]
                   ).drop_duplicates("c").set_index("c")
frame = pd.DataFrame({
    "pickup": dec.pickup, "delivery": dec.delivery,
    "pickup_lat": coords.loc[dec.pickup, "lat"].values, "pickup_lon": coords.loc[dec.pickup, "lon"].values,
    "delivery_lat": coords.loc[dec.delivery, "lat"].values, "delivery_lon": coords.loc[dec.delivery, "lon"].values,
    "distance": dec.distance.astype(float), "equipment": dec.equipment, "weight": dec.weight.astype(float),
    "date": dec.date, "market_index": dec.date.map(dm), "quote_signal": dec.date.map(dq)})
cdec, Xdec = prepare(frame, dm, wfill)
dec_pred = np.exp(predict_log(Xdec)) * cdec.distance.values
dec_out = pd.read_csv("data/december_chart_inputs.csv")
dec_out["predicted_rate"] = np.round(dec_pred, 2)
dec_out.to_csv("data/december_chart_inputs.csv", index=False)
dec_out.to_csv("december_predictions.csv", index=False)
print(dec_out.assign(mi=frame.market_index.values.round(3)).to_string())
