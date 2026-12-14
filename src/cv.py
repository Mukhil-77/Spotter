from __future__ import annotations
import numpy as np, pandas as pd

def metrics(y, p, mask_clean=None):
    e = p - y
    out = dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)), MAPE=100*np.mean(np.abs(e)/y),
               MedAPE=100*np.median(np.abs(e)/y), R2=1-np.sum(e**2)/np.sum((y-y.mean())**2))
    return out

FOLDS = [("2025-05-01", "2025-05-01", "2025-07-01"),
         ("2025-07-01", "2025-07-01", "2025-09-01"),
         ("2025-09-01", "2025-09-01", "2025-11-01")]
