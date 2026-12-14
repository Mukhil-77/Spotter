from __future__ import annotations
import numpy as np, pandas as pd
from .features import load_csv, daily_market_index, clean, add_features, mi_context

DATA = "data"

def load_all():
    tr = load_csv(f"{DATA}/train_test.csv"); va = load_csv(f"{DATA}/validation.csv")
    dm = daily_market_index(tr, va)
    dq = pd.concat([tr[["date", "quote_signal"]], va[["date", "quote_signal"]]]).groupby("date").quote_signal.median()
    return tr, va, dm, dq

def prepare(df, dm, weight_fill):
    c = clean(df, dm)
    return c, add_features(c, weight_fill)
