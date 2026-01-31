import numpy as np
import pandas as pd
import json
from monitoring.psi import psi

baseline = np.load("model/baseline_feature_values.npz")
baseline_features = dict(baseline)

def drift_check(current_df):
    results = {}
    for col in baseline_features:
        if col not in current_df:
            continue
        expected = baseline_features[col]
        actual = current_df[col].dropna().values
        if len(actual) == 0:
            continue
        results[col] = psi(expected, actual)
    return results
