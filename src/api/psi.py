import numpy as np

def psi(expected, actual, buckets=10):
    """Population Stability Index"""
    expected = np.asarray(expected)
    actual = np.asarray(actual)

    # breakpoints based on expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    e_dist, _ = np.histogram(expected, bins=breakpoints)
    a_dist, _ = np.histogram(actual, bins=breakpoints)

    e_ratio = e_dist / len(expected)
    a_ratio = a_dist / len(actual)

    e_ratio = np.where(e_ratio == 0, 1e-6, e_ratio)
    a_ratio = np.where(a_ratio == 0, 1e-6, a_ratio)

    psi_vals = (e_ratio - a_ratio) * np.log(e_ratio / a_ratio)
    return psi_vals.sum()
