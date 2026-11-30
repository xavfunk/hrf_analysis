"""Epoch averaging (QC against the deconvolved responses)."""

from __future__ import annotations

import numpy as np


def epoch_average(y_runs: list[np.ndarray], designs: list[np.ndarray], settings: dict, condition: int = 0):
    """Average 1D time series around onsets, using the FIR window.

    Epochs that do not fit inside the run are dropped. Each epoch is baselined on its pre-onset samples
    (t < 0) when the window starts before the onset, otherwise on its own mean (as in the legacy script).
    Overlapping responses are not corrected for; that is what the FIR model is for.
    Returns times, mean, sem, n_epochs.
    """
    tr = settings["data"]["tr"]
    w0, w1 = settings["fir"]["window_s"]
    before, after = int(round(-w0 / tr)), int(round(w1 / tr))
    times = np.arange(-before, after) * tr
    epochs = []
    for y, dm in zip(y_runs, designs):
        for i in np.flatnonzero(dm[:, condition]):
            lo, hi = i - before, i + after
            if lo < 0 or hi > len(y):
                continue
            ep = y[lo:hi].astype(float)
            base = ep[times < 0].mean() if (times < 0).any() else ep.mean()
            epochs.append(ep - base)
    if not epochs:
        nan = np.full(len(times), np.nan)
        return times, nan, nan, 0
    E = np.stack(epochs)
    sem = E.std(0, ddof=1) / np.sqrt(len(E)) if len(E) > 1 else np.full(len(times), np.nan)
    return times, E.mean(0), sem, len(E)
