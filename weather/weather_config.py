import numpy as np

# v1 thresholds: wind and gust in kt, wave height in m.
# An np.inf entry switches that criterion off. Wave limits (Hs, m): 1.5 / 2.0 / 3.0 (see project note, 7 Dec 2026).
WIND = [19.4, 28, 34]
GUST = [np.inf, 35, 40]
HS = [1.5, 2.0, 3.0]


def to_level(w, g, h):
    """Wind, gust and Hs arrays of the same shape -> level 0..3."""
    lv = np.zeros(np.shape(w), dtype=int)
    for k in (1, 2, 3):
        lv[(w >= WIND[k - 1]) | (g >= GUST[k - 1]) | (h >= HS[k - 1])] = k
    return lv
