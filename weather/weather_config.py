import numpy as np

# v1 thresholds: wind and gust in kt, wave height in m.
# An np.inf entry switches that criterion off. Waves are off for now.
WIND = [19.4, 28, 34]
GUST = [np.inf, 35, 40]
HS = [np.inf, np.inf, np.inf]


def to_level(w, g, h):
    """Wind, gust and Hs arrays of the same shape -> level 0..3."""
    lv = np.zeros(np.shape(w), dtype=int)
    for k in (1, 2, 3):
        lv[(w >= WIND[k - 1]) | (g >= GUST[k - 1]) | (h >= HS[k - 1])] = k
    return lv
