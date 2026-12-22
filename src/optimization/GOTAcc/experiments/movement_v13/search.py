"""Offline fixed-endpoint distance search and a small-batch optimality benchmark."""
from __future__ import annotations

import numpy as np


def optimal_length(costs):
    """Held-Karp path length from vertex 0 to the last, for at most 16 candidates."""
    m = len(costs) - 2
    if not 0 <= m <= 15:
        raise ValueError("Exact benchmark requires 1 to 16 candidates")
    if not m:
        return float(costs[0, 1])
    # dp[S,j] visits exactly the interior rows in S and ends at interior row j.
    bits = 1 << np.arange(m)
    dp = np.full((1 << m, m), np.inf)
    dp[bits, np.arange(m)] = costs[0, 1:-1]
    sizes = np.zeros(1 << m, dtype=np.int8)
    for bit in bits:
        sizes[bit:2 * bit] = sizes[:bit] + 1
    for size in range(2, m + 1):
        masks = np.flatnonzero(sizes == size)
        for j, bit in enumerate(bits):
            subsets = masks[(masks & bit) != 0]
            dp[subsets, j] = (dp[subsets ^ bit] + costs[1:-1, j + 1]).min(axis=1)
    return float(np.min(dp[-1] + costs[1:-1, -1]))
