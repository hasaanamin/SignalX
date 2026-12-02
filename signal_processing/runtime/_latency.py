"""Bounded whole-run latency quantiles, rounded conservatively upward.

Each bucket represents its upper edge. Values above the histogram range use
the actual whole-run maximum, so overflow can never understate a percentile.
Callers sharing observations between threads must provide their own lock.
"""
import math
from array import array


class LatencyHistogram:
    resolution_ms = .01
    limit_ms = 100.

    def __init__(self):
        self._bins = array('Q', [0])*10001
        self.count = self.overflow = 0
        self.maximum = 0.

    def observe(self, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds < 0:
            raise ValueError('Latency must be finite and nonnegative')
        self.count += 1
        self.maximum = max(self.maximum, milliseconds)
        if milliseconds > self.limit_ms:
            self.overflow += 1
        else:
            self._bins[min(10000, math.ceil(milliseconds/self.resolution_ms))] += 1

    def percentiles(self, quantiles):
        quantiles = tuple(quantiles)
        if any(not math.isfinite(q) or not 0 <= q <= 100 for q in quantiles):
            raise ValueError('Percentiles must lie in [0, 100]')
        if not self.count:
            return []
        positions = [(self.count-1)*q/100 for q in quantiles]
        ranks = sorted({rank for p in positions for rank in (math.floor(p), math.ceil(p))})
        values = {}
        cumulative = target = 0
        for index, count in enumerate(self._bins):
            cumulative += count
            while target < len(ranks) and ranks[target] < cumulative:
                values[ranks[target]] = index*self.resolution_ms
                target += 1
            if target == len(ranks):
                break
        for rank in ranks[target:]:
            values[rank] = self.maximum
        return [values[math.floor(p)]*(1-(p-math.floor(p)))
                + values[math.ceil(p)]*(p-math.floor(p)) for p in positions]

    def snapshot(self):
        return dict(scope='whole_run', observations=self.count,
                    resolution_ms=self.resolution_ms, limit_ms=self.limit_ms,
                    overflow_observations=self.overflow,
                    rounding='upper bucket edge; overflow uses whole-run maximum')
