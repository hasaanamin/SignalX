"""Early stalls must remain in sustained p99 and bounded-memory accounting."""
import math

import numpy as np
import pytest

from signal_processing.runtime._latency import LatencyHistogram


def test_early_stalls_cannot_age_out_of_whole_run_p99():
    histogram = LatencyHistogram()
    for value, count in ((80., 1000), (5., 20000)):
        for _ in range(count):
            histogram.observe(value)
    assert histogram.percentiles([99]) == [80.]
    assert histogram.count == 21000
    assert len(histogram._bins) == 10001
    assert histogram.snapshot()['scope'] == 'whole_run'


@pytest.mark.parametrize('overflow', [False, True])
def test_quantiles_bound_independent_numpy_reference(overflow):
    rng = np.random.default_rng(20261117)
    values = rng.uniform(0, 99.999, 15001)
    if overflow:
        values[::7] = rng.uniform(100.001, 2000., len(values[::7]))
    histogram = LatencyHistogram()
    for value in values:
        histogram.observe(value)
    quantiles = [100, 0, 99, 50, 95, .1, 99.9]
    expected = np.percentile(values, quantiles)
    actual = np.array(histogram.percentiles(quantiles))
    assert np.all(actual >= expected-1e-12)
    if not overflow:
        assert np.all(actual-expected <= .01+1e-12)
    assert histogram.overflow == np.count_nonzero(values > 100)


def test_deadline_boundaries_empty_and_invalid_observations():
    histogram = LatencyHistogram()
    assert histogram.percentiles([99]) == []
    histogram.observe(50.)
    assert histogram.percentiles([99]) == [50.]
    histogram.observe(50.001)
    assert histogram.percentiles([99])[0] > 50.
    before = histogram.snapshot()
    for value in (-1., math.inf, math.nan):
        with pytest.raises(ValueError):
            histogram.observe(value)
    assert histogram.snapshot() == before
    for quantiles in ([101], [-1], [math.nan]):
        with pytest.raises(ValueError):
            histogram.percentiles(quantiles)
