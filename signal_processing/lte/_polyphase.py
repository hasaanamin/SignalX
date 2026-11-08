"""Packed 24/25 FIR for admitted 2 MS/s LTE IQ."""

import numba
import numpy as np

from ._native import _resample_24_25


@numba.njit(cache=True, nogil=True)
def _pack_windows(samples, first_cycle, packed):
    for cycle in range(len(packed) // 2):
        offset = (first_cycle + cycle) * 25 - 50
        for tap in range(packed.shape[1]):
            index = offset + tap
            sample = samples[index] if 0 <= index < len(samples) else 0j
            packed[2 * cycle, tap] = sample.real
            packed[2 * cycle + 1, tap] = sample.imag


class PackedResampler:
    """Apply the same FIR phase taps with one real matrix multiply per tile."""

    def __init__(self, phases, *, single_precision=False):
        self.phases = phases
        self.single_precision = single_precision
        dtype = np.float32 if single_precision else np.float64
        self.weights = np.zeros((74, 24), dtype)
        for phase in range(24):
            self.weights[phase:phase + phases.shape[1], phase] = phases[phase]
        # Cover the receiver's largest regular 16,384-sample input slice and
        # its retained FIR history, without allocating scratch during acquire.
        self.input = np.empty((1400, 74), dtype)
        self.output = np.empty((1400, 24), dtype)
        warm = np.zeros(256, np.complex128)
        self(warm, 0, 245)
        self(warm, 0, 1)

    def __call__(self, samples, start, stop):
        if stop - start < 192:
            return _resample_24_25(samples, self.phases, start, stop)
        if self.single_precision:
            peak = np.max(np.abs(samples.view(np.float64)))
            if peak > 1.e24 or 0 < peak < 1.e-24:
                return _resample_24_25(samples, self.phases, start, stop)
        result = np.empty(stop - start, np.complex128)
        first_cycle = start // 24
        last_cycle = (stop + 23) // 24
        capacity = len(self.input) // 2
        for origin in range(first_cycle, last_cycle, capacity):
            cycles = min(capacity, last_cycle - origin)
            packed = self.input[:2 * cycles]
            filtered = self.output[:2 * cycles]
            _pack_windows(samples, origin, packed)
            np.matmul(packed, self.weights, out=filtered)
            tile_start = origin * 24
            first = max(0, start - tile_start)
            last = min(24 * cycles, stop - tile_start)
            target = result[tile_start + first - start:tile_start + last - start]
            target.real = filtered[::2].reshape(-1)[first:last]
            target.imag = filtered[1::2].reshape(-1)[first:last]
        return result
