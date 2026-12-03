"""Tune and isolate one frequency slice of a contiguous complex IQ observation."""

from math import gcd
from operator import index

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord, resample_poly


def isolate_band(iq, sample_rate_hz, lower_hz, upper_hz, output_rate_hz):
    """Translate the selected offsets to DC and filter before rate conversion.

    Returns the complex IQ and the number of discarded leading output samples.
    The same guard is discarded at EOF so neither edge depends on zero padding.
    """
    sample_rate_hz, output_rate_hz = index(sample_rate_hz), index(output_rate_hz)
    iq = np.asarray(iq)
    if min(sample_rate_hz, output_rate_hz) <= 0 or iq.ndim != 1 or not np.iscomplexobj(iq):
        raise ValueError("Channelization requires positive integer rates and one-dimensional complex IQ.")
    width = upper_hz - lower_hz
    center = (lower_hz + upper_hz) / 2
    transition = float(np.clip(.1 * width, 10_000, 40_000))
    if (not np.isfinite(center) or not np.isfinite(width) or width <= 0
            or max(abs(lower_hz), abs(upper_hz)) + transition > sample_rate_hz / 2
            or width / 2 + transition > output_rate_hz / 2):
        raise ValueError("Leave room for the filter between the selection and the sample-band edge.")

    common = gcd(sample_rate_hz, output_rate_hz)
    up, down = output_rate_hz // common, sample_rate_hz // common
    if max(up, down) > 512:
        raise ValueError("Choose sample rates with a smaller rational conversion ratio.")
    filter_rate = sample_rate_hz * up
    taps, beta = kaiserord(75, transition / (filter_rate / 2))
    taps |= 1
    fir = firwin(taps, (width + transition) / 2, fs=filter_rate,
                 window=("kaiser", beta)).astype(np.float32)
    guard = (taps // 2 + down - 1) // down
    if len(iq) * up // down <= 2 * guard:
        raise ValueError("The selected time is too close to the end of the capture.")

    if center:
        angle = np.arange(len(iq), dtype=np.float64) * (-2 * np.pi * center / sample_rate_hz)
        shift = np.exp(1j * angle).astype(np.complex64)
        iq = iq * shift
    if up == down:
        filtered = fftconvolve(iq, fir, mode="same")
    else:
        filtered = resample_poly(iq, up, down, window=fir)
    return filtered[guard:-guard], guard
