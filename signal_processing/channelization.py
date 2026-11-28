"""Tune and isolate one frequency slice of a contiguous complex IQ observation."""

from dataclasses import dataclass
from math import gcd
from operator import index

import numpy as np
from scipy.fft import fft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import fftconvolve, firwin, kaiserord, resample_poly

_DISCOVERY_FFT_SIZE = 512
MIN_BAND_PROBE_SAMPLES = 20 * _DISCOVERY_FFT_SIZE
_DISCOVERY_TAPER = np.hanning(_DISCOVERY_FFT_SIZE).astype(np.float32)


@dataclass(frozen=True)
class WeakBand:
    lower_hz: float
    upper_hz: float
    stopbands_hz: tuple[tuple[float, float], ...] = ()


def _discovery_power(iq, size=_DISCOVERY_FFT_SIZE):
    count = len(iq) // size
    blocks = iq[:count * size].reshape(count, size)
    taper = _DISCOVERY_TAPER if size == _DISCOVERY_FFT_SIZE else np.hanning(size).astype(np.float32)
    return np.fft.fftshift(np.abs(fft(blocks * taper, axis=1))**2, axes=1)


def measure_discovery_noise(quiet_iq):
    """Estimate per-bin receiver noise from the same quiet IQ as the detector."""
    if len(quiet_iq) < MIN_BAND_PROBE_SAMPLES:
        return None
    power = np.median(_discovery_power(quiet_iq), axis=0)
    if not np.isfinite(power).all() or np.median(power) <= 0:
        return None
    return power


def measure_narrow_noise(quiet_iq, sample_rate_hz):
    """Calibrate a second FFT grid for signals that occupy only one coarse bin."""
    if sample_rate_hz < 500_000:
        return None
    size = min(32768, 1 << int(np.ceil(np.log2(sample_rate_hz / 250))))
    if len(quiet_iq) < 16 * size:
        return None
    power = np.mean(_discovery_power(quiet_iq, size), axis=0)
    return power if np.isfinite(power).all() and np.median(power) > 0 else None


def discover_narrow_bands(iq, sample_rate_hz, noise):
    if noise is None:
        return []
    size = len(noise)
    frames = max(6, round(.12 * sample_rate_hz / size))
    count = len(iq) // (frames * size)
    if count < 2:
        return []
    power = _discovery_power(iq[-count*frames*size:], size).reshape(count, frames, size).mean(axis=1)
    # Remove receiver gain changes shared across the FFT. Require the same
    # spectral rise in adjacent time averages before opening a narrow lane.
    ratio = power / np.maximum(noise, .05 * np.median(noise))
    ratio /= np.maximum(np.median(ratio, axis=1, keepdims=True), np.finfo(ratio.dtype).tiny)
    ratio = uniform_filter1d(ratio, 3, axis=1)
    repeat = np.max(np.minimum(ratio[1:], ratio[:-1]), axis=0)
    start_stop = np.flatnonzero(np.diff(np.r_[False, repeat > 1.9, False])).reshape(-1, 2)
    regions = []
    for start, stop in start_stop:
        if stop - start < 2:
            continue
        if regions and start - regions[-1][1] <= 8:
            regions[-1] = (regions[-1][0], stop)
        else:
            regions.append((start, stop))
    bin_width = sample_rate_hz / size
    guard = int(np.ceil(.04 * size))
    narrow = [(start, stop) for start, stop in regions
              if guard <= start < stop <= size - guard and (stop - start) * bin_width <= 20_000]
    narrow.sort(key=lambda region: repeat[slice(*region)].max(), reverse=True)
    return [(float((start - 6 - size//2) * bin_width), float((stop + 6 - size//2) * bin_width))
            for start, stop in narrow[:6]]


def discover_weak_bands(iq, sample_rate_hz, noise):
    """Find sustained excess power relative to a measured per-bin noise floor."""
    if noise is None or len(iq) < MIN_BAND_PROBE_SAMPLES:
        return []
    # Average over time and adjacent bins before testing the noise-normalized
    # rise. Requiring both time averages rejects isolated FFT peaks.
    frames = max(12, round(.064 * sample_rate_hz / _DISCOVERY_FFT_SIZE))
    power = _discovery_power(iq)
    groups = len(power) // frames
    if groups < 2:
        return []
    band_floor = .05 * np.median(noise)
    level = power[-groups * frames:].reshape(groups, frames, -1).mean(axis=1)
    ratio = level / np.maximum(noise, band_floor)
    ratio /= np.maximum(np.median(ratio, axis=1, keepdims=True), np.finfo(ratio.dtype).tiny)
    ratio = uniform_filter1d(ratio, 7, axis=1)
    supported = np.maximum.reduce(np.minimum(ratio[1:], ratio[:-1]))
    # A strong narrow line already present during calibration can swamp the
    # burst detector if a candidate's passband is extended across it.
    interference = noise > 16 * np.maximum(median_filter(noise, size=25), band_floor)
    occupied = (supported >= 1.40) & ~interference
    barriers = np.flatnonzero(interference)
    guarded = _intervals(occupied, sample_rate_hz, min_bins=5, barriers=barriers)
    if not guarded or not len(barriers):
        return [WeakBand(lo, hi) for lo, hi in guarded]

    unguarded = _intervals(occupied, sample_rate_hz, min_bins=5)
    edges = np.flatnonzero(np.diff(np.r_[False, interference, False])).reshape(-1, 2)
    bin_hz = sample_rate_hz / len(noise)
    frequencies = (np.arange(len(noise)) + .5 - len(noise) / 2) * bin_hz
    lines_hz = (edges - len(noise) / 2 - .5) * bin_hz
    bands = []
    for lo, hi in guarded:
        nominal_lo, nominal_hi = next(((a, b) for a, b in unguarded if a <= lo and hi <= b), (lo, hi))
        clipped = (nominal_hi - nominal_lo) - (hi - lo)
        if clipped < .16 * (nominal_hi - nominal_lo):
            bands.append(WeakBand(lo, hi))
            continue
        # If rejecting a neighbor would remove a substantial shoulder, keep
        # that shoulder and notch the narrow line. Allow room on the other
        # side for timing information from both ends of the spectrum.
        limit = sample_rate_hz / 2 - bin_hz
        lower = max(-limit, nominal_lo - (nominal_hi - hi))
        upper = min(limit, nominal_hi + (lo - nominal_lo))
        core = occupied & (frequencies >= nominal_lo) & (frequencies <= nominal_hi)
        if np.any(supported[core] >= 2.):
            # Strong local contrast makes the occupied edges usable. Keep
            # their guard bins and avoid admitting quiet spectrum on either side.
            lower = max(lower, frequencies[core].min() - 4 * bin_hz)
            upper = min(upper, frequencies[core].max() + 4 * bin_hz)
        stopbands = tuple((float(a), float(b)) for a, b in lines_hz
                          if a < upper + bin_hz and b > lower - bin_hz and b - a <= .25 * (upper - lower))
        bands.append(WeakBand(lower, upper, stopbands) if stopbands else WeakBand(lo, hi))
    return bands


def discover_bands(iq, sample_rate_hz):
    """Return occupied baseband intervals observed in a short IQ probe."""
    iq = np.asarray(iq)
    size = _DISCOVERY_FFT_SIZE
    if (not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0 or iq.ndim != 1
            or not np.iscomplexobj(iq) or iq.size < MIN_BAND_PROBE_SAMPLES or not np.isfinite(iq).all()):
        raise ValueError("Band discovery needs at least 20 finite complex IQ windows")
    power = _discovery_power(iq)
    quiet, active, sparse = np.quantile(power, (.20, .90, .95), axis=0)
    floor = max(float(np.median(quiet)) * .01, np.finfo(float).tiny)
    baseline = np.maximum(quiet, floor)
    bands = _occupied_intervals(active / baseline, sample_rate_hz)
    # The upper quantile can reveal a sparse transmitter or its weaker
    # sidebands. Expand an isolated narrow core without joining two bands.
    for lower, upper in _occupied_intervals(sparse / baseline, sample_rate_hz):
        overlapping = [i for i, (band_lower, band_upper) in enumerate(bands)
                       if lower < band_upper and upper > band_lower]
        if not overlapping:
            bands.append((lower, upper))
        elif len(overlapping) == 1:
            i = overlapping[0]
            core_lower, core_upper = bands[i]
            if (lower <= core_lower <= (lower + upper) / 2 <= core_upper <= upper
                    and 2 * (core_upper - core_lower) < upper - lower):
                bands[i] = (lower, upper)
    return sorted(bands)


def _occupied_intervals(spectral_contrast, sample_rate_hz):
    ratio = uniform_filter1d(spectral_contrast, 5)
    occupied = ratio >= max(8., 3 * np.median(ratio))
    return _intervals(occupied, sample_rate_hz, min_bins=3)


def _intervals(occupied, sample_rate_hz, *, min_bins, barriers=()):
    size = len(occupied)
    edges = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
    bin_hz = sample_rate_hz / size
    bands = []
    for start, stop in edges.reshape(-1, 2):
        if stop - start < min_bins:
            continue
        margin = max(2., .35 * (stop - start))
        lower_bin, upper_bin = start - margin, stop + margin
        before, after = np.searchsorted(barriers, [start, stop])
        if before > 0:
            lower_bin = max(lower_bin, barriers[before - 1] + 3)
        if after < len(barriers):
            upper_bin = min(upper_bin, barriers[after] - 3)
        lower = (lower_bin - size / 2) * bin_hz
        upper = (upper_bin - size / 2) * bin_hz
        if 0 < lower_bin < upper_bin < size and upper_bin - lower_bin >= min_bins:
            bands.append((float(lower), float(upper)))
    merged = []
    for lower, upper in bands:
        if merged and lower <= merged[-1][1]:
            merged[-1] = (merged[-1][0], upper)
        else:
            merged.append((lower, upper))
    return merged


def isolate_band(iq, sample_rate_hz, lower_hz, upper_hz, output_rate_hz, *, transition_hz=None):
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
    transition = float(np.clip(.1 * width, 10_000, 40_000) if transition_hz is None else transition_hz)
    if (not np.isfinite(center) or not np.isfinite(width) or width <= 0
            or not np.isfinite(transition) or transition <= 0
            or max(abs(lower_hz), abs(upper_hz)) + transition > sample_rate_hz / 2
            or width / 2 + transition > output_rate_hz / 2):
        raise ValueError("Leave room for the filter between the selection and the sample-band edge.")

    common = gcd(sample_rate_hz, output_rate_hz)
    up, down = output_rate_hz // common, sample_rate_hz // common
    if transition_hz is not None and down >= 16:
        factor = next((candidate for candidate in range(min(128, down // up), 1, -1)
                       if down % candidate == 0), 1)
        if factor > 1:
            intermediate_rate = sample_rate_hz // factor
            translated = _translate(iq, center, sample_rate_hz)
            reduced = resample_poly(translated, 1, factor)
            filtered, leading = isolate_band(reduced, intermediate_rate, -width / 2, width / 2,
                                             output_rate_hz, transition_hz=transition)
            guard = (10 * output_rate_hz + intermediate_rate - 1) // intermediate_rate
            if len(filtered) <= 2 * guard:
                raise ValueError("The selected time is too close to the end of the capture.")
            return filtered[guard:-guard], leading + guard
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

    iq = _translate(iq, center, sample_rate_hz)
    if up == down:
        filtered = fftconvolve(iq, fir, mode="same")
    else:
        filtered = resample_poly(iq, up, down, window=fir)
    return filtered[guard:-guard], guard


def _translate(iq, center, sample_rate):
    if center == 0:
        return iq
    angle = np.arange(len(iq), dtype=np.float64) * (-2 * np.pi * center / sample_rate)
    return iq * np.exp(1j * angle).astype(np.complex64)
