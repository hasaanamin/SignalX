"""Phase-preserving channel filtering for weak measured IQ."""

from functools import lru_cache

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len, rfft
from scipy.ndimage import uniform_filter1d

from .ota_features import COHERENT_SAMPLES, coherent_features
from .waveform_features import _peak_refinement

WEAK_OBSERVATION_SAMPLES = 4 * COHERENT_SAMPLES
WEAK_OBSERVATION_RATE = 2_000_000
_MATCHED_WIDTHS = (.56, .70, .90)


@lru_cache(maxsize=8)
def _spectrum_axes(size):
    frequency = fftfreq(size)
    taper = np.hanning(size).astype(np.float32)
    return frequency, taper, np.exp(2j * np.pi * frequency).astype(np.complex64)


def occupied_channel(iq):
    """Estimate the center and padded passband in cycles per input sample."""
    size = min(512, iq.shape[1])
    frequency, taper, phasor = _spectrum_axes(size)
    pieces = iq[:, :iq.shape[1] // size * size].reshape(len(iq), -1, size)
    power = np.square(np.abs(fft(pieces * taper, axis=-1))).mean(axis=1)
    smooth = uniform_filter1d(power, 7, axis=1, mode="wrap")
    floor = np.quantile(smooth, .25, axis=1, keepdims=True)
    excess = np.maximum(smooth - 1.35 * floor, 0)
    mass = np.maximum(excess.sum(axis=1), 1e-12)
    moment = excess @ phasor / mass
    center = np.angle(moment) / (2 * np.pi)
    distance = np.abs((frequency - center[:, None] + .5) % 1 - .5)
    indices = distance.argsort(axis=1)
    ordered = np.take_along_axis(excess, indices, axis=1).cumsum(axis=1)
    last = (ordered < .92 * mass[:, None]).sum(axis=1).clip(0, size - 1)
    radius = distance[np.arange(len(iq)), indices[np.arange(len(iq)), last]]
    edge = np.clip(1.10 * radius + .015, .045, .5)
    usable = (np.abs(moment) >= .24) & (edge <= .38)
    return center, edge, usable


def filtered_channel(iq):
    """Filter a batch without resampling, gain changes, or edge wraparound."""
    iq = np.asarray(iq, dtype=np.complex64)
    if iq.ndim != 2 or iq.shape[1] < 128:
        raise ValueError("Expected rows of at least 128 complex IQ samples")
    center, edge, usable = occupied_channel(iq)
    result = iq.copy()
    if not np.any(usable):
        return result, usable
    pad = min(64, iq.shape[1] - 1)
    values = np.pad(iq[usable], ((0, 0), (pad, pad)), mode="reflect")
    size = next_fast_len(values.shape[1])
    frequency = fftfreq(size)
    distance = np.abs((frequency - center[usable, None] + .5) % 1 - .5)
    fade = np.clip((distance - edge[usable, None]) / .045, 0, 1)
    response = (.18 + .82 * np.cos(.5 * np.pi * fade)**2).astype(np.float32)
    result[usable] = ifft(fft(values, n=size, axis=1) * response, axis=1)[:, pad:pad + iq.shape[1]]
    return result, usable


def _clock_matched_statistics(iq, center, *, radial_probe=False):
    """Measure constellation shape near an estimated symbol clock at several phases."""
    size = len(iq)
    frequency, taper, _ = _spectrum_axes(size)
    time = np.arange(size)
    shifted = iq * np.exp(-2j * np.pi * center * time).astype(np.complex64)
    power = np.abs(shifted)**2
    changes = np.abs(np.diff(shifted, append=shifted[-1]))**2
    envelopes = np.stack((power, changes))
    envelopes = (envelopes - envelopes.mean(axis=1, keepdims=True)) * taper
    lines = np.abs(rfft(envelopes, n=2 * size, axis=1))
    local_power = uniform_filter1d(lines**2, 129, axis=1)
    allowed = slice(size // 20, size + 1)
    prominence = lines[:, allowed] / np.maximum(np.sqrt(local_power[:, allowed]), 1e-12)
    envelope, tick = np.unravel_index(prominence.argmax(), prominence.shape)
    bin_index = tick + allowed.start
    correction = _peak_refinement(lines[envelope], bin_index) if bin_index < size else 0.
    baud = (bin_index + correction) / (2 * size)
    length = int(size * baud)
    phase = -np.angle(envelopes[envelope] @ np.exp(-2j * np.pi * baud * time).astype(np.complex64)) / (2 * np.pi)
    locations = (np.arange(12, length - 12)[None, :] + phase + np.arange(4)[:, None] / 4) / baud
    result = [prominence[envelope, tick]]
    spectrum = fft(shifted)
    for width in _MATCHED_WIDTHS:
        response = np.cos(.5 * np.pi * np.clip((np.abs(frequency) / baud - .33) / (width - .33), 0, 1))
        base = ifft(spectrum * response.astype(np.float32))
        symbols = np.interp(locations.ravel(), time, base).reshape(locations.shape).astype(np.complex64)
        symbols /= np.sqrt(np.maximum((np.abs(symbols)**2).mean(1, keepdims=True), 1e-12))
        radial = np.abs(symbols)**2
        fourth = (radial**2).mean(1)
        if radial_probe:
            result.append(fourth.min())
            continue
        sixth = (radial**3).mean(1)
        result.extend((fourth.min(), fourth.max(), sixth.min(), sixth.max()))
        normalized = symbols / np.maximum(np.abs(symbols), .35)
        window = np.hanning(normalized.shape[1]).astype(np.float32)
        for order in (2, 4, 8):
            phase_power = normalized**order
            lines = np.abs(fft(phase_power * window, axis=1))
            divisor = np.linalg.norm(window) * np.linalg.norm(phase_power, axis=1)
            result.append((lines.max(1) / np.maximum(divisor, 1e-12)).max())
    return float(min(result[1:])) if radial_probe else result


def weak_burst_features(iq, *, filtered, radial_floor=None):
    """Pool contiguous IQ evidence, optionally checking for weak signals before filtering."""
    iq = np.asarray(iq, dtype=np.complex64)
    if iq.shape != (WEAK_OBSERVATION_SAMPLES,):
        raise ValueError(f"Expected {WEAK_OBSERVATION_SAMPLES} contiguous samples")
    iq = iq - iq.mean()
    iq /= max(float(np.abs(iq).max()), 1e-12)
    centers, _, _ = occupied_channel(iq[None, :])
    center = float(centers[0])
    if radial_floor is not None and _clock_matched_statistics(iq, center, radial_probe=True) < radial_floor:
        return None
    if filtered:
        iq = filtered_channel(iq[None, :])[0][0]
    evidence = coherent_features(iq.reshape(-1, COHERENT_SAMPLES))
    return np.concatenate((np.quantile(evidence, [.20, .50, .80], axis=0).ravel(),
                           _clock_matched_statistics(iq, center))).astype(np.float32)


def minimum_clock_radial_fourth(features):
    """Read the smallest normalized radial fourth moment across the matched bands."""
    statistics_per_band = 7
    radial_fourth = features[..., -len(_MATCHED_WIDTHS) * statistics_per_band::statistics_per_band]
    return radial_fourth.min(axis=-1)
