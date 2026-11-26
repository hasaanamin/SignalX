"""Multiscale modulation features for channelized or raw complex IQ."""

from functools import lru_cache

import numpy as np
from scipy.fft import fft, fftfreq, ifft, rfft
from scipy.ndimage import uniform_filter1d

PROFILE = "ota_multiscale_v2"
FRAME_SIZES = (128, 1024)
MAX_FRAMES = 8
COHERENT_SAMPLES = 32768
_EPS = 1e-12


@lru_cache(maxsize=len(FRAME_SIZES))
def _axes(size):
    taper = np.hanning(size).astype(np.float32)
    return taper, fftfreq(size), np.arange(size)


def _unit_power(iq):
    values = iq - iq.mean(axis=1, keepdims=True)
    energy = np.square(np.abs(values)).mean(axis=1, keepdims=True)
    return values / np.sqrt(np.maximum(energy, _EPS))


def _channel(iq, taper, frequency):
    # Frequency is circular at Nyquist. Measure distance from the estimated
    # center before deriving the passband, including for signals across that edge.
    size = iq.shape[1]
    spectrum = np.square(np.abs(fft(iq * taper, axis=1)))
    smooth = uniform_filter1d(spectrum, max(5, size // 32) | 1, axis=1, mode="wrap")
    floor = np.quantile(smooth, .25, axis=1, keepdims=True)
    excess = np.maximum(smooth - 1.45 * floor, 0)
    total = np.maximum(excess.sum(axis=1), _EPS)
    moment = excess @ np.exp(2j * np.pi * frequency) / total
    center = np.angle(moment) / (2 * np.pi)
    distance = np.abs((frequency - center[:, None] + .5) % 1 - .5)
    order = np.argsort(distance, axis=1)
    cumulative = np.cumsum(np.take_along_axis(excess, order, axis=1), axis=1)
    radius = np.take_along_axis(distance, order, axis=1)
    width = [radius[np.arange(len(iq)), np.minimum((cumulative < q * total[:, None]).sum(axis=1), size - 1)]
             for q in (.5, .8, .94)]
    edge = np.clip(1.12 * width[-1] + .015, .032, .5)
    transition = np.minimum(.045, .25 * edge)
    response = np.clip((edge[:, None] - distance) / transition[:, None] + 1, 0, 1)
    restricted = ifft(fft(iq, axis=1) * response.astype(np.float32), axis=1)
    restricted *= np.exp(-2j * np.pi * center[:, None] * np.arange(size)).astype(np.complex64)
    peak = smooth.max(axis=1)
    return _unit_power(restricted), [
        *width, np.abs(moment), peak / (smooth.mean(axis=1) + _EPS),
        floor[:, 0] / (smooth.mean(axis=1) + _EPS),
        smooth.std(axis=1) / (smooth.mean(axis=1) + _EPS),
    ]


def _distribution(values, quantiles):
    return list(np.quantile(values, quantiles, axis=1))


def _line(values, taper):
    spectrum = np.abs(fft(values * taper, axis=1))
    return spectrum.max(axis=1) / (np.linalg.norm(values, axis=1) * np.linalg.norm(taper) + _EPS)


def _clock_shapes(iq, taper, time):
    size = iq.shape[1]
    energy = np.square(np.abs(iq))
    derivative = np.square(np.abs(np.diff(iq, axis=1, append=iq[:, -1:])))
    features = []
    for sequence in (energy, derivative):
        sequence = sequence - sequence.mean(axis=1, keepdims=True)
        lines = np.abs(rfft(sequence * taper, n=4 * size, axis=1))
        first = max(4, round(.018 * 4 * size))
        peak = first + lines[:, first:].argmax(axis=1)
        strength = lines[np.arange(len(iq)), peak] / (
            np.linalg.norm(sequence, axis=1) * np.linalg.norm(taper) + _EPS)
        rate = peak / (4 * size)
        # A bank of fractional symbol phases measures timing selectivity.
        # Use equal-sized lag features below for frames with too few symbols.
        phase_bin = (np.rint(time * rate[:, None] * 8).astype(np.intp) % 8
                     + 8 * np.arange(len(iq))[:, None]).ravel()
        bins = 8 * len(iq)
        weights = np.maximum(np.bincount(phase_bin, minlength=bins), 1).reshape(-1, 8)
        fourth = np.bincount(phase_bin, np.square(energy).ravel(), minlength=bins).reshape(-1, 8) / weights
        power = np.bincount(phase_bin, energy.ravel(), minlength=bins).reshape(-1, 8) / weights
        shape = fourth / (np.square(power) + _EPS)
        features.extend((strength, rate, shape.min(axis=1), shape.max(axis=1)))
    return features


def _shape(iq, taper, time):
    magnitude = np.abs(iq)
    power = np.square(magnitude)
    features = _distribution(magnitude, (.05, .15, .3, .5, .7, .85, .95, .99))
    features.extend((np.square(power).mean(axis=1), (power**3).mean(axis=1)))
    harmonic = iq / np.maximum(magnitude, .30)
    for _ in (2, 4, 8):
        harmonic = np.square(harmonic)
        features.extend((_line(harmonic, taper), np.abs(harmonic.mean(axis=1))))
    for lag in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        correlation = iq[:, lag:] * iq[:, :-lag].conj()
        features.append(np.abs(correlation.mean(axis=1)))
        phase = correlation / np.maximum(np.abs(correlation), .14)
        if lag in (1, 2, 4, 8, 16):
            relative = np.angle(phase * (phase.mean(axis=1, keepdims=True).conj() + _EPS))
            features.extend(_distribution(relative, (.1, .25, .5, .75, .9)))
        for _ in (1, 2, 4, 8):
            features.append(np.abs(phase.mean(axis=1)))
            phase = np.square(phase)
    return features + _clock_shapes(iq, taper, time)


def frame_features(iq):
    """Return one row per complete 128- or 1,024-sample observation."""
    iq = np.asarray(iq)
    if iq.ndim != 2 or iq.shape[1] not in FRAME_SIZES or not np.iscomplexobj(iq):
        raise ValueError("Expected a batch of 128- or 1,024-sample IQ frames")
    taper, frequency, time = _axes(iq.shape[1])
    scale = np.maximum(np.abs(iq.real), np.abs(iq.imag)).max(axis=1, keepdims=True)
    normalized = iq / np.where(scale > 0, scale, 1)
    iq = _unit_power(normalized.astype(np.complex64, copy=False))
    selected, spectral = _channel(iq, taper, frequency)
    return np.stack(spectral + _shape(iq, taper, time) + _shape(selected, taper, time),
                    axis=1).astype(np.float32)


def observation_scores(models, iq):
    """Pool class probabilities over complete neighboring frames of one capture."""
    size = max(size for size in models if size <= len(iq))
    count = min(len(iq) // size, MAX_FRAMES)
    rows = iq[:count * size].reshape(count, size)
    varying = np.any(rows != rows[:, :1], axis=1)
    if not varying.any():
        return size, rows.size, None
    estimator = models[size]["model"]
    if models[size].get("input") == "iq":
        probabilities = estimator.predict_iq_proba(rows[varying])
    else:
        probabilities = estimator.predict_proba(frame_features(rows[varying]))
    scores = probabilities.mean(axis=0)
    return size, rows.size, scores


def coherent_features(iq):
    """Measure PSK harmonics over a contiguous 32,768-sample observation."""
    iq = np.asarray(iq)
    if iq.ndim != 2 or iq.shape[1] != COHERENT_SAMPLES or not np.iscomplexobj(iq):
        raise ValueError(f"Expected a batch of {COHERENT_SAMPLES}-sample IQ observations")
    scale = np.maximum(np.abs(iq.real), np.abs(iq.imag)).max(axis=1, keepdims=True)
    raw = _unit_power((iq / np.where(scale > 0, scale, 1)).astype(np.complex64))
    taper, frequency, time = _axes(COHERENT_SAMPLES)
    spectrum = fft(raw, axis=1)
    power = np.square(np.abs(fft(raw * taper, axis=1)))
    smooth = uniform_filter1d(power, 257, axis=1, mode="wrap")
    floor = np.quantile(smooth, .20, axis=1, keepdims=True)
    excess = np.maximum(smooth - 2 * floor, 0)
    center = np.angle(excess @ np.exp(2j * np.pi * frequency)) / (2 * np.pi)
    distance = np.abs((frequency - center[:, None] + .5) % 1 - .5)
    shifted = np.exp(-2j * np.pi * center[:, None] * time).astype(np.complex64)
    coverage = np.maximum(excess.sum(axis=1), _EPS)
    result = [floor[:, 0] / (smooth.mean(axis=1) + _EPS)]
    for width in (.08, .15, .22, .35, .5):
        mask = np.clip((width - distance) / min(.025, .27 * width), 0, 1).astype(np.float32)
        samples = _unit_power(ifft(spectrum * mask, axis=1) * shifted)
        amplitude = np.abs(samples)
        envelope = amplitude**2
        result += [
            (excess * (distance <= width)).sum(axis=1) / coverage,
            np.mean(envelope**2, axis=1),
            np.mean(envelope**3, axis=1),
            np.abs((samples[:, 1:] * samples[:, :-1].conj()).mean(axis=1)),
        ]
        harmonic = samples / np.maximum(amplitude, .30)
        for order in (2, 4, 8):
            harmonic = np.square(harmonic)
            # Rotate relative to the observed spectrum. A valid PSK carrier
            # can still be off center when the channel response is asymmetric.
            line = np.abs(fft(harmonic * taper, axis=1))
            index = line.argmax(axis=1)
            peak = line[np.arange(len(line)), index]
            result.extend((peak / (np.linalg.norm(harmonic, axis=1) * np.linalg.norm(taper) + _EPS),
                           np.abs(frequency[index]) / order))
    return np.stack(result, axis=1).astype(np.float32)


def psk_harmonics(coherent, label):
    """Compare the indicated PSK carrier harmonic against the lower harmonics."""
    bands = coherent[:, 1:].reshape(len(coherent), -1, 10)
    selected, alternate = (4, (6, 8)) if label == "bpsk" else (8, (4, 6))
    strength = np.where(bands[:, :, 0] >= .30, bands[:, :, selected], 0.)
    others = np.maximum(bands[:, :, alternate[0]], bands[:, :, alternate[1]])
    return strength, strength / np.maximum(others, .01)


def symbol_clock_strength(iq):
    """Measure an envelope clock line away from DC over a contiguous observation."""
    taper, _, _ = _axes(iq.shape[1])
    energy = np.abs(iq)**2
    clock = (energy - energy.mean(1, keepdims=True)) * taper
    lines = np.abs(rfft(clock, n=2 * iq.shape[1], axis=1))
    first, last = round(.025 * 2 * iq.shape[1]), round(.44 * 2 * iq.shape[1])
    normalizer = np.linalg.norm(clock, axis=1) * np.sqrt(iq.shape[1])
    return lines[:, first:last].max(1) / np.maximum(normalizer, _EPS)


def match_psk_harmonics(coherent, clock, gates):
    matches = []
    for label, gate in gates.items():
        strength, ratio = psk_harmonics(coherent, label)
        if np.any((strength >= gate["strength"]) & (ratio >= gate["ratio"]) & (clock[:, None] >= gate["clock"])):
            matches.append(label)
    return matches[0] if len(matches) == 1 else None


def psk_symbol_harmonics(iq):
    """Measure carrier harmonics after blind clock recovery on contiguous IQ."""
    from scipy.fft import next_fast_len

    from .waveform_features import _peak_refinement

    size = len(iq)
    taper, frequency, time = _axes(size)
    raw = _unit_power(iq.astype(np.complex64)[None, :])[0]
    spectrum = np.abs(fft(raw * taper))**2
    smooth = uniform_filter1d(spectrum, 257, mode="wrap")
    excess = np.maximum(smooth - 1.4 * np.quantile(smooth, .20), 0)
    center = np.angle(excess @ np.exp(2j * np.pi * frequency)) / (2 * np.pi)
    baseband = raw * np.exp(-2j * np.pi * center * time)
    energy = np.abs(baseband)**2
    clock = (energy - energy.mean()) * taper
    lines = np.abs(rfft(clock, n=2 * size))
    first, last = int(.025 * 2 * size), int(.44 * 2 * size)
    tick = first + int(lines[first:last].argmax())
    strength = float(lines[tick] / max(np.linalg.norm(clock) * np.sqrt(size), _EPS))
    if strength < .06:
        return strength, 0., 0.
    baud = (tick + _peak_refinement(lines, tick)) / (2 * size)
    response = np.cos(.5 * np.pi * np.clip((np.abs(frequency) / baud - .325) / .35, 0, 1))
    filtered = ifft(fft(baseband) * response)
    offset = -np.angle(clock @ np.exp(-2j * np.pi * baud * time)) / (2 * np.pi)
    periods = np.arange(10, int(size * baud) - 10)
    grid = (periods + offset + np.arange(6)[:, None] / 6) / baud
    symbols = np.interp(grid.ravel(), time, filtered).reshape(grid.shape)
    symbols = symbols / np.sqrt(np.maximum(np.mean(np.abs(symbols)**2, axis=1, keepdims=True), _EPS))
    phase = symbols / np.maximum(np.abs(symbols), .30)
    taper = np.hanning(len(periods))
    peaks = []
    for order in (2, 4, 8):
        harmonic = phase**order
        lines = np.abs(fft(harmonic * taper, n=next_fast_len(2 * len(periods)), axis=1))
        normalizer = np.linalg.norm(harmonic, axis=1) * np.linalg.norm(taper)
        peaks.append(float((lines.max(1) / np.maximum(normalizer, _EPS)).max()))
    second, fourth, eighth = peaks
    return strength, eighth, eighth / max(second, fourth, .01)


def qpsk_features(coherent):
    """Select phase-harmonic and envelope evidence for weak QPSK."""
    bands = coherent[:, 1:].reshape(len(coherent), -1, 10)
    second, fourth, eighth = (bands[:, :, index] for index in (4, 6, 8))
    coherence = np.stack((second, fourth, eighth, fourth / (second + .018),
                          eighth / (fourth + .018)), axis=2)
    features = np.concatenate((bands[:, :, [1, 2, 3]], np.log(np.maximum(coherence, 1e-5)),
                               bands[:, :, 7:8]), axis=2)
    return features.reshape(len(coherent), -1)


def qpsk_fourth_harmonic(coherent):
    bands = coherent[:, 1:].reshape(len(coherent), -1, 10)
    return bands[:, :, 6].max(1)


class QPSKScoreEnsemble:
    """Combine statistically calibrated raw and channelized QPSK estimators."""

    classes_ = np.array(["other", "qpsk"])

    def __init__(self, estimators):
        self.estimators = tuple(estimators)
        if not self.estimators or any(not np.array_equal(estimator.classes_, self.classes_)
                                      for estimator in self.estimators):
            raise ValueError("The QPSK ensemble requires estimators with aligned class scores")

    def predict_proba(self, features):
        qpsk = np.maximum.reduce([estimator.predict_proba(features)[:, 1]
                                  for estimator in self.estimators])
        return np.column_stack((1 - qpsk, qpsk))
