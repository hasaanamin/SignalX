"""Measure spectral separation and temporal alternation of two FSK tones."""

import numpy as np
from scipy.fft import fft, fftfreq, ifft
from scipy.ndimage import uniform_filter1d

FSK_SAMPLES = 2048
FSK_SHORT_SAMPLES = 1024


def two_tone_features(iq):
    iq = np.asarray(iq, dtype=np.complex64)
    if iq.ndim != 2 or iq.shape[1] not in (FSK_SHORT_SAMPLES, FSK_SAMPLES):
        raise ValueError(f"Expected a batch of {FSK_SHORT_SAMPLES}- or {FSK_SAMPLES}-sample IQ windows")
    size = iq.shape[1]
    iq = iq - iq.mean(axis=1, keepdims=True)
    iq /= np.maximum(np.abs(iq).max(axis=1, keepdims=True), 1e-12)
    frequency = fftfreq(size).astype(np.float32)
    taper = np.hanning(size).astype(np.float32)
    spectrum = fft(iq, axis=1)
    power = uniform_filter1d(np.abs(fft(iq * taper, axis=1))**2, 7, axis=1, mode="wrap")
    r = np.arange(len(iq))
    first = power.argmax(axis=1)
    d1 = np.abs((frequency - frequency[first, None] + .5) % 1 - .5)
    second = np.where(d1 >= .012, power, 0.).argmax(axis=1)
    d2 = np.abs((frequency - frequency[second, None] + .5) % 1 - .5)
    separation = d1[r, second]
    floor = np.maximum(np.median(power, axis=1), 1e-12)
    total = np.maximum(power.sum(axis=1), 1e-12)
    centers = np.column_stack((power[r, first] / floor, power[r, second] / floor))
    major, minor = centers.T
    features = [separation, np.log1p(major), np.log1p(minor), minor / np.maximum(major, 1e-12)]
    duty_quantiles = (.05, .25, .5, .75, .95)
    for bandwidth in (.16, .29, .41):
        width = np.maximum(separation * bandwidth, .004)[:, None]
        a = np.exp(-.5 * (d1 / width)**4)
        b = np.exp(-.5 * (d2 / width)**4)
        first_power = np.square(np.abs(ifft(spectrum * a, axis=1)))
        second_power = np.square(np.abs(ifft(spectrum * b, axis=1)))
        energy = first_power + second_power
        difference = (first_power - second_power) / np.maximum(energy, 1e-12)
        bias = difference.mean(axis=1)
        ac_a = first_power - first_power.mean(axis=1, keepdims=True)
        ac_b = second_power - second_power.mean(axis=1, keepdims=True)
        features.extend((
            (power * np.minimum(a + b, 1.)).sum(axis=1) / total,
            (ac_a * ac_b).sum(axis=1) / np.maximum(np.linalg.norm(ac_a, axis=1) * np.linalg.norm(ac_b, axis=1), 1e-12),
            np.mean(np.abs(difference), axis=1),
            bias,
            np.mean(np.abs(np.diff(difference, axis=1)), axis=1),
            np.mean((difference[:, 1:] >= 0) != (difference[:, :-1] >= 0), axis=1),
            np.std(energy, axis=1) / np.maximum(energy.mean(axis=1), 1e-12),
        ))
        features.extend(np.quantile(difference, duty_quantiles, axis=1))
    return np.stack(features, axis=1).astype(np.float32)
