"""Deterministic IQ features for the standalone modulation model."""

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.fft import fft, fftfreq, ifft, rfft, rfftfreq
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, resample_poly

from .modulation import WindowQualityError

LABELS = ("bpsk", "qpsk", "8psk", "16qam", "64qam", "2fsk", "gmsk")
SAMPLE_RATE = 1_000_000
WINDOW = 8192
SYMBOL_RECOVERY_SAMPLES = 65536
PROFILE = "single_carrier_1msps_8192_v2"
_FREQ = fftfreq(WINDOW)
_CLOCK_FREQ = rfftfreq(WINDOW * 4)
_CLOCK_BAND = np.flatnonzero((_CLOCK_FREQ >= .025) & (_CLOCK_FREQ <= .27))
_TAPER = np.hanning(WINDOW)
_TAPER_NORM = np.linalg.norm(_TAPER)
_TAPER_SUM = _TAPER.sum()
_TIME = np.arange(WINDOW)
_EPS = 1e-14
_FILTER_BANDWIDTH = np.sum(np.clip((.142 - np.abs(_FREQ)) / .025, 0, 1)**2)


def normalized_iq(iq):
    iq = np.asarray(iq)
    if iq.shape != (WINDOW,) or not np.iscomplexobj(iq) or not np.isfinite(iq).all():
        raise WindowQualityError(f"Expected {WINDOW} finite complex samples")
    z = iq.astype(np.complex128)
    scale = max(np.max(np.abs(z.real)), np.max(np.abs(z.imag)))
    if scale <= 0:
        raise WindowQualityError("Zero-power window")
    z /= scale
    z -= z.mean()
    rms = np.sqrt(np.mean(np.abs(z)**2))
    if rms <= _EPS:
        raise WindowQualityError("No variation after DC removal")
    return z / rms


def _band_limit(z, noise_guard_hz=None):
    psd = np.abs(fft(z * _TAPER))**2
    smoothed = uniform_filter1d(psd, 65, mode="wrap")
    absolute_frequency = np.abs(_FREQ)
    if noise_guard_hz is None:
        guard = absolute_frequency > .32
    else:
        low, high = noise_guard_hz
        guard = (absolute_frequency >= low / SAMPLE_RATE) & (absolute_frequency <= high / SAMPLE_RATE)
    floor = np.median(smoothed[guard])
    excess = np.maximum(smoothed - 1.6 * floor, 0)
    weight = excess.sum()
    center = np.clip(float(excess @ _FREQ / (weight + _EPS)), -.18, .18)
    shifted = np.abs(_FREQ - center)
    outside_fraction = float(excess[shifted > .135].sum() / (weight + _EPS))
    mask = np.clip((.142 - shifted) / .025, 0, 1)
    noise = floor * np.sum(mask**2)
    power = float(psd @ (mask**2))
    snr = float(10 * np.log10(max(power - noise, _EPS) / max(noise, _EPS)))
    filtered = ifft(fft(z) * mask) * np.exp(-2j * np.pi * center * _TIME)
    filtered /= np.sqrt(np.mean(np.abs(filtered)**2) + _EPS)
    peak_fraction = float(smoothed.max() / (weight + noise + _EPS))
    # Characterize occupied energy after removing the estimated wideband floor.
    centers = np.linspace(.008, .136, 9)
    radial = [excess[shifted <= radius].sum() / (weight + _EPS) for radius in centers]
    return filtered, [snr, outside_fraction, peak_fraction, *radial], center


def _shape(z):
    magnitude = np.abs(z)
    energy = magnitude**2
    unit = z / np.maximum(magnitude, .20)
    features = [float(np.mean(energy**p)) for p in (2, 3, 4)]
    features.extend(np.quantile(magnitude, [.05, .15, .3, .5, .7, .85, .95, .99]))
    for lag in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        corr = z[lag:] * z[:-lag].conj()
        delta = unit[lag:] * unit[:-lag].conj()
        features.append(abs(corr.mean()))
        features.extend(_dyadic_moments(delta))
        if lag in (1, 4, 8):
            phase = np.angle(delta * (np.conj(delta.mean()) + _EPS))
            features.extend(np.quantile(phase, [.05, .25, .5, .75, .95]))
    return features


def _dyadic_moments(values):
    """Integer powers by multiplication keep the short feature job bounded."""
    squared = values * values
    fourth = squared * squared
    return (abs(values.mean()), abs(squared.mean()), abs(fourth.mean()), abs((fourth * fourth).mean()))


def _constellation_fits(symbols):
    """Approximate square-QAM fit across candidate symbol sampling phases."""
    count = symbols.shape[1]
    size = 4 * count
    phase = symbols / np.maximum(np.abs(symbols), .20)
    phase2 = phase * phase
    fourth = phase2 * phase2
    spectra = np.abs(fft(fourth * np.hanning(count), n=size, axis=1))
    peak = spectra.argmax(axis=1)
    grid = np.arange(len(peak))
    left, center, right = (spectra[grid, (peak + shift) % size] for shift in (-1, 0, 1))
    correction = .5 * (left - right) / np.minimum(left - 2 * center + right, -_EPS)
    frequency = ((peak + correction + size / 2) % size - size / 2) / size
    derotated = symbols * np.exp(-.5j * np.pi * frequency[:, None] * np.arange(count))
    squared = derotated * derotated
    phase_offset = .25 * (np.angle(np.mean(squared * squared, axis=1)) - np.pi)
    derotated *= np.exp(-1j * phase_offset[:, None])
    fits = []
    for side in (2, 4, 8, 16):
        scale = np.sqrt(2 * (side**2 - 1) / 3)
        i = (derotated.real * scale + side - 1) / 2
        q = (derotated.imag * scale + side - 1) / 2
        loss = ((i - np.clip(np.rint(i), 0, side - 1))**2
                + (q - np.clip(np.rint(q), 0, side - 1))**2) * (4 / scale**2)
        fits.extend((np.min(loss.mean(axis=1)), np.median(loss.mean(axis=1)),
                     np.min(np.quantile(loss, .85, axis=1))))
    return fits


def _matched_symbols(spectrum, rate, clock_phase):
    # A root-raised-cosine receiver limits noise near the recovered symbol
    # rate. Try timing phases because the blind clock line can have either sign.
    frequency = np.abs(_FREQ) / rate
    response = np.cos(.5 * np.pi * np.clip((frequency - .325) / .35, 0, 1))
    filtered = ifft(spectrum * response)
    period = 1 / rate
    grid = np.arange(8, WINDOW / period - 9)
    points = (grid[None, :] + clock_phase + np.arange(8)[:, None] / 8) * period
    symbols = np.interp(points.ravel(), _TIME, filtered).reshape(points.shape)
    return symbols, response


def _matched_symbol_features(spectrum, rate, clock_phase, noise_density):
    symbols, response = _matched_symbols(spectrum, rate, clock_phase)
    energy = np.abs(symbols)**2
    power = energy.mean(axis=1)
    noise_power = noise_density * np.sum(response**2)
    signal_power = np.maximum(power - noise_power, .1 * power + _EPS)
    fourth = (energy**2).mean(axis=1)
    sixth = (energy**3).mean(axis=1)
    # Circular complex Gaussian noise leaves these higher-order cumulants
    # unchanged. Normalize by estimated signal power at each timing phase.
    c42 = (fourth - 2 * power**2) / signal_power**2
    c63 = (sixth - 9 * power * fourth + 12 * power**3) / signal_power**3
    squared = symbols * symbols
    fourth_harmonic = np.abs(fft(squared * squared * np.hanning(symbols.shape[1]), axis=1))
    cyclic = fourth_harmonic.max(axis=1) / (symbols.shape[1] * signal_power**2)
    quantiles = np.quantile(energy / signal_power[:, None], (.15, .5, .85), axis=1)
    return [value for stat in (c42, c63, cyclic, *quantiles)
            for value in (stat.min(), np.median(stat), stat.max())]


def _clock_lines(z):
    energy = np.abs(z)**2
    increment = np.angle(z[1:] * z[:-1].conj())
    phase_step = np.r_[increment, increment[-1]]
    clock_signals = np.array((energy, np.abs(np.diff(z, append=z[-1]))**2, phase_step**2))
    clock_signals -= clock_signals.mean(axis=1, keepdims=True)
    return clock_signals, rfft(clock_signals * _TAPER, n=4 * WINDOW, axis=-1)


def _timing_features(z, constellation, noise_density=None):
    clock_signals, lines = _clock_lines(z)
    features = []
    square_fits = []
    matched = []
    matched_spectrum = fft(z) if noise_density is not None else None
    for signal, line in zip(clock_signals[:2], lines[:2]):
        peak_bin = _CLOCK_BAND[np.argmax(np.abs(line[_CLOCK_BAND]))]
        rate = _CLOCK_FREQ[peak_bin]
        strength = abs(line[peak_bin]) / (np.linalg.norm(signal) * _TAPER_NORM + _EPS)
        features.extend((rate, strength))
        clock_phase = -np.angle(line[peak_bin]) / (2 * np.pi)
        period = 1 / rate
        grid = np.arange(8, WINDOW / period - 9)
        points = (grid[None, :] + clock_phase + np.arange(8)[:, None] / 8) * period
        sampled = np.interp(points.ravel(), _TIME, z).reshape(points.shape)
        sampled /= np.sqrt(np.mean(np.abs(sampled)**2, axis=1, keepdims=True) + _EPS)
        mag = np.abs(sampled)
        # Evaluate all timing phases so a peak/trough convention does not pick
        # a different symbol sample for different pulse shapes.
        for stat in (np.mean(mag**4, axis=1), np.mean(mag**6, axis=1),
                     np.quantile(mag, .15, axis=1), np.quantile(mag, .9, axis=1)):
            features.extend((stat.min(), np.median(stat), stat.max()))
        harmonic = sampled / np.maximum(mag, .20)
        for _ in (2, 4, 8):
            harmonic = harmonic * harmonic
            spectrum = np.abs(fft(harmonic, axis=1))
            indicator = np.max(spectrum, axis=1) / len(grid)
            features.extend((np.median(indicator), indicator.max()))
        if constellation:
            square_fits.extend(_constellation_fits(sampled))
        if matched_spectrum is not None:
            matched.extend(_matched_symbol_features(matched_spectrum, rate, clock_phase, noise_density))
    harmonic = z / np.maximum(np.abs(z), .20)
    for order in (2, 4, 8):
        harmonic = harmonic * harmonic
        spectrum = np.abs(fft(harmonic * _TAPER))
        band = np.abs(_FREQ) <= .036 * order
        features.append(spectrum[band].max() / _TAPER_SUM)
    diff_band = np.abs(lines[2, _CLOCK_BAND])
    features.append(diff_band.max() / (np.linalg.norm(clock_signals[2]) * _TAPER_NORM + _EPS))
    return features + square_fits + matched


def extract(iq, *, timing=True, constellation=False, matched_symbols=False, noise_guard_hz=None):
    """Return a finite feature row with signal evidence in the first columns."""
    z = normalized_iq(iq)
    band, spectral, _ = _band_limit(z, noise_guard_hz)
    features = spectral + _shape(band)
    if timing:
        noise_density = None
        if matched_symbols:
            noise_density = 1 / (_FILTER_BANDWIDTH * (1 + 10**(spectral[0] / 10)))
        features.extend(_timing_features(band, constellation, noise_density))
    return np.asarray(features, dtype=np.float32)


@dataclass(frozen=True)
class SymbolPreview:
    symbols: np.ndarray
    carrier_offset_hz: float
    symbol_rate_baud: float
    first_symbol_sample: float | None = None


def _peak_refinement(spectrum, peak):
    left, center, right = (spectrum[(peak + offset) % len(spectrum)] for offset in (-1, 0, 1))
    return float(np.clip(0.5 * (left - right) / min(left - 2 * center + right, -_EPS), -.5, .5))


def _preview_baseband(iq, sample_rate):
    if sample_rate not in (SAMPLE_RATE, 1_920_000, 2_000_000):
        return None
    if sample_rate != SAMPLE_RATE:
        sample_rate = int(sample_rate)
        factor = gcd(SAMPLE_RATE, sample_rate)
        iq = resample_poly(iq.astype(np.complex128), SAMPLE_RATE // factor, sample_rate // factor)[:WINDOW]
    try:
        band, _, center = _band_limit(normalized_iq(iq))
    except WindowQualityError:
        return None
    return band, center


def _symbol_alignment(samples, order, phase_reference):
    """Use rotational symmetry to estimate the residual carrier at symbol times."""
    count = samples.shape[1]
    index = np.arange(count)
    unit = samples / np.maximum(np.abs(samples), .20)
    harmonic = unit**order
    size = 4 * count
    spectrum = np.abs(fft(harmonic * np.hanning(count), n=size, axis=1))
    peaks = np.argmax(spectrum, axis=1)
    refinement = np.array([_peak_refinement(line, peak) for line, peak in zip(spectrum, peaks)])
    frequency = ((peaks + refinement + size / 2) % size - size / 2) / (size * order)
    rotation = np.exp(-2j * np.pi * frequency[:, None] * index)
    moment = np.mean(harmonic * rotation**order, axis=1)
    phase = np.angle(moment) / order - phase_reference
    corrected = samples * rotation * np.exp(-1j * phase[:, None])
    corrected /= np.sqrt(np.mean(np.abs(corrected)**2, axis=1, keepdims=True) + _EPS)
    return corrected, frequency, np.abs(moment)


def _constellation_error(symbols, order, phase_reference, square_qam):
    if square_qam:
        scale = np.sqrt(10)
        i = np.clip(np.rint((symbols.real * scale + 3) / 2), 0, 3).astype(int)
        q = np.clip(np.rint((symbols.imag * scale + 3) / 2), 0, 3).astype(int)
        ideal = ((2 * i - 3) + 1j * (2 * q - 3)) / scale
        bins = 4 * i + q
    else:
        bins = np.rint((np.angle(symbols) - phase_reference) * order / (2 * np.pi)).astype(int) % order
        ideal = np.exp(1j * (phase_reference + 2 * np.pi * bins / order))
    return np.mean(np.abs(symbols - ideal)**2), np.unique(bins).size


def _qpsk_phase_consistent(symbols, fourfold_coherence):
    # A residual carrier alias can move a BPSK twofold line away from DC.
    unit = symbols / np.maximum(np.abs(symbols), .20)
    taper = np.hanning(len(unit))
    twofold = np.max(np.abs(fft(unit**2 * taper, n=2 * len(unit)))) / taper.sum()
    return twofold <= max(.07, .60 * fourfold_coherence)


def _weak_qpsk_lock(symbols, coherence):
    # Low-SNR symbols can exceed the clean constellation error limit while
    # still retaining the same fourfold phase in separated parts of the burst.
    unit = symbols / np.maximum(np.abs(symbols), .20)
    halves = np.array_split(unit, 2)
    # The ideal diagonal QPSK constellation has a negative real fourth moment.
    if not all(-np.mean(half**4).real >= .065 and abs(np.mean(half**2)) <= .045 for half in halves):
        return False
    if not _qpsk_phase_consistent(symbols, coherence):
        return False
    from .qam_likelihood import qpsk_lattice_supported

    return qpsk_lattice_supported(symbols)


_SYMBOL_PREVIEWS = {
    "bpsk": (2, 0., .35, .45, 2),
    "qpsk": (4, np.pi / 4, .23, .39, 4),
    "8psk": (8, 0., .18, .33, 8),
    "16qam": (4, np.pi / 4, .12, .23, 12),
}


def _legacy_symbol_preview(iq, sample_rate, modulation, profile):
    prepared = _preview_baseband(iq, sample_rate)
    if prepared is None:
        return None
    band, center = prepared
    order, phase_reference, coherence_floor, evm_limit, minimum_states = profile
    square_qam = modulation == "16qam"
    size = 4 * WINDOW
    clock_signals, lines = _clock_lines(band)
    filtered_spectrum = fft(band)
    best = None
    best_error = evm_limit**2
    for signal, line in zip(clock_signals[:2], lines[:2]):
        magnitude = np.abs(line)
        peak = _CLOCK_BAND[np.argmax(magnitude[_CLOCK_BAND])]
        strength = magnitude[peak] / (np.linalg.norm(signal) * _TAPER_NORM + _EPS)
        if strength < .035:
            continue
        rate = _CLOCK_FREQ[peak] + _peak_refinement(magnitude, peak) / size
        phase = -np.angle(np.sum(signal * _TAPER * np.exp(-2j * np.pi * rate * _TIME))) / (2 * np.pi)
        candidates, _ = _matched_symbols(filtered_spectrum, rate, phase)
        candidates /= np.sqrt(np.mean(np.abs(candidates)**2, axis=1, keepdims=True) + _EPS)
        recovered, frequencies, coherences = _symbol_alignment(candidates, order, phase_reference)
        for symbols, frequency, coherence in zip(recovered, frequencies, coherences):
            if coherence < coherence_floor:
                continue
            error, states = _constellation_error(symbols, order, phase_reference, square_qam)
            if error < best_error and states >= minimum_states:
                if modulation == "qpsk" and not _qpsk_phase_consistent(symbols, coherence):
                    continue
                best_error = error
                best = SymbolPreview(symbols, (center + frequency * rate) * SAMPLE_RATE, rate * SAMPLE_RATE)
    return best


def _native_symbol_preview(iq, sample_rate, modulation, profile):
    """Recover clocks and symbols at the capture rate when the legacy band is too narrow."""
    iq = np.asarray(iq)
    if (iq.ndim != 1 or len(iq) < 4096 or not np.iscomplexobj(iq)
            or not isinstance(sample_rate, (int, float, np.integer, np.floating))
            or not np.isfinite(sample_rate) or sample_rate <= 0):
        return None
    raw = iq[:SYMBOL_RECOVERY_SAMPLES].astype(np.complex128)
    if not np.isfinite(raw).all():
        return None
    raw -= raw.mean()
    scale = np.sqrt(np.mean(np.abs(raw)**2))
    if scale <= _EPS:
        return None
    raw /= scale
    size = len(raw)
    time = np.arange(size)
    frequency = fftfreq(size)
    taper = np.hanning(size)
    power = uniform_filter1d(np.abs(fft(raw * taper))**2, 65, mode="wrap")
    excess = np.maximum(power - 1.4 * np.quantile(power, .20), 0)
    center = np.angle(excess @ np.exp(2j * np.pi * frequency)) / (2 * np.pi)
    baseband = raw * np.exp(-2j * np.pi * center * time)
    envelopes = np.stack((np.abs(baseband)**2, np.abs(np.diff(baseband, append=baseband[-1]))**2))
    envelopes -= envelopes.mean(axis=1, keepdims=True)
    lines = np.abs(rfft(envelopes * taper, n=4 * size, axis=1))
    first = max(4, round(4 * size * .0125))
    stop = round(4 * size * .46)
    spectrum = fft(baseband)
    order, phase_reference, coherence_floor, evm_limit, minimum_states = profile
    best = None
    best_error = evm_limit**2
    weak_qpsk = None
    weak_qpsk_error = .60**2
    minimum_coherence = .08 if modulation == "qpsk" else coherence_floor
    for envelope, line in zip(envelopes, lines):
        peaks = find_peaks(line[first:stop], distance=16)[0] + first
        ranked = peaks[np.argsort(line[peaks])[-3:][::-1]]
        line_scale = np.linalg.norm(envelope) * np.linalg.norm(taper)
        for peak in ranked:
            firm_clock = line[peak] >= .025 * line_scale
            # Give the strongest weaker clock a chance to prove itself on a
            # full observation using the QPSK-specific checks below.
            if not firm_clock and not (modulation == "qpsk" and size == SYMBOL_RECOVERY_SAMPLES
                                       and peak == ranked[0] and line[peak] >= .020 * line_scale):
                continue
            baud = (peak + _peak_refinement(line, peak)) / (4 * size)
            margin = min(.49, .68 * baud)
            response = np.cos(.5 * np.pi * np.clip((np.abs(frequency) - .35 * baud) /
                                                   (margin - .35 * baud), 0, 1))
            matched = ifft(spectrum * response)
            phase = -np.angle((envelope * taper) @ np.exp(-2j * np.pi * baud * time)) / (2 * np.pi)
            ticks = np.arange(12, int(size * baud) - 12)
            positions = (ticks[None, :] + phase + np.arange(8)[:, None] / 8) / baud
            samples = np.interp(positions.ravel(), time, matched).reshape(positions.shape)
            samples /= np.sqrt(np.maximum(np.mean(np.abs(samples)**2, axis=1, keepdims=True), _EPS))
            corrected, offsets, coherences = _symbol_alignment(samples, order, phase_reference)
            for symbols, offset, coherence, ticks_at_phase in zip(corrected, offsets, coherences, positions):
                if coherence < minimum_coherence:
                    continue
                error, states = _constellation_error(symbols, order, phase_reference, modulation == "16qam")
                carrier_hz = (center + offset * baud) * sample_rate
                if firm_clock and coherence >= coherence_floor and states >= minimum_states and error < best_error:
                    if modulation == "qpsk" and not _qpsk_phase_consistent(symbols, coherence):
                        continue
                    best_error = error
                    best = SymbolPreview(symbols, carrier_hz, baud * sample_rate, ticks_at_phase[0])
                elif (best is None and modulation == "qpsk" and len(symbols) >= 4096
                      and states == 4 and error < weak_qpsk_error and _weak_qpsk_lock(symbols, coherence)):
                    weak_qpsk_error = error
                    weak_qpsk = SymbolPreview(symbols, carrier_hz, baud * sample_rate, ticks_at_phase[0])
    return best if best is not None else weak_qpsk


def symbol_preview(iq, sample_rate, modulation, *, prefer_native=False):
    """Estimate a carrier and recover symbols for a PSK or 16-QAM constellation."""
    profile = _SYMBOL_PREVIEWS.get(modulation)
    if profile is None:
        return None
    if prefer_native:
        preview = _native_symbol_preview(iq, sample_rate, modulation, profile)
        if preview is not None:
            return preview
    count = int(WINDOW * sample_rate // SAMPLE_RATE) if sample_rate in (SAMPLE_RATE, 1_920_000, 2_000_000) else 0
    if count and len(iq) >= count:
        preview = _legacy_symbol_preview(iq[:count], sample_rate, modulation, profile)
        if preview is not None:
            return preview
    return None if prefer_native else _native_symbol_preview(iq, sample_rate, modulation, profile)


def bpsk_symbol_preview(iq, sample_rate):
    """Return the BPSK symbol preview."""
    return symbol_preview(iq, sample_rate, "bpsk")


def frequency_preview(iq, sample_rate):
    """Measure the native-rate phase slope relative to its median frequency."""
    iq = np.asarray(iq)
    if (iq.ndim != 1 or len(iq) < 8 or not np.iscomplexobj(iq)
            or not isinstance(sample_rate, (int, float, np.integer, np.floating))
            or not np.isfinite(sample_rate) or sample_rate <= 0):
        return None
    iq = iq[:SYMBOL_RECOVERY_SAMPLES]
    if not np.isfinite(iq).all():
        return None
    frequency = np.angle(iq[1:] * iq[:-1].conj()) * (sample_rate / (2 * np.pi))
    return uniform_filter1d(frequency - np.median(frequency), 5)[2:-2]
