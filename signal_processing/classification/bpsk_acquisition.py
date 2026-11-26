"""Carrier-aided blind timing acquisition for weak narrowband BPSK."""

import numpy as np
from scipy.fft import fft, fftfreq, ifft, next_fast_len, rfft
from scipy.integrate import cumulative_trapezoid

from .waveform_features import SYMBOL_RECOVERY_SAMPLES, SymbolPreview, _peak_refinement


def _recover_carrier(iq, sample_rate):
    # Squaring removes BPSK's symbol signs. Short overlapping blocks keep
    # the carrier line narrow even when the carrier drifts across the burst.
    size = min(len(iq) // 3, max(768, round(.04 * sample_rate)))
    hop = size // 2
    starts = np.arange(0, len(iq) - size + 1, hop)
    blocks = np.lib.stride_tricks.sliding_window_view(iq, size)[starts]
    taper = np.hanning(size)
    squared = blocks**2
    nfft = next_fast_len(4 * size)
    frequencies = fftfreq(nfft)
    search = np.flatnonzero(np.abs(frequencies) < .45)
    spectra = np.abs(fft(squared * taper, n=nfft, axis=1))
    peaks = search[np.argmax(spectra[:, search], axis=1)]
    strength = spectra[np.arange(len(peaks)), peaks] / np.maximum(np.abs(squared) @ taper, 1e-14)
    estimates = np.array([(frequencies[peak] + _peak_refinement(line, peak) / nfft)
                          for line, peak in zip(spectra, peaks)])
    # Require closer frequency agreement for a weaker squared carrier.
    for minimum, tolerance, fraction in ((.27, max(4 / size, .01), .55), (.21, max(2 / size, .002), .60)):
        good = strength >= minimum
        if np.count_nonzero(good) < 4:
            continue
        center_frequency = np.median(estimates[good])
        indices = np.flatnonzero(good & (np.abs(estimates - center_frequency) < tolerance))
        # A long dropout ends the usable span.
        groups = np.split(indices, np.flatnonzero(np.diff(indices) > 2) + 1)
        selected = max(groups, key=len)
        if len(selected) >= max(4, fraction * len(starts)):
            break
    else:
        return None

    offsets = estimates[selected]
    centers = starts[selected] + hop
    time = np.arange(size) - hop
    phasors = np.sum(squared[selected] * taper * np.exp(-2j * np.pi * offsets[:, None] * time), axis=1)
    trend = 2 * np.pi * cumulative_trapezoid(offsets, centers, initial=0)
    observed = trend + np.unwrap(np.angle(phasors) - trend)
    # Interpolate the residual around the continuously integrated frequency
    # estimate so adjacent phase estimates keep the same sign convention.
    first = starts[selected[0]]
    last = starts[selected[-1]] + size
    grid = np.arange(first, last)
    offset_curve = np.interp(grid, centers, offsets)
    trajectory = 2 * np.pi * cumulative_trapezoid(offset_curve, initial=0)
    phase_at_centers = trajectory[centers - first]
    trajectory += np.interp(grid, centers, observed - phase_at_centers)
    return iq[first:last] * np.exp(-.5j * trajectory), first, float(offsets[-1] / 2)


def recover_weak_bpsk(iq, sample_rate):
    """Require both a persistent squared carrier and a repeatable symbol clock."""
    iq = np.asarray(iq)
    if (not 0 < sample_rate <= 250_000 or iq.ndim != 1 or not np.iscomplexobj(iq)
            or len(iq) < 4096):
        return None
    iq = iq[:SYMBOL_RECOVERY_SAMPLES]
    if not np.isfinite(iq).all():
        return None
    carrier = _recover_carrier(iq, sample_rate)
    if carrier is None:
        return None
    baseband, first, carrier_offset = carrier
    # The real part of the complex squared transition signal cancels power
    # variations that affect both quadratures, such as periodic gain ripple.
    clock = (np.diff(baseband)**2).real
    clock -= clock.mean()
    taper = np.hanning(len(clock))
    nfft = next_fast_len(4 * len(clock))
    lines = np.abs(rfft(clock * taper, n=nfft))
    low, high = round(.0125 * nfft), round(.46 * nfft)
    peak = low + int(np.argmax(lines[low:high]))
    rate = (peak + _peak_refinement(lines, peak)) / nfft
    if lines[peak] < .032 * np.linalg.norm(clock) * np.linalg.norm(taper):
        return None
    phase_samples = clock * np.exp(-2j * np.pi * rate * np.arange(len(clock)))
    moments = []
    for half in np.array_split(phase_samples, 2):
        weight = np.hanning(len(half))
        moments.append(half @ weight / max(np.linalg.norm(half) * np.linalg.norm(weight), 1e-14))
    if min(map(abs, moments)) < .026 or (moments[0] * moments[1].conjugate()).real <= 0:
        return None

    frequency = np.abs(fftfreq(len(baseband))) / rate
    pulse = np.cos(.5 * np.pi * np.clip((frequency - .35) / .33, 0, 1))
    filtered = ifft(fft(baseband) * pulse)
    phase = -np.angle(phase_samples @ taper) / (2 * np.pi)
    ticks = np.arange(6, int(len(baseband) * rate) - 6)
    positions = (ticks[None, :] + phase + np.arange(12)[:, None] / 12) / rate
    samples = np.interp(positions, np.arange(len(filtered)), filtered)
    energy = np.maximum(np.mean(np.abs(samples)**2, axis=1), 1e-14)
    coherence = np.mean((samples**2).real, axis=1) / energy
    best = int(np.argmax(coherence))
    symbols = samples[best] / np.sqrt(energy[best])
    if len(symbols) < 512 or coherence[best] < .3 or abs(symbols.real.mean()) > .4:
        return None
    return SymbolPreview(symbols, carrier_offset * sample_rate, rate * sample_rate,
                         first + positions[best, 0])
