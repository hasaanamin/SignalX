"""Binary FM timing recovery and optional CRC-checked AIS deframing."""

from dataclasses import replace
from math import gcd

import numpy as np
from scipy.fft import fft, fftfreq, rfft
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks, firwin, resample_poly, welch

from .standalone_demod import DecodedPacket, pack_decisions
from .waveform_features import _peak_refinement

_AIS_RATE = 50_000
_AIS_BAUD = 9_600
_AIS_CHANNEL_FILTER = firwin(33, _AIS_BAUD, fs=_AIS_RATE).astype(np.float32)


def _discriminator(iq):
    return np.angle(iq[1:] * iq[:-1].conj()) / (2 * np.pi)


def _ais_payload(bits):
    dest = []
    ones = 0
    for bit in bits:
        if ones == 5:
            if bit:
                return None
            ones = 0
            continue
        dest.append(bit)
        ones = ones + 1 if bit else 0
    if len(dest) < 104 or len(dest) % 8:
        return None
    data = np.packbits(dest, bitorder="little").tobytes()
    state = 0xFFFF
    for byte in data:
        state ^= byte
        for _ in range(8):
            state = (state >> 1) ^ (0x8408 if state & 1 else 0)
    return data[:-2] if state == 0xF0B8 else None


def _recover_ais(iq, rate):
    if not 24_000 <= rate <= 250_000 or len(iq) < rate * .009:
        return None
    if rate != _AIS_RATE:
        factor = gcd(_AIS_RATE, int(rate))
        iq = resample_poly(iq, _AIS_RATE // factor, int(rate) // factor)
    decoded = _slice_ais(iq)
    if decoded is not None:
        return decoded
    # A blind channelizer may keep excess adjacent-band noise. Try a filter
    # scaled to the AIS symbol rate before the nonlinear FM discriminator.
    # The retry uses the same full frame and CRC checks as the primary path.
    return _slice_ais(np.convolve(iq, _AIS_CHANNEL_FILTER, mode="same"))


def _slice_ais(iq):
    demod = uniform_filter1d(_discriminator(iq), 3)
    period = _AIS_RATE / _AIS_BAUD
    ticks = np.arange(0, len(demod) - period, period)
    offsets = np.arange(16) * period / 16
    positions = ticks[None, :] + offsets[:, None]
    phases = np.interp(positions, np.arange(len(demod)), demod)
    power = uniform_filter1d(np.abs(iq)**2, 64)
    active = np.interp(positions, np.arange(len(power)), power) > 1.6 * np.quantile(power, .3)
    flag = np.array([0, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
    packets = []
    selected = None
    for phase, active_ticks in zip(phases, active):
        centers = [np.median(phase), np.mean(phase)]
        if active_ticks.sum() >= 100:
            active_levels = phase[active_ticks]
            centers.append(float(np.quantile(active_levels, [.25, .75]).mean()))
        for center in centers:
            states = phase >= center
            bits = states[1:] == states[:-1]
            windows = np.lib.stride_tricks.sliding_window_view(bits, len(flag))
            starts = np.flatnonzero(np.all(windows == flag, axis=1))
            for start, stop in zip(starts[:-1], starts[1:]):
                if not 112 <= stop - start <= 1024:
                    continue
                payload = _ais_payload(bits[start + 8:stop])
                if payload is not None:
                    if not any(payload == old and abs(start - old_start) < 4 for old_start, old in packets):
                        packets.append((int(start), payload))
                    if selected is None:
                        selected = (bits, center)
    if selected is None:
        return None
    bits, center = selected
    decoded = tuple(DecodedPacket("ais", payload.hex(), True) for _, payload in sorted(packets))
    return pack_decisions(bits, 1, _AIS_BAUD, center * _AIS_RATE, "nrzi_decoded", 1, decoded, clock_source="protocol")


def _two_levels(values):
    split = float(np.median(values))
    for _ in range(4):
        above = values >= split
        if not .10 < above.mean() < .90:
            return None
        lower, upper = values[~above].mean(), values[above].mean()
        split = (lower + upper) / 2
    levels = np.where(above, upper, lower)
    separation = upper - lower
    error = np.sqrt(np.mean((values - levels)**2)) / max(separation, 1e-12)
    return above, split, float(separation), float(error)


def _msb_crc(data, width, polynomial, initial=0):
    mask = (1 << width) - 1
    state = initial
    for byte in data:
        state ^= byte << (width - 8)
        for _ in range(8):
            state = ((state << 1) ^ (polynomial if state >> (width - 1) else 0)) & mask
    return state


def _weather_packets(bits, protocol):
    sync = bytes.fromhex("aa2dd4" if protocol == "wn34" else "552c6e2c6e")
    pattern = np.unpackbits(np.frombuffer(sync, dtype=np.uint8))
    size = len(pattern)
    if len(bits) < size:
        return ()
    values = np.lib.stride_tricks.sliding_window_view(bits, size)
    packets = []
    for polarity in (0, 1):
        for start in np.flatnonzero(np.all(values == (pattern ^ polarity), axis=1)):
            data = np.packbits(bits[start + size:] ^ polarity).tobytes()
            available = (len(bits) - start - size) // 8
            if protocol == "wn34":
                if (available >= 9 and data[0] in (0x34, 0x38) and _msb_crc(data[:7], 8, 0x31) == data[7]
                        and sum(data[:8]) % 256 == data[8]):
                    packets.append(DecodedPacket(protocol, data[:7].hex(), True))
            elif available and data[0] in (14, 25):
                length = data[0] + 3
                seed = 0x4ED0 if length == 17 else 0x1A4C
                if available >= length and _msb_crc(data[:length-2], 16, 0x8005, seed) == int.from_bytes(data[length-2:length], "big"):
                    packets.append(DecodedPacket(protocol, data[:length-2].hex(), True))
    return tuple(packets)


def _recover_weather(discriminator, rate, carrier):
    time = np.arange(len(discriminator))
    for protocol, nominal in (("wn34", 1e6/58), ("wmr500", 1e6/26)):
        if rate < 3 * nominal or len(time) < 100 * rate / nominal:
            continue
        smoothing = max(1, round(.22 * rate / nominal))
        phase = uniform_filter1d(discriminator, smoothing)
        for factor in (1., .996, 1.004, .992, 1.008):
            baud = nominal * factor
            period = rate / baud
            ticks = np.arange(0, len(time) - period, period)
            for start in np.arange(12) * period / 12:
                values = np.interp(ticks + start, time, phase)
                fit = _two_levels(values)
                if fit is None:
                    continue
                bits, center, _, _ = fit
                packets = _weather_packets(bits, protocol)
                if packets:
                    return pack_decisions(bits, 1, baud, carrier + center*rate, "high_tone_one", 2,
                                          packets, clock_source="protocol")
    return None


def _active_band(iq, rate):
    # A burst can be surrounded by a much longer quiet interval. Keep the
    # longest high-energy interval only when it stands above the local floor.
    block = min(256, max(16, round(rate*.0002)))
    count = len(iq) // block
    if count >= 8:
        power = np.mean(abs(iq[:count*block].reshape(count, block))**2, axis=1)
        floor = np.quantile(power, .2)
        if np.quantile(power, .98) > 4 * floor:
            active = uniform_filter1d(power, 3) > 3 * floor
            spans = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
            if len(spans):
                first, last = max(spans, key=lambda limits: limits[1] - limits[0])
                if (last - first) * block >= 256:
                    iq = iq[first*block:last*block]
    n = len(iq)
    frequency = fftfreq(n)
    spectrum = uniform_filter1d(abs(fft(iq * np.hanning(n)))**2, 7, mode="wrap")
    excess = np.maximum(spectrum - 3 * np.median(spectrum), 0)
    if excess.sum() <= 1e-12:
        return iq, float(rate), 0.
    center = np.angle(excess @ np.exp(2j*np.pi*frequency)) / (2*np.pi)
    distance = np.abs((frequency - center + .5) % 1 - .5)
    ranked = np.argsort(distance)
    cutoff = np.searchsorted(np.cumsum(excess[ranked]), .96 * excess.sum())
    half_band = max(float(distance[ranked[min(cutoff, n - 1)]]), 12 / n)
    factor = min(32, max(1, int(.18 / half_band)))
    if factor > 1:
        iq = resample_poly(iq * np.exp(-2j*np.pi*center*np.arange(n)), 1, factor)
        return iq, rate/factor, float(center*rate)
    return iq, float(rate), 0.


def _recover_binary(iq, rate, modulation):
    iq, rate, carrier = _active_band(iq, rate)
    if len(iq) < 128:
        return None
    strict = modulation is None
    is_gmsk = modulation == "gmsk"
    minimum, maximum = (.19, .64) if is_gmsk else (.17, 4.5)
    clock_floor = .023 if is_gmsk else .035
    error_limit = .33 if is_gmsk else .24 if strict else .27
    discriminator = _discriminator(iq)
    packet = _recover_weather(discriminator, rate, carrier)
    if packet is not None:
        return packet, None
    n = len(discriminator)
    time = np.arange(n)
    taper = np.hanning(n)
    best = None
    best_score = 0.
    for smoothing in (1, 3, 7):
        phase = uniform_filter1d(discriminator, smoothing) if smoothing > 1 else discriminator
        edges = np.abs(np.diff(phase, prepend=phase[0]))
        edges = np.minimum(edges, np.quantile(edges, .97))
        weights = edges * taper
        weight = float(weights.sum())
        if weight <= 1e-10:
            continue
        line = np.abs(rfft((edges - edges.mean()) * taper, n=4 * n))
        first, last = max(4, int(4*n*.001)), int(4*n*min(.42, .65/smoothing))
        peaks = find_peaks(line[first:last], distance=12)[0] + first
        for peak in peaks[np.argsort(line[peaks])[-6:][::-1]]:
            clock = line[peak] / weight
            if clock < clock_floor:
                continue
            baud = (peak + _peak_refinement(line, peak)) / (4*n)
            edge_phase = -np.angle(weights @ np.exp(-2j*np.pi*baud*time)) / (2*np.pi)
            ticks = np.arange(3, int(n*baud)-3)
            if len(ticks) < 24:
                continue
            for offset in (.375, .5, .625):
                samples = np.interp((ticks+edge_phase+offset)/baud, time, phase)
                fit = _two_levels(samples)
                if fit is None:
                    continue
                bits, center, deviation, error = fit
                changes = float(np.mean(bits[1:] != bits[:-1]))
                if error >= error_limit or not .10 <= changes <= .82:
                    continue
                index = deviation/baud
                if not minimum <= index <= maximum:
                    continue
                score = clock * (1 - 2*error) * min(1., changes/.30)
                if score > best_score:
                    best_score = score
                    best = bits, baud, float(center), index, clock, error
    if best is None:
        return None
    bits, baud, center, index, clock, error = best
    # For low-index FSK without a classifier decision, require sharply
    # separated tone levels as well as a strong symbol-period line.
    if strict and index < .78 and (clock < .12 or error > .11):
        return None
    return pack_decisions(bits, 1, baud*rate, carrier + center*rate, "high_tone_one", 2), index


def _separated_tones(iq):
    size = min(16384, len(iq) // 4)
    frequency, power = welch(iq, fs=1., nperseg=size, return_onesided=False)
    power = np.fft.fftshift(power)
    frequency = np.fft.fftshift(frequency)
    noise = np.maximum(median_filter(power, size=129), .5 * np.median(power))
    contrast = power / np.maximum(noise, np.finfo(power.dtype).tiny)
    peaks = find_peaks(contrast, height=4., distance=5)[0]
    excess = power - noise
    peaks = peaks[np.argsort(excess[peaks])[-12:]]
    pairs = []
    for a_index, a in enumerate(peaks):
        for b in peaks[a_index+1:]:
            lower, upper = sorted((a, b))
            distance = abs(frequency[upper] - frequency[lower])
            if 12 / size <= distance <= .25 and max(power[a], power[b]) < 12 * min(power[a], power[b]):
                pairs.append((min(excess[a], excess[b]), frequency[lower], frequency[upper]))
    return sorted(pairs, reverse=True)[:12]


def _tone_filter(spacing):
    cutoff = .12 * spacing
    step = max(1, round(1 / (6 * cutoff)))
    half_len = int(np.ceil(2 / cutoff))
    taps = firwin(2 * half_len + 1, cutoff, fs=1.).astype(np.float32)
    return step, half_len, taps


def _tone_energy(iq, lower, upper, step, taps):
    time = np.arange(len(iq))
    energy = []
    for tone in (lower, upper):
        mixed = iq * np.exp((-2j * np.pi * tone * time).astype(np.complex64))
        energy.append(np.abs(resample_poly(mixed, 1, step, window=taps))**2)
    return energy


def _symbol_tone_energy(iq, tone, period, positions, *, half_width=.35):
    width = half_width * period
    left = np.rint(positions - width).astype(np.intp)
    right = np.rint(positions + width).astype(np.intp)
    local = iq[left[0]:right[-1]]
    oscillator = np.exp((-2j * np.pi * tone * np.arange(len(local))).astype(np.complex64))
    integrated = np.r_[0, np.cumsum(local * oscillator, dtype=np.complex128)]
    return np.abs(integrated[right - left[0]] - integrated[left - left[0]])**2


def _tone_motion(iq, period, center, spacing):
    """Estimate the common frequency drift of both tones without a preamble."""
    size = round(10 * period)
    count = len(iq) // size
    if count < 4:
        return None
    selected = np.rint(np.linspace(0, count - 1, min(count, 96))).astype(np.intp)
    fft_size = 1 << (2 * size - 1).bit_length()
    baud_bins = fft_size / period
    shifts = np.arange(-round(.55 * spacing * fft_size), round(.55 * spacing * fft_size) + 1)
    low = np.rint((center - spacing / 2) * fft_size).astype(int) + shifts
    high = np.rint((center + spacing / 2) * fft_size).astype(int) + shifts
    samples = iq[:count * size].reshape(count, size)[selected]
    power = np.abs(fft(samples * np.hanning(size), n=fft_size, axis=1))**2
    width = int(np.ceil(.55 * baud_bins))
    widened = maximum_filter1d(power, 2 * width + 1, axis=1, mode="wrap")
    low_power = widened[:, low % fft_size]
    high_power = widened[:, high % fft_size]
    best = np.argmax(low_power * high_power, axis=1)
    t = np.arange(len(selected))
    accepted = np.minimum(low_power[t, best], high_power[t, best]) > 12 * np.median(power, axis=1)
    peaks = []
    delta = np.arange(-width, width + 1)
    for indices in (low, high):
        offsets = indices[best, None] + delta
        peaks.append(offsets[t, np.argmax(power[t[:, None], offsets % fft_size], axis=1)])
    accepted &= np.abs(peaks[1] - peaks[0] - spacing * fft_size) < 1.3 * baud_bins
    t = (selected[accepted] + .5) * size
    if len(t) < max(4, len(selected) // 2):
        return None
    shift = (peaks[0][accepted] + peaks[1][accepted]) / (2 * fft_size) - center
    a, b = np.triu_indices(len(t), 1)
    slope = float(np.median((shift[b] - shift[a]) / (t[b] - t[a])))
    offset = float(np.median(shift - slope * t))
    error = np.median(np.abs(shift - offset - slope * t))
    if error * period > .5 or abs(slope) * len(iq) * period < .6:
        return None
    return offset, slope


def _remove_tone_motion(iq, motion):
    offset, slope = motion
    t = np.arange(len(iq))
    phase = -2 * np.pi * (offset + .5 * slope * t) * t
    return iq * np.exp(1j * phase.astype(np.float32))


def _tone_clock(iq, lower, upper):
    spacing = upper - lower
    step, half_len, taps = _tone_filter(spacing)
    low, high = _tone_energy(iq, lower, upper, step, taps)
    if min(np.std(low), np.std(high)) < 1e-12:
        return None
    anticorrelation = -np.corrcoef(low, high)[0, 1]
    if anticorrelation < .12:
        return None
    metric = high - low
    diff_metric = np.abs(np.diff(metric, prepend=metric[0]))
    # A real FSK transition exchanges energy between the two tones.
    # One tone fading or beating with a nearby carrier only moves one arm.
    smooth_low = uniform_filter1d(low, 5)
    smooth_high = uniform_filter1d(high, 5)
    fall = np.diff(smooth_low, prepend=smooth_low[0])
    rise = np.diff(smooth_high, prepend=smooth_high[0])
    edges = np.sqrt(np.maximum(-fall * rise, 0.))
    edges = np.minimum(edges, np.quantile(edges, .96))
    count = len(edges)
    taper = np.hanning(count)
    weight = float(edges @ taper)
    if weight < 1e-10:
        return None
    line = np.abs(rfft((edges - edges.mean()) * taper, n=4 * count)) / weight
    diff_metric = np.minimum(diff_metric, np.quantile(diff_metric, .96))
    reference = np.abs(rfft((diff_metric - diff_metric.mean()) * taper, n=4 * count))
    reference /= max(diff_metric @ taper, 1e-10)
    first = 4 * 24
    last = int(4 * count * min(.21 * spacing * step, .35))
    if last <= first:
        return None
    peaks = find_peaks(line[first:last], height=.10, distance=12)[0] + first
    harmonics = np.array([line[2*p-3:2*p+4].max() if 2*p+3 < len(line) else 0. for p in peaks])
    ranked = np.argsort(line[peaks] + .35 * harmonics)[-5:][::-1]
    times = np.arange(count)
    best = None
    for index in ranked:
        peak = peaks[index]
        weak = reference[peak-3:peak+4].max() < .08
        if weak and (anticorrelation < .22 or harmonics[index] < .09):
            continue
        baud = (peak + _peak_refinement(line, peak)) / (4 * count)
        phase = -np.angle((edges * taper) @ np.exp(-2j * np.pi * baud * times)) / (2 * np.pi)
        # Skip the filter's transient samples at the two block boundaries.
        margin = half_len / step
        ticks = np.arange(int(np.ceil(margin * baud)) + 1, int((count - margin)*baud) - 1)
        if len(ticks) < 24:
            continue
        for offset in (.375, .5, .625):
            positions = (ticks + phase + offset) / baud
            values = np.interp(positions, times, metric)
            fit = _two_levels(values)
            if fit is None:
                continue
            bits, threshold, separation, error = fit
            changes = float(np.mean(bits[1:] != bits[:-1]))
            if not .2 <= changes <= .8 or error > .36 or abs(threshold) > .30 * separation:
                continue
            score = (line[peak] + .25 * harmonics[index]) * (1 - 2 * error) * min(1., changes / .32)
            if best is None or score > best[0]:
                best = score, values >= 0., baud / step, float(positions[0] * step), weak
    return best


def _recover_separated_fsk(iq, rate):
    if len(iq) < 8192:
        return None
    best = None
    for _, lower, upper in _separated_tones(iq):
        clock = _tone_clock(iq, lower, upper)
        if clock is not None and (best is None or clock[0] > best[0]):
            score, bits, baud, first, weak = clock
            best = score, bits, baud, first, lower, upper, weak
    if best is None:
        return None
    _, bits, baud, first, lower, upper, weak = best
    clock_source = "separated_tones"
    period = 1 / baud
    positions = first + period * np.arange(len(bits))
    motion = _tone_motion(iq, period, (lower + upper) / 2, upper - lower)
    if motion is not None:
        iq = _remove_tone_motion(iq, motion)
    if weak:
        # Integrate over the center of each symbol. The wider tone filters are
        # useful for finding its edges, but pass unnecessary noise for slicing.
        offsets = (-.35 * baud, 0., .35 * baud)
        lower, low = max(((lower+offset, _symbol_tone_energy(iq, lower+offset, period, positions))
                          for offset in offsets), key=lambda trial: trial[1].sum())
        upper, high = max(((upper+offset, _symbol_tone_energy(iq, upper+offset, period, positions))
                           for offset in offsets), key=lambda trial: trial[1].sum())
        bits = high >= low
        clock_source = "separated_tones_matched"
    elif motion is not None:
        step, _, taps = _tone_filter(upper - lower)
        low, high = _tone_energy(iq, lower, upper, step, taps)
        bits = np.interp(positions / step, np.arange(len(low)), high - low) >= 0.
    if motion is not None:
        correction = motion[0] + motion[1] * len(iq)
        lower += correction
        upper += correction
    result = pack_decisions(bits, 1, baud * rate, (lower + upper) * rate / 2, "high_tone_one", 2,
                            clock_source=clock_source)
    return replace(result, first_symbol_sample=first, tone_spacing_hz=(upper - lower) * rate)


class SeparatedFskTracker:
    """Keep the dual-tone filters and symbol grid across a contiguous capture."""

    def __init__(self, iq, rate, acquired):
        self.rate = rate
        self.baud = acquired.symbol_rate_baud
        self.carrier = acquired.carrier_offset_hz
        self.spacing = acquired.tone_spacing_hz
        self.period = rate / self.baud
        self.matched = acquired.clock_source == "separated_tones_matched"
        self.step, self.delay, self.taps = _tone_filter(self.spacing / rate)
        self.tail_size = 2 * self.delay + int(np.ceil(4 * self.period))
        self.tail = iq[-self.tail_size:].copy()
        self.samples = len(iq)
        self.next_symbol = acquired.first_symbol_sample + self.period * acquired.symbol_count

    def recover(self, iq, *, final=False):
        if not np.isfinite(iq).all():
            return None
        block = np.concatenate((self.tail, iq))
        origin = self.samples - len(self.tail)
        self.samples += len(iq)
        self.tail = block[-self.tail_size:].copy()
        first = self.next_symbol - origin
        guard = max(self.delay + self.step, int(np.ceil(.35 * self.period))) if self.matched else self.delay + self.step
        stop = len(block) - (min(guard, int(np.ceil(.25 * self.period))) if final else guard)
        positions = first + self.period * np.arange(max(0, int(np.ceil((stop - first) / self.period))))
        if not len(positions):
            return None
        lower = (self.carrier - self.spacing / 2) / self.rate
        upper = (self.carrier + self.spacing / 2) / self.rate
        motion = _tone_motion(block, self.period, self.carrier / self.rate, self.spacing / self.rate)
        if motion is not None:
            block = _remove_tone_motion(block, motion)
            self.carrier += self.rate * (motion[0] + motion[1] * len(block))
        mature = positions < len(block) - guard
        decisions = np.empty(len(positions), dtype=bool)
        if np.any(mature):
            if self.matched:
                low = _symbol_tone_energy(block, lower, self.period, positions[mature])
                high = _symbol_tone_energy(block, upper, self.period, positions[mature])
                decisions[mature] = high >= low
            else:
                low, high = _tone_energy(block, lower, upper, self.step, self.taps)
                decisions[mature] = np.interp(positions[mature] / self.step, np.arange(len(low)), high - low) >= 0.
        if np.any(~mature):
            last = positions[~mature]
            low = _symbol_tone_energy(block, lower, self.period, last, half_width=.25)
            high = _symbol_tone_energy(block, upper, self.period, last, half_width=.25)
            decisions[~mature] = high >= low
        self.next_symbol += len(decisions) * self.period
        result = pack_decisions(decisions, 1, self.baud, self.carrier, "high_tone_one", 2, clock_source="tracked_tones")
        return replace(result, first_symbol_sample=positions[0] - len(block) + len(iq), tone_spacing_hz=self.spacing)


def recover_fsk(iq, rate, modulation=None):
    """Recover two-state timing and bits; AIS packets require a passing FCS."""
    iq = np.asarray(iq)
    if iq.ndim != 1 or len(iq) < 128 or not np.iscomplexobj(iq):
        return None
    iq = iq[:131_072]
    if not np.isfinite(iq).all():
        return None
    scale = max(np.abs(iq.real).max(), np.abs(iq.imag).max())
    if scale == 0:
        return None
    iq = iq / scale
    ais = _recover_ais(iq, rate)
    if ais is not None:
        return "gmsk", ais
    recovered = _recover_binary(iq, rate, modulation)
    if modulation != "gmsk" and (recovered is None or (recovered[1] is not None and recovered[1] > 2.5)):
        separated = _recover_separated_fsk(iq, rate)
        if separated is not None:
            return "2fsk", separated
    if recovered is None:
        return None
    result, index = recovered
    if result.packets or (index is not None and index >= .78):
        return "2fsk", result
    if modulation == "gmsk" and index <= .64:
        return "gmsk", result
    return "2fsk", result
