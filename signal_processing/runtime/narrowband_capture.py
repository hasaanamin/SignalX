"""Apply the capture detector independently to bands found in a raw IQ probe."""

from collections import deque
from contextlib import ExitStack
from dataclasses import replace

import numpy as np
from scipy.signal import fftconvolve, firwin, kaiserord, lfilter, oaconvolve, resample_poly

from signal_processing.channelization import (
    MIN_BAND_PROBE_SAMPLES, discover_bands, discover_narrow_bands, discover_weak_bands,
    measure_discovery_noise, measure_narrow_noise,
)
from signal_processing.core import IQBlock, StreamInfo
from signal_processing.core.timebase import sample_offset_ns
from signal_processing.detection.profiles import create_ota_capture_pipeline


class _Band:
    def __init__(self, parent, number, lower, upper, quiet, pulse_window_us, *, sustained=False, stopbands=(),
                 quiet_sink=None, measure_pulses=False):
        self.input_rate = int(parent.sample_rate_hz)
        self.lower = lower
        self.upper = upper
        self.stopbands = stopbands
        self.center = (lower + upper) / 2
        width = upper - lower
        minimum_rate = min(self.input_rate, max(48_000., 2 * width))
        if pulse_window_us is not None:
            minimum_rate = min(self.input_rate, max(minimum_rate, 16e6 / pulse_window_us))
        self.factor = next(factor for factor in range(int(self.input_rate / minimum_rate), 0, -1)
                           if self.input_rate % factor == 0)
        rate = self.input_rate // self.factor
        transition = min(.2 * width, .9 * (rate - width) / 2,
                         .9 * (self.input_rate / 2 - max(abs(lower), abs(upper))))
        if sustained:
            transition = min(transition, self.input_rate / 256)
        count, beta = kaiserord(70, transition / (self.input_rate / 2))
        self.delay = (count | 1) // 2
        self.taps = firwin(2 * self.delay + 1, (width + transition) / 2,
                           fs=self.input_rate, window=("kaiser", beta)).astype(np.float32)
        if stopbands:
            self.taps = self._notch_filter(self.taps, beta, stopbands)
            self.delay = len(self.taps) // 2
        self.state = np.zeros(2 * self.delay, dtype=np.complex64)
        self.denominator = np.ones(1, dtype=np.float32)
        center = None if parent.center_frequency_hz is None else parent.center_frequency_hz + self.center
        channel_id = f"band-{number}"
        self.stream = StreamInfo(f"{parent.stream_id}:{channel_id}", parent.source_id, rate,
                                 center_frequency_hz=center, channel_id=channel_id)
        mixed = self._translate(quiet, 0)
        reference = (fftconvolve(mixed, self.taps, mode="same") if self.factor == 1
                     else resample_poly(mixed, 1, self.factor, window=self.taps))
        guard = (self.delay + self.factor - 1) // self.factor
        reference = reference[guard:-guard]
        self.pipeline = create_ota_capture_pipeline(self.stream, reference,
                                                    pulse_window_us=pulse_window_us,
                                                    measure_pulses=measure_pulses,
                                                    minimum_off_us=24_000 if stopbands else None)
        if quiet_sink is not None:
            quiet_sink(self.stream, reference)
        self.source_end = None
        self.source_start = 0
        self.output_end = None
        self.sequence = 0
        self.overflow = False
        self.last_anchor = None

    def _notch_filter(self, taps, beta, stopbands):
        time = np.arange(-self.delay, self.delay + 1)
        for lower, upper in stopbands:
            center = (lower + upper) / 2 - self.center
            lowpass = firwin(len(time), (upper - lower) / 2, fs=self.input_rate, window=("kaiser", beta))
            stop = (-lowpass * np.exp(2j * np.pi * center * time / self.input_rate)).astype(np.complex64)
            stop[self.delay] += 1
            taps = fftconvolve(taps, stop)
        return taps.astype(np.complex64, copy=False)

    def _translate(self, iq, start):
        phase = (-2 * np.pi * self.center / self.input_rate) * (start + np.arange(len(iq)))
        return iq * np.exp(1j * phase).astype(np.complex64)

    def _filter(self, values, start, timestamp):
        if len(self.taps) > 1024:
            convolution_input = np.concatenate((self.state, values))
            self.state = convolution_input[-len(self.state):].copy()
            filtered = oaconvolve(convolution_input, self.taps, mode="valid")
        else:
            filtered, self.state = lfilter(self.taps, self.denominator, values, zi=self.state)
        physical_start = start - self.delay
        first = max(0, self.source_start - physical_start)
        first += -(physical_start + first) % self.factor
        samples = filtered[first::self.factor]
        if not len(samples):
            return []
        sample = (physical_start + first) // self.factor
        dropped = 0 if self.output_end is None else sample - self.output_end
        time = None if timestamp is None else timestamp + sample_offset_ns(first - self.delay, self.input_rate)
        block = IQBlock(self.stream, self.sequence, sample, time, samples,
                        dropped_samples_before=dropped, overflow=self.overflow)
        captures = self.pipeline.process_block(block)
        self.output_end = block.end_sample
        self.sequence += 1
        self.overflow = False
        return captures

    def process(self, block):
        if self.source_end != block.start_sample or block.overflow or block.dropped_samples_before:
            self.state.fill(0)
            self.source_start = block.start_sample
            self.overflow |= block.overflow
        self.source_end = block.end_sample
        self.last_anchor = (block.start_sample, block.timestamp_ns)
        return self._filter(self._translate(block.iq, block.start_sample), block.start_sample, block.timestamp_ns)

    def flush(self):
        captures = []
        if self.source_end is not None:
            anchor, timestamp = self.last_anchor
            time = None if timestamp is None else timestamp + sample_offset_ns(self.source_end - anchor, self.input_rate)
            captures.extend(self._filter(np.zeros(self.delay, dtype=np.complex64), self.source_end, time))
            self.source_end = None
        captures.extend(self.pipeline.flush())
        return captures

    def describe(self):
        policy = self.pipeline.detector.threshold_policy
        return dict(channel_id=self.stream.channel_id, lower_offset_hz=self.lower, upper_offset_hz=self.upper,
                    sample_rate_hz=self.stream.sample_rate_hz, quiet_windows=policy.training_windows,
                    threshold_on=policy.t_on_linear, stopbands_hz=self.stopbands)


class NarrowbandCapture:
    """Discover new bands as IQ arrives and preserve existing channel state."""

    detection_profile_id = "discovered_channel_capture_v2"

    def __init__(self, stream, probe, quiet, pulse_window_us=None, *, quiet_sink=None, force_pulse=False):
        if not float(stream.sample_rate_hz).is_integer():
            raise ValueError("Automatic channel replay requires an integer input sample rate")
        self.stream = stream
        self.quiet = quiet
        self.quiet_sink = quiet_sink
        self.pulse_window_us = pulse_window_us
        self.force_pulse = force_pulse
        self.probe_size = max(MIN_BAND_PROBE_SAMPLES, round(.75 * stream.sample_rate_hz))
        self.discovery_noise = measure_discovery_noise(quiet[:self.probe_size])
        self.narrow_noise = measure_narrow_noise(quiet[:self.probe_size], stream.sample_rate_hz)
        self.scan_stride = self.probe_size // 2
        self.last_scan_end = len(probe) if len(probe) >= MIN_BAND_PROBE_SAMPLES else None
        self.raw_history = deque()
        self.bands = []
        with ExitStack() as setup:
            if self.last_scan_end is not None:
                self._add_bands(probe, setup)
            self._resources = setup.pop_all()

    def _add_bands(self, probe, resources):
        added = []
        rate = self.stream.sample_rate_hz
        bands = [(lo, hi, False, ()) for lo, hi in discover_bands(probe, rate)]
        # A band found through sustained spectral evidence can use the longer
        # integration window, including when separate short bursts use pulse mode.
        bands.extend((band.lower_hz, band.upper_hz, True, band.stopbands_hz)
                     for band in discover_weak_bands(probe, rate, self.discovery_noise))
        bands.extend((lo, hi, True, ()) for lo, hi in discover_narrow_bands(probe, rate, self.narrow_noise))
        for lower, upper, sustained, stopbands in bands:
            if any(lower < band.upper and upper > band.lower for band in self.bands):
                continue
            window = None if sustained and not self.force_pulse else self.pulse_window_us
            band = _Band(self.stream, len(self.bands) + 1, lower, upper, self.quiet,
                         window, sustained=sustained, stopbands=stopbands,
                         quiet_sink=self.quiet_sink, measure_pulses=self.force_pulse)
            resources.callback(band.pipeline.shutdown)
            self.bands.append(band)
            added.append(band)
        return added

    def _rescan(self):
        end = self.raw_history[-1].end_sample
        if end == self.last_scan_end or end - self.raw_history[0].start_sample < MIN_BAND_PROBE_SAMPLES:
            return []
        self.last_scan_end = end
        probe = np.concatenate([block.iq for block in self.raw_history])[-self.probe_size:]
        return [capture for band in self._add_bands(probe, self._resources)
                for block in self.raw_history for capture in band.process(block)]

    def process_block(self, block):
        captures = [capture for band in self.bands for capture in band.process(block)]
        if self.raw_history and (block.start_sample != self.raw_history[-1].end_sample
                                 or block.overflow or block.dropped_samples_before):
            self.raw_history.clear()
            self.last_scan_end = None
        # Construct an owned snapshot before the source can recycle its lease.
        self.raw_history.append(replace(block))
        cutoff = block.end_sample - self.probe_size
        while self.raw_history[0].end_sample <= cutoff:
            self.raw_history.popleft()
        anchor = self.raw_history[0].start_sample if self.last_scan_end is None else self.last_scan_end
        if block.end_sample - anchor >= self.scan_stride:
            captures.extend(self._rescan())
        return captures

    def flush(self):
        captures = self._rescan() if self.raw_history else []
        self.raw_history.clear()
        captures.extend(capture for band in self.bands for capture in band.flush())
        return captures

    def shutdown(self):
        self._resources.close()

    def retention_snapshot(self):
        return {band.stream.channel_id: band.pipeline.retention_snapshot() for band in self.bands}

    def describe(self):
        return [band.describe() for band in self.bands]
