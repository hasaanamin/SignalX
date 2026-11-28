"""Measure pulse timing and retain recent rising edges for each capture stream."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter1d


def pulse_edges(envelope, noise_power, start, stop):
    """Interpolate the outer half-power crossings of a detected pulse."""
    top = float(np.quantile(envelope[start:stop], .85))
    if top <= noise_power:
        return None, None
    threshold = (noise_power + top) / 2
    active = envelope >= threshold
    inside = np.flatnonzero(active[start:stop])
    if not len(inside):
        return None, None
    first = start + inside[0]
    last = start + inside[-1]

    def crossing(lower, upper):
        return float(lower + (threshold - envelope[lower]) / (envelope[upper] - envelope[lower]))

    below = np.flatnonzero(~active[:first])
    rise = crossing(below[-1], below[-1] + 1) if len(below) else None
    below = np.flatnonzero(~active[last + 1:])
    end = last + 1 + below[0] if len(below) else None
    fall = crossing(end - 1, end) if end is not None else None
    return rise, fall


@dataclass
class _PulseHistory:
    epoch: int
    previous_rise: float | None = None
    previous_fall: float | None = None
    intervals: deque = field(default_factory=lambda: deque(maxlen=8))


class PulseTracker:
    """Report observed repetition timing per band and input epoch."""

    def __init__(self, *, minimum_width_s=0.):
        self._quiet_power = {}
        self._history = {}
        self._minimum_width_s = minimum_width_s

    def calibrate(self, stream, reference):
        from signal_processing.detection.profiles import _quiet_window_powers

        # Use the same robust quiet estimate as the detector, on the stream's
        # calibrated IQ after any channel tuning and filtering.
        window = max(1, min(round(.000064 * stream.sample_rate_hz), len(reference) // 20))
        self._quiet_power[stream] = float(_quiet_window_powers(reference, window).mean())

    def process(self, capture):
        event = capture.event
        stream = event.stream
        rate = stream.sample_rate_hz
        if capture.known_lost_samples or capture.unknown_loss or not event.complete:
            self._history.pop(stream, None)
            return None
        noise = self._quiet_power.get(stream)
        profile = capture.detection_profile_id or ""
        if noise is None or "_pulse_" not in profile:
            return None

        window = max(16, capture.boundary_uncertainty_samples or 16)
        smoothing = min(max(5, round(window / 2)), len(event.iq))
        power = np.abs(event.iq)**2
        envelope = uniform_filter1d(power, size=smoothing, mode="nearest")
        rise, fall = pulse_edges(envelope, noise, event.signal_start_offset, event.signal_end_offset)
        refined = rise is not None and fall is not None and fall > rise
        partial = capture.is_truncated or not refined
        start = event.event_start_sample + rise if rise is not None else event.detected_start_sample
        stop = event.event_start_sample + fall if fall is not None else event.detected_end_sample
        if stop <= start:
            start, stop = event.detected_start_sample, event.detected_end_sample
            partial = True
        start_idx = max(0, round(start - event.event_start_sample))
        stop_idx = min(len(power), max(start_idx + 1, round(stop - event.event_start_sample)))
        snr = float(power[start_idx:stop_idx].mean(dtype=np.float64) / noise - 1)
        width = (stop - start) / rate
        if width < self._minimum_width_s:
            return None

        history = self._history.get(stream)
        if history is None or history.epoch != capture.stream_epoch:
            history = self._history[stream] = _PulseHistory(capture.stream_epoch)
        pri = None
        off_time = duty = None
        if partial:
            self._history.pop(stream, None)
        else:
            if history.previous_rise is not None and start > history.previous_rise:
                pri = (start - history.previous_rise) / rate
                history.intervals.append(pri)
                off_time = max(0., (start - history.previous_fall) / rate)
                duty = min(100., 100 * (history.previous_fall - history.previous_rise) / (start - history.previous_rise))
            history.previous_rise = start
            history.previous_fall = stop
        recent = tuple(history.intervals) if not partial else ()
        return dict(event_id=event.event_id, stream_id=stream.stream_id, channel_id=stream.channel_id,
                    stream_epoch=capture.stream_epoch, sample_rate_hz=rate, center_frequency_hz=stream.center_frequency_hz,
                    start_sample=start, end_sample=stop, time_of_arrival_s=start / rate, width_s=width,
                    pri_s=pri, prf_hz=None if pri is None else 1 / pri, off_time_s=off_time,
                    previous_cycle_duty_percent=duty,
                    median_prf_hz=float(1 / np.median(recent)) if recent else None,
                    pri_jitter_s=float(np.std(recent)) if len(recent) > 1 else None,
                    interval_count=len(recent), snr_db=float(10 * np.log10(snr)) if snr > 0 else None,
                    partial=partial, edge_method="50_percent_excess_power" if refined else "detection_window")
